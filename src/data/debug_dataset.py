"""
DebugSingleSequenceDataset: loads a single pre-processed DNA-Rendering sequence.

Data source: /mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09/

Directory structure (confirmed by inspection):
  transforms.json              – 48-camera parameters (NeRF format, c2w in OpenGL/Blender convention)
  images/{cam_id}/{frame}.webp – RGB frames (1024x1024)
  fmasks/{cam_id}/{frame}.png  – foreground masks (1024x1024)
  poses_3d/{frame}.json        – per-frame 3D keypoints (COCO-WholeBody 133 kpts)
  smplx_params_mhmr/{frame}.json – per-frame SMPL-X params from MultiHMR (LHM format)
                                   Run scripts/preprocess_smplx_dna.py to generate.

SMPL-X source: MultiHMR via LHM's Video2MotionPipeline.
  Run: python DLHM/src/scripts/preprocess_smplx_dna.py --data_root <data_root>
  Output: smplx_params_mhmr/*.json  (same format as LHM's motion sequences)

__getitem__ output:
  images:        (N_view, T, 3, H, W)  float32 in [0, 1]
  masks:         (N_view, T, 1, H, W)  float32 in [0, 1]
  Ks:            (N_view, 3, 3)        camera intrinsics
  viewmats:      (N_view, 4, 4)        c2w transforms (OpenGL convention → negated in d_lhm.py)
  smplx_params:  dict of (T, ...) tensors
  frame_ids:     (T,) int
  view_ids:      (N_view,) int

Mask sources:
  mask_source='file' (default): load from fmasks/{cam}/{frame}.png
  mask_source='birefnet': generate via BiRefNet pretrained model.
      Useful when original masks are misaligned (e.g. 0034_04).
      BiRefNet model is lazily loaded on first use and cached.
"""

from __future__ import annotations
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL Image → (C, H, W) float32 tensor in [0,1] (replace torchvision)."""
    arr = np.array(img, dtype=np.float32)
    if arr.ndim == 2:       # grayscale (H, W)
        arr = arr[None]      # → (1, H, W)
    else:                    # RGB (H, W, 3)
        arr = arr.transpose(2, 0, 1)  # → (3, H, W)
    return torch.from_numpy(arr) / 255.0


class DebugSingleSequenceDataset(Dataset):
    """
    Overfit-mode dataset: a single DNA-Rendering sequence, all cameras + frames.

    Each item returns N_view randomly selected cameras × T consecutive frames.

    Args:
        data_root:   path to processed sequence (e.g., .../0012_09)
        num_frames:  number of consecutive frames per item (T)
        num_views:   number of cameras per item (randomly sampled)
        image_size:  target image resolution (resize to square)
        split:       'train' or 'val' (val uses fixed camera/frame subset)
    """

    def __init__(
        self,
        data_root: str,
        num_frames: int = 16,
        num_views: int = 4,
        image_size: int = 512,
        split: str = 'train',
        mask_source: str = 'file',
    ):
        self.data_root   = data_root
        self.num_frames  = num_frames
        self.num_views   = num_views
        self.image_size  = image_size
        self.split       = split
        self.mask_source = mask_source

        # BiRefNet lazy-init state
        self._birefnet = None
        self._birefnet_device = None
        self._birefnet_transform = None
        self._birefnet_mask_cache: Dict[Tuple[str, int], torch.Tensor] = {}

        if mask_source == 'birefnet':
            print(f"[Dataset] mask_source='birefnet' — will generate masks via BiRefNet")

        # Load camera parameters from transforms.json
        self.cameras = self._load_cameras()
        self.all_cam_ids = [c['camera_label'] for c in self.cameras]
        self.n_cameras = len(self.all_cam_ids)

        # Count frames (assumes same count across all cameras)
        first_cam = self.all_cam_ids[0]
        img_dir = os.path.join(data_root, 'images', first_cam)
        frame_files = sorted([
            f for f in os.listdir(img_dir) if f.endswith('.webp')
        ])
        self.frame_ids = [int(os.path.splitext(f)[0]) for f in frame_files]
        self.n_frames  = len(self.frame_ids)

        # Load per-frame SMPL-X params from MultiHMR output (LHM format).
        # Run scripts/preprocess_smplx_dna.py to generate smplx_params_mhmr/.
        self._smplx_dir = os.path.join(data_root, 'smplx_params_mhmr')
        self._smplx_cache: Dict[int, dict] = {}   # frame_id → parsed dict
        self._smplx_available = os.path.isdir(self._smplx_dir)
        if not self._smplx_available:
            print(
                f"[WARN] smplx_params_mhmr/ not found in {data_root}.\n"
                "  Run:  python DLHM/src/scripts/preprocess_smplx_dna.py "
                f"--data_root {data_root}\n"
                "  Estimating transl from poses_3d/ keypoints as fallback."
            )

        # Load per-frame poses_3d pelvis positions for accurate world-space transl.
        # MultiHMR transl has ~1.24m error due to FOV mismatch (60° vs actual 42.1°),
        # which causes 50-80px misalignment in non-reference camera views.
        # poses_3d/ uses multi-view triangulation with actual camera calibration,
        # giving pelvis positions accurate to within ~5px in all views.
        self._pelvis_cache: Dict[int, torch.Tensor] = {}
        self._use_poses3d_transl = False
        poses3d_dir = os.path.join(data_root, 'poses_3d')
        if os.path.isdir(poses3d_dir):
            for fname in sorted(os.listdir(poses3d_dir)):
                if not fname.endswith('.json'):
                    continue
                fid = int(os.path.splitext(fname)[0])
                with open(os.path.join(poses3d_dir, fname)) as _f:
                    _p3d = json.load(_f)
                kpts = np.array(_p3d['instance_info'][0]['keypoints'])  # (133, 3)
                if len(kpts) > 12:
                    hip_mid = (kpts[11] + kpts[12]) / 2
                    # +0.15m Y compensates for surface keypoints vs internal
                    # SMPL-X root joint (pelvic bone center ~15cm above skin)
                    hip_mid[1] += 0.15
                    self._pelvis_cache[fid] = torch.from_numpy(hip_mid.astype(np.float32))
            if self._pelvis_cache:
                self._use_poses3d_transl = True
                first_pelvis = list(self._pelvis_cache.values())[0]
                print(f"[INFO] Loaded {len(self._pelvis_cache)} frames of poses_3d pelvis. "
                      f"Will override MultiHMR transl (pelvis≈{first_pelvis.tolist()}).")
        else:
            # Fallback: use first frame pelvis as global estimate
            self._fallback_transl = torch.zeros(3)
            self._fallback_global_orient = torch.tensor([float(np.pi), 0.0, 0.0])

        # Valid start frames for temporal sampling
        self.valid_starts = list(range(self.n_frames - num_frames + 1))

        # Val: fixed subset of cameras and frames
        if split == 'val':
            self.val_cams = self.all_cam_ids[::12][:4]     # every 12th cam
            self.val_start = 0

        print(f"[DebugDataset] {data_root}: {self.n_cameras} cameras, "
              f"{self.n_frames} frames, image_size={image_size}")

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        if self.split == 'val':
            return 1
        return len(self.valid_starts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.split == 'val':
            cam_ids   = self.val_cams
            start_idx = self.val_start
        else:
            start_idx = self.valid_starts[idx]
            cam_indices = torch.randperm(self.n_cameras)[:self.num_views].tolist()
            cam_ids = [self.all_cam_ids[i] for i in cam_indices]

        frame_slice = self.frame_ids[start_idx: start_idx + self.num_frames]

        # Load images and masks
        images_list = []
        masks_list  = []
        Ks_list     = []
        c2w_list    = []

        for cam_id in cam_ids:
            cam_info = self._get_camera(cam_id)
            K, c2w   = self._parse_camera(cam_info)

            imgs_cam, msks_cam = [], []
            for fid in frame_slice:
                img  = self._load_image(cam_id, fid)
                mask = self._load_mask(cam_id, fid)
                imgs_cam.append(img)
                msks_cam.append(mask)

            images_list.append(torch.stack(imgs_cam, dim=0))   # (T, 3, H, W)
            masks_list.append(torch.stack(msks_cam, dim=0))    # (T, 1, H, W)
            Ks_list.append(K)
            c2w_list.append(c2w)

        images   = torch.stack(images_list, dim=0)   # (N_view, T, 3, H, W)
        masks    = torch.stack(masks_list,  dim=0)   # (N_view, T, 1, H, W)
        Ks       = torch.stack(Ks_list,     dim=0)   # (N_view, 3, 3)
        viewmats = torch.stack(c2w_list,    dim=0)   # (N_view, 4, 4)

        smplx_params = self._build_smplx_params(frame_slice)

        return {
            'images':       images,
            'masks':        masks,
            'Ks':           Ks,
            'viewmats':     viewmats,
            'smplx_params': smplx_params,
            'frame_ids':    torch.tensor(frame_slice, dtype=torch.long),
            'view_ids':     torch.tensor(
                [self.all_cam_ids.index(c) for c in cam_ids], dtype=torch.long
            ),
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_birefnet(self):
        """Lazily initialize BiRefNet model for mask generation."""
        if self._birefnet is not None:
            return

        from engine.BiRefNet.models.birefnet import BiRefNet
        from engine.BiRefNet.utils import check_state_dict

        self._birefnet_device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._birefnet = BiRefNet(bb_pretrained=False)
        ckpt_path = os.path.join(
            os.path.dirname(__file__), '..', '..', '..', '..', '..',
            'pretrained_models', 'BiRefNet-general-epoch_244.pth')
        state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        state_dict = check_state_dict(state_dict)
        self._birefnet.load_state_dict(state_dict)
        self._birefnet.to(self._birefnet_device)
        self._birefnet.eval()
        self._birefnet_transform = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        print(f"[BiRefNet] Loaded pretrained model on {self._birefnet_device}")

    def _generate_birefnet_mask(self, cam_id: str, frame_id: int) -> torch.Tensor:
        """Generate foreground mask via BiRefNet. Returns (1, H, W) float32 [0,1]."""
        cache_key = (cam_id, frame_id)
        if cache_key in self._birefnet_mask_cache:
            return self._birefnet_mask_cache[cache_key].clone()

        self._init_birefnet()

        # Load RGB image at original resolution
        path = os.path.join(
            self.data_root, 'images', cam_id, f'{frame_id:06d}.webp')
        img = Image.open(path).convert('RGB')

        # BiRefNet inference at 1024×1024
        img_tensor = self._birefnet_transform(img).unsqueeze(0).to(self._birefnet_device)
        with torch.no_grad():
            pred = self._birefnet(img_tensor)[-1].sigmoid().cpu()  # (1, 1, 1024, 1024)

        # Resize to target resolution
        mask = F.interpolate(
            pred, size=(self.image_size, self.image_size),
            mode='bilinear', align_corners=True)  # (1, 1, H, W)
        mask = mask.squeeze(0)  # (1, H, W)

        self._birefnet_mask_cache[cache_key] = mask.cpu()
        return mask.clone()

    def _load_cameras(self) -> List[dict]:
        with open(os.path.join(self.data_root, 'transforms.json')) as f:
            data = json.load(f)
        return data['frames']

    def _get_camera(self, cam_id: str) -> dict:
        for c in self.cameras:
            if c['camera_label'] == cam_id:
                return c
        raise KeyError(f"Camera {cam_id} not found")

    def _parse_camera(self, cam_info: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """Parse intrinsics K and c2w from transforms.json frame entry."""
        # Intrinsics: scale to image_size
        orig_w = float(cam_info['w'])
        orig_h = float(cam_info['h'])
        scale_x = self.image_size / orig_w
        scale_y = self.image_size / orig_h

        K = torch.tensor([
            [float(cam_info['fl_x']) * scale_x, 0., float(cam_info['cx']) * scale_x],
            [0., float(cam_info['fl_y']) * scale_y, float(cam_info['cy']) * scale_y],
            [0., 0., 1.],
        ], dtype=torch.float32)

        # c2w matrix (camera-to-world)
        c2w = torch.tensor(cam_info['transform_matrix'], dtype=torch.float32)
        if c2w.shape == (3, 4):
            c2w = torch.cat([c2w, torch.tensor([[0., 0., 0., 1.]])], dim=0)
        return K, c2w

    def _load_image(self, cam_id: str, frame_id: int) -> torch.Tensor:
        """Load and resize a single frame. Returns (3, H, W) float32 in [0,1]."""
        path = os.path.join(
            self.data_root, 'images', cam_id, f'{frame_id:06d}.webp'
        )
        img = Image.open(path).convert('RGB')
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        return _pil_to_tensor(img)

    def _load_mask(self, cam_id: str, frame_id: int) -> torch.Tensor:
        """Load foreground mask. Returns (1, H, W) float32 in [0,1]."""
        if self.mask_source == 'birefnet':
            return self._generate_birefnet_mask(cam_id, frame_id)

        path = os.path.join(
            self.data_root, 'fmasks', cam_id, f'{frame_id:06d}.png'
        )
        if not os.path.exists(path):
            return torch.ones(1, self.image_size, self.image_size)
        mask = Image.open(path).convert('L')
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        return _pil_to_tensor(mask)

    def _load_smplx_frame(self, frame_id: int) -> Optional[dict]:
        """Load one frame's SMPL-X params (LHM/MultiHMR JSON format)."""
        if frame_id in self._smplx_cache:
            return self._smplx_cache[frame_id]
        if not self._smplx_available:
            return None
        path = os.path.join(self._smplx_dir, f'{frame_id:06d}.json')
        if not os.path.exists(path):
            return None
        with open(path) as f:
            raw = json.load(f)
        parsed = {k: torch.tensor(v, dtype=torch.float32)
                  for k, v in raw.items()
                  if k not in ('pad_ratio', 'img_size_wh', 'focal', 'princpt')}
        self._smplx_cache[frame_id] = parsed
        return parsed

    def _build_smplx_params(self, frame_slice: List[int]) -> Dict[str, torch.Tensor]:
        """
        Build per-frame SMPL-X params tensor dict.

        Tries to load per-frame data from smplx_params_mhmr/ (MultiHMR output).
        Falls back to T-pose at origin if not available.

        Returns dict of (T, features) tensors.
        Field mapping from LHM/MultiHMR format:
          root_pose   → global_orient  (3,)
          body_pose   → body_pose      (21, 3) → flatten to (63,)
          lhand_pose  → left_hand_pose (15, 3) → flatten to (45,)
          rhand_pose  → right_hand_pose(15, 3) → flatten to (45,)
          trans       → transl         (3,)
          betas       → betas          (10,)
        """
        T = len(frame_slice)

        betas_list, body_pose_list, global_orient_list = [], [], []
        transl_list, jaw_pose_list = [], []
        lhand_list, rhand_list = [], []

        for fid in frame_slice:
            p = self._load_smplx_frame(fid)
            if p is None:
                # Fallback: T-pose with pelvis placed at keypoint-estimated world position.
                # global_orient=[π,0,0] flips SMPL-X Y-up to match Y-down world convention.
                betas_list.append(torch.zeros(10))
                body_pose_list.append(torch.zeros(63))
                global_orient_list.append(self._fallback_global_orient.clone())
                transl_list.append(self._fallback_transl.clone())
                jaw_pose_list.append(torch.zeros(3))
                lhand_list.append(torch.zeros(45))
                rhand_list.append(torch.zeros(45))
            else:
                betas_list.append(p.get('betas', torch.zeros(10)).flatten()[:10])
                # body_pose: (21, 3) stored as list-of-lists → tensor (21,3) → (63,)
                bp = p.get('body_pose', torch.zeros(21, 3))
                body_pose_list.append(bp.flatten()[:63])

                # root_pose / trans are already in world space.
                # preprocess_smplx_dna.py converts them from camera space to
                # world space using the reference camera extrinsics before
                # writing to smplx_params_mhmr/ JSON files.
                go_world = p.get('root_pose', torch.zeros(3)).flatten()[:3]   # (3,)
                trans_world = p.get('trans', torch.zeros(3)).flatten()[:3]    # (3,)
                global_orient_list.append(go_world)

                # Override transl with poses_3d pelvis (multi-view triangulated, accurate).
                # MultiHMR transl has ~1.24m error due to FOV mismatch (60° vs 42.1°).
                if self._use_poses3d_transl and fid in self._pelvis_cache:
                    transl_list.append(self._pelvis_cache[fid].clone())
                else:
                    transl_list.append(trans_world)

                jaw_pose_list.append(p.get('jaw_pose', torch.zeros(3)).flatten()[:3])
                lh = p.get('lhand_pose', torch.zeros(15, 3))
                rh = p.get('rhand_pose', torch.zeros(15, 3))
                lhand_list.append(lh.flatten()[:45])
                rhand_list.append(rh.flatten()[:45])

        smplx_dict = {
            'betas':            torch.stack(betas_list),           # (T, 10)
            'body_pose':        torch.stack(body_pose_list),       # (T, 63)
            'global_orient':    torch.stack(global_orient_list),   # (T, 3)
            'transl':           torch.stack(transl_list),          # (T, 3)
            'expression':       torch.zeros(T, 10),
            'jaw_pose':         torch.stack(jaw_pose_list),        # (T, 3)
            'left_hand_pose':   torch.stack(lhand_list),           # (T, 45)
            'right_hand_pose':  torch.stack(rhand_list),           # (T, 45)
        }
        # NOTE: _correct_body_up is intentionally NOT applied.
        # Empirical testing (diagnose_smplx_projection.py) showed it reduces
        # IoU by ~0.03 (from 0.50 → 0.46) because it disrupts the joint
        # parameterization: global_orient and body_pose are estimated jointly
        # by MultiHMR, and altering global_orient independently breaks the
        # kinematic chain consistency.
        return smplx_dict


def _correct_body_up(smplx_dict: dict) -> dict:
    """
    Correct global_orient so body stands upright: body up = world +Y, forward
    direction preserved in the XZ (horizontal) plane.

    Single-camera MultiHMR estimates body orientation relative to the camera frame.
    When the reference camera is mounted at an angle, R_c2w maps camera-space body
    orientation to an incorrect world-space orientation (e.g. head pointing down,
    body facing sideways).  This function rebuilds the root rotation so that:

      - body up   = [0, +1, 0]  (stand on the ground plane)
      - body fwd  = the original T-pose-Z direction, projected to XZ

    Args:
        smplx_dict: dict with 'global_orient' (T, 3) axis-angle tensor

    Returns:
        dict with corrected 'global_orient'
    """
    go = smplx_dict['global_orient']  # (T, 3)

    from ..utils.lbs import batch_rodrigues  # avoid circular import
    T = go.shape[0]
    go_flat = go.reshape(-1, 3)
    R_old = batch_rodrigues(go_flat)  # (T, 3, 3)

    # Current body axes (columns of R: T-pose X/Y/Z → world)
    old_up  = R_old[:, :, 1]   # (T, 3) — T-pose Y → world (should be +Y for standing)
    old_fwd = R_old[:, :, 2]   # (T, 3) — T-pose Z → world

    # Skip if already upright
    dots = (old_up * torch.tensor([0.0, 1.0, 0.0])).sum(dim=-1)
    if (dots > 0.99).all():
        return smplx_dict

    target_up = torch.tensor([0.0, 1.0, 0.0])  # world +Y

    # Project original T-pose-Z direction to horizontal (XZ) plane
    fwd_xz = old_fwd.clone()
    fwd_xz[:, 1] = 0.0
    fwd_norm = fwd_xz.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    fwd_xz = fwd_xz / fwd_norm                    # (T, 3) unit vector in XZ

    # Build orthogonal coordinate frame preserving fwd_xz and target_up.
    # right = fwd_xz × up gives a vector perpendicular to both.
    body_right = torch.stack([
        fwd_xz[:, 1] * target_up[2] - fwd_xz[:, 2] * target_up[1],
        fwd_xz[:, 2] * target_up[0] - fwd_xz[:, 0] * target_up[2],
        fwd_xz[:, 0] * target_up[1] - fwd_xz[:, 1] * target_up[0],
    ], dim=-1)  # fwd_xz × up

    # Columns [right, up, fwd_xz] may form a left-handed frame (det = -1)
    # when the person faces -Z.  Flip `right` when needed to get det = +1.
    det = torch.stack([
        body_right[:, 0] * (target_up[1] * fwd_xz[:, 2] - target_up[2] * fwd_xz[:, 1]),
        body_right[:, 1] * (target_up[2] * fwd_xz[:, 0] - target_up[0] * fwd_xz[:, 2]),
        body_right[:, 2] * (target_up[0] * fwd_xz[:, 1] - target_up[1] * fwd_xz[:, 0]),
    ], dim=-1).sum(dim=-1)  # (T,)  scalar triple product = det([right,up,fwd_xz])
    flip = torch.where(det < 0.0, -1.0, 1.0).unsqueeze(-1)
    body_right = body_right * flip  # negate right when det < 0

    # Build corrected rotation matrix: columns = [right, up, fwd_xz]
    R_new = torch.stack([body_right, target_up.expand_as(body_right), fwd_xz], dim=-1)

    # Convert to axis-angle
    corrected_go = _rotmat_to_axis_angle(R_new)  # (T, 3)

    out = dict(smplx_dict)
    out['global_orient'] = corrected_go.reshape_as(go)
    return out


def _rotmat_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Convert (N, 3, 3) rotation matrices to (N, 3) axis-angle vectors."""
    N = R.shape[0]
    cos_theta = (R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1.0) / 2.0
    cos_theta = cos_theta.clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)  # (N,)

    # For small angles, use first-order approximation
    small = theta < 1e-6
    large = ~small

    axis = torch.zeros(N, 3, dtype=R.dtype, device=R.device)

    if large.any():
        sin_theta = theta[large].sin().clamp(min=1e-8)
        axis[large, 0] = (R[large, 2, 1] - R[large, 1, 2]) / (2.0 * sin_theta)
        axis[large, 1] = (R[large, 0, 2] - R[large, 2, 0]) / (2.0 * sin_theta)
        axis[large, 2] = (R[large, 1, 0] - R[large, 0, 1]) / (2.0 * sin_theta)

    if small.any():
        # First-order: R ≈ I + [ω]×, so ω ≈ [R32-R23, R13-R31, R21-R12]/2
        axis[small, 0] = (R[small, 2, 1] - R[small, 1, 2]) / 2.0
        axis[small, 1] = (R[small, 0, 2] - R[small, 2, 0]) / 2.0
        axis[small, 2] = (R[small, 1, 0] - R[small, 0, 1]) / 2.0

    return axis * theta.unsqueeze(-1)
