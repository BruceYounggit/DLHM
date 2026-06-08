"""
MVHumanNetppDataset: loads MVHumanNet++ 10-demo data for GDHM training.

Data source: /mnt/d/Datasets/MVHumanNet++/mvhumannet++_10demo/main/

Directory structure:
  {subject_id}/
    cameras/cam_{00..15}/camera.npz  — intrinsic (3,3) + extrinsic (3,4) c2w
    images/cam_{XX}/{frame_id}.jpg   — 1024×1024 RGB
    masks/cam_{XX}/{frame_id}.png    — 1024×1024 foreground mask
    smplx_params/{frame_id}.npz      — per-frame SMPL-X (shared across views)

Train/Val split: sequences 100831-100837 (7) train, 100838-100840 (3) val.

__getitem__ output (same interface as DebugSingleSequenceDataset):
  images:        (N_view, T, 3, H, W)  float32 [0, 1]
  masks:         (N_view, T, 1, H, W)  float32 [0, 1]
  Ks:            (N_view, 3, 3)        intrinsics scaled to image_size
  viewmats:      (N_view, 4, 4)        c2w matrices (OpenGL convention)
  smplx_params:  dict of (T, ...) tensors
  frame_ids:     (T,) int
  view_ids:      (N_view,) int
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import os
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL Image → (C, H, W) float32 [0,1]."""
    arr = np.array(img, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None]
    else:
        arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr) / 255.0


def _load_exr_depth(path: str) -> np.ndarray:
    """Load a single-channel EXR depth map → (H, W) float32."""
    import Imath
    import OpenEXR
    exr = OpenEXR.InputFile(path)
    header = exr.header()
    dw = header['dataWindow']
    w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
    FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)
    # MVHumanNet++ stores depth in channel 'Y'
    raw = exr.channel('Y', FLOAT)
    return np.frombuffer(raw, dtype=np.float32).reshape(h, w)


# Default sequences (used when data_root contains these specific subdirs).
# When data_root points to a flat directory of identities (e.g. full dataset
# train/ or test/), sequences are auto-discovered.
_TRAIN_SEQS = ['100831', '100832', '100833', '100834', '100835', '100836', '100837']
_VAL_SEQS   = ['100838', '100839', '100840']
_ALL_SEQS   = _TRAIN_SEQS + _VAL_SEQS
_NUM_CAMERAS = 16


def _discover_sequences(data_root: str) -> List[str]:
    """Return sorted list of subdirectory names under *data_root* that contain
    an ``images/`` folder (i.e. valid MVHumanNet++ identity directories)."""
    if not os.path.isdir(data_root):
        return []
    seqs = []
    for name in sorted(os.listdir(data_root)):
        d = os.path.join(data_root, name)
        if os.path.isdir(d) and os.path.isdir(os.path.join(d, 'images')):
            seqs.append(name)
    return seqs


class MVHumanNetppDataset(Dataset):
    """Multi-sequence MVHumanNet++ dataset for GDHM training.

    Each item returns num_views randomly selected cameras × num_frames
    consecutive frames from a randomly chosen sequence and frame start.

    Args:
        data_root:   path to MVHumanNet++ main dir (contains subject folders)
        num_frames:  number of consecutive frames per item (T)
        num_views:   number of cameras per item (randomly sampled from 16)
        image_size:  target image resolution (resize to square)
        split:       'train' (seqs 100831-100837) or 'val' (seqs 100838-100840)
    """

    def __init__(
        self,
        data_root: str,
        num_frames: int = 16,
        num_views: int = 4,
        image_size: int = 512,
        split: str = 'train',
        camera_ids: Optional[List[str]] = None,
        sequence_ids: Optional[List[str]] = None,
    ):
        self.data_root   = data_root
        self.num_frames  = num_frames
        self.num_views   = num_views
        self.image_size  = image_size
        self.split       = split
        self.camera_ids  = camera_ids    # None → random; list → fixed cameras
        self.sequence_ids = sequence_ids  # None → use split; list → override

        if sequence_ids is not None:
            seqs = sequence_ids
        else:
            # Auto-discover: look for identity dirs under data_root
            discovered = _discover_sequences(data_root)
            if discovered:
                seqs = discovered
            else:
                # Fall back to hardcoded defaults (10-demo layout)
                seqs = _TRAIN_SEQS if split == 'train' else _VAL_SEQS

        # Sequences with SMPL-X poses that produce NaN joint_transforms in LBS
        # (near-180° rotations → trace ≈ -1 → division by zero in quaternion conversion).
        # These are filtered at the source to avoid NaN gradient/activation events.
        _BLACKLIST = {'102729', '200868', '201081', '201694',
                      '204249', '200515'}

        self.seq_ids = [s for s in seqs
                        if os.path.isdir(os.path.join(data_root, s))
                        and s not in _BLACKLIST]
        if not self.seq_ids:
            raise FileNotFoundError(f"No MVHumanNet++ sequences found in {data_root}")

        # Discover per-sequence metadata
        self._seq_dirs: Dict[str, str] = {}           # seq_id → full path
        self._seq_frame_ids: Dict[str, List[int]] = {} # seq_id → sorted frame ids
        self._seq_n_frames: Dict[str, int] = {}        # seq_id → total frames
        self._seq_cam_params: Dict[str, dict] = {}     # seq_id → {cam_id: {K, c2w}}

        for sid in self.seq_ids:
            seq_dir = os.path.join(data_root, sid)
            self._seq_dirs[sid] = seq_dir

            # Discover frames from first camera's image dir
            img_dir = os.path.join(seq_dir, 'images', 'cam_00')
            frame_files = sorted([
                f for f in os.listdir(img_dir)
                if f.endswith('.jpg') and not f.startswith('A-')
            ])
            frame_ids = [int(os.path.splitext(f)[0]) for f in frame_files]
            self._seq_frame_ids[sid] = frame_ids
            self._seq_n_frames[sid] = len(frame_ids)

            # Load all camera params for this sequence
            cam_params = {}
            for ci in range(_NUM_CAMERAS):
                cam_id = f'cam_{ci:02d}'
                cam_npz = np.load(os.path.join(seq_dir, 'cameras', cam_id, 'camera.npz'))
                K = torch.from_numpy(cam_npz['intrinsic'].astype(np.float32))  # (3, 3)
                ext_3x4_np = cam_npz['extrinsic'].astype(np.float32)  # (3, 4) w2c OpenCV
                R_w2c = torch.from_numpy(ext_3x4_np[:, :3])  # (3, 3)
                t_w2c = torch.from_numpy(ext_3x4_np[:, 3])   # (3,)
                # Invert w2c → c2w (OpenCV): X_world = R^T @ X_cam - R^T @ t
                R_c2w_cv = R_w2c.T                           # (3, 3)
                t_c2w_cv = -(R_c2w_cv @ t_w2c)               # (3,)
                # Convert c2w OpenCV → OpenGL (model expects OpenGL c2w, flips Y/Z later)
                c2w_gl = torch.eye(4)
                c2w_gl[:3, :3] = R_c2w_cv
                c2w_gl[:3, 3]  = t_c2w_cv
                c2w_gl[:3, 1:3] *= -1  # OpenCV → OpenGL: flip Y and Z columns
                c2w = c2w_gl
                # Scale intrinsics to image_size
                orig_w = 1024.0
                orig_h = 1024.0
                sx = self.image_size / orig_w
                sy = self.image_size / orig_h
                K_scaled = K.clone()
                K_scaled[0, 0] *= sx
                K_scaled[1, 1] *= sy
                K_scaled[0, 2] *= sx
                K_scaled[1, 2] *= sy
                cam_params[cam_id] = {'K': K_scaled, 'c2w': c2w}
            self._seq_cam_params[sid] = cam_params

        # Build flat index: (seq_idx, frame_start_idx) pairs
        self._index: List[Tuple[int, int]] = []
        for si, sid in enumerate(self.seq_ids):
            n_valid = self._seq_n_frames[sid] - num_frames + 1
            for fi in range(n_valid):
                self._index.append((si, fi))

        self.all_cam_ids = [f'cam_{i:02d}' for i in range(_NUM_CAMERAS)]

        print(f"[MVHumanNetppDataset] split={split}: {len(self.seq_ids)} sequences, "
              f"{len(self._index)} items, image_size={image_size}")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        si, fi = self._index[idx]
        sid = self.seq_ids[si]
        seq_dir = self._seq_dirs[sid]
        frame_ids = self._seq_frame_ids[sid]
        cam_params = self._seq_cam_params[sid]

        frame_slice = frame_ids[fi: fi + self.num_frames]

        # Sample cameras
        if self.camera_ids is not None:
            sel_cams = [c for c in self.camera_ids if c in cam_params]
        elif self.split == 'val':
            # Deterministic: first num_views cameras
            sel_cams = self.all_cam_ids[:self.num_views]
        else:
            perm = torch.randperm(_NUM_CAMERAS)[:self.num_views].tolist()
            sel_cams = [self.all_cam_ids[i] for i in perm]

        # Load images, masks, depths, normals, Ks, viewmats
        images_list, masks_list, depths_list, normals_list = [], [], [], []
        Ks_list, c2w_list = [], []

        # Paths to depth/normal data from data_lg/
        _depth_candidate = os.path.join('/mnt/d/Datasets/MVHumanNet++/data_lg/mvhuman_depth', sid)
        depth_root = _depth_candidate if os.path.isdir(_depth_candidate) else '/nonexistent'
        _normal_candidate = os.path.join('/mnt/d/Datasets/MVHumanNet++/data_lg/mvhuman_normal', sid)
        normal_root = _normal_candidate if os.path.isdir(_normal_candidate) else '/nonexistent'

        for cam_id in sel_cams:
            cp = cam_params[cam_id]

            imgs, msks, deps, nrms = [], [], [], []
            for fid in frame_slice:
                # Image (filenames are 4-digit: 0025.jpg)
                img_path = os.path.join(seq_dir, 'images', cam_id, f'{fid:04d}.jpg')
                img = Image.open(img_path).convert('RGB')
                img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
                imgs.append(_pil_to_tensor(img))

                # Mask
                msk_path = os.path.join(seq_dir, 'masks', cam_id, f'{fid:04d}.png')
                if os.path.exists(msk_path):
                    msk = Image.open(msk_path).convert('L')
                    msk = msk.resize((self.image_size, self.image_size), Image.NEAREST)
                    msks.append(_pil_to_tensor(msk))
                else:
                    msks.append(torch.ones(1, self.image_size, self.image_size))

                # Depth (EXR, single channel)
                dep_path = os.path.join(depth_root, 'depths', cam_id, f'{fid:04d}.exr')
                if os.path.exists(dep_path):
                    dep = _load_exr_depth(dep_path)
                    dep_t = torch.from_numpy(dep.copy()).unsqueeze(0)  # (1, H, W)
                    dep_t = torch.nn.functional.interpolate(
                        dep_t.unsqueeze(0), size=(self.image_size, self.image_size),
                        mode='bilinear', align_corners=False,
                    ).squeeze(0)
                    deps.append(dep_t)
                else:
                    deps.append(torch.zeros(1, self.image_size, self.image_size))

                # Normal (JPEG, RGB in [0,255] → [-1,1])
                nrm_path = os.path.join(normal_root, 'normal', cam_id, f'{fid:04d}.jpg')
                if os.path.exists(nrm_path):
                    nrm = Image.open(nrm_path).convert('RGB')
                    nrm = nrm.resize((self.image_size, self.image_size), Image.BILINEAR)
                    nrm_t = _pil_to_tensor(nrm)  # (3, H, W) in [0,1]
                    nrm_t = nrm_t * 2.0 - 1.0    # → [-1, 1]
                    nrms.append(nrm_t)
                else:
                    nrms.append(torch.zeros(3, self.image_size, self.image_size))

            images_list.append(torch.stack(imgs, dim=0))   # (T, 3, H, W)
            masks_list.append(torch.stack(msks, dim=0))    # (T, 1, H, W)
            depths_list.append(torch.stack(deps, dim=0))   # (T, 1, H, W)
            normals_list.append(torch.stack(nrms, dim=0))  # (T, 3, H, W)
            Ks_list.append(cp['K'])
            c2w_list.append(cp['c2w'])

        images   = torch.stack(images_list, dim=0)    # (V, T, 3, H, W)
        masks    = torch.stack(masks_list,  dim=0)    # (V, T, 1, H, W)
        depths   = torch.stack(depths_list, dim=0)    # (V, T, 1, H, W)
        normals  = torch.stack(normals_list, dim=0)   # (V, T, 3, H, W)
        Ks       = torch.stack(Ks_list,     dim=0)    # (V, 3, 3)
        viewmats = torch.stack(c2w_list,    dim=0)    # (V, 4, 4)

        smplx_params = self._load_smplx_params(seq_dir, frame_slice)

        return {
            'images':       images,
            'masks':        masks,
            'depths':       depths,
            'normals':      normals,
            'Ks':           Ks,
            'viewmats':     viewmats,
            'smplx_params': smplx_params,
            'frame_ids':    torch.tensor(frame_slice, dtype=torch.long),
            'view_ids':     torch.tensor(
                [self.all_cam_ids.index(c) for c in sel_cams], dtype=torch.long
            ),
        }

    def get_specific_window(
        self, sid: str, start_frame_idx: int, num_frames: int,
        camera_ids: List[str],
    ) -> Dict[str, torch.Tensor]:
        """Load a specific T-frame window from a specific sequence.

        Unlike __getitem__ which uses the flat random index, this method
        directly requests ``[start_frame_idx : start_frame_idx+num_frames]``
        from sequence ``sid`` with fixed cameras.

        Returns the same dict format as __getitem__ (no batch dimension).
        """
        seq_dir = self._seq_dirs[sid]
        frame_ids = self._seq_frame_ids[sid]
        cam_params = self._seq_cam_params[sid]

        frame_slice = frame_ids[start_frame_idx:start_frame_idx + num_frames]

        images_list, masks_list, depths_list, normals_list = [], [], [], []
        Ks_list, c2w_list = [], []

        depth_root = os.path.join('/mnt/d/Datasets/MVHumanNet++/data_lg/mvhuman_depth', sid)
        normal_root = os.path.join('/mnt/d/Datasets/MVHumanNet++/data_lg/mvhuman_normal', sid)

        for cam_id in camera_ids:
            cp = cam_params[cam_id]
            imgs, msks, deps, nrms = [], [], [], []
            for fid in frame_slice:
                img_path = os.path.join(seq_dir, 'images', cam_id, f'{fid:04d}.jpg')
                img = Image.open(img_path).convert('RGB')
                img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
                imgs.append(_pil_to_tensor(img))

                msk_path = os.path.join(seq_dir, 'masks', cam_id, f'{fid:04d}.png')
                if os.path.exists(msk_path):
                    msk = Image.open(msk_path).convert('L')
                    msk = msk.resize((self.image_size, self.image_size), Image.NEAREST)
                    msks.append(_pil_to_tensor(msk))
                else:
                    msks.append(torch.ones(1, self.image_size, self.image_size))

                dep_path = os.path.join(depth_root, 'depths', cam_id, f'{fid:04d}.exr')
                if os.path.exists(dep_path):
                    dep = _load_exr_depth(dep_path)
                    dep_t = torch.from_numpy(dep.copy()).unsqueeze(0)
                    dep_t = torch.nn.functional.interpolate(
                        dep_t.unsqueeze(0), size=(self.image_size, self.image_size),
                        mode='bilinear', align_corners=False,
                    ).squeeze(0)
                    deps.append(dep_t)
                else:
                    deps.append(torch.zeros(1, self.image_size, self.image_size))

                nrm_path = os.path.join(normal_root, 'normal', cam_id, f'{fid:04d}.jpg')
                if os.path.exists(nrm_path):
                    nrm = Image.open(nrm_path).convert('RGB')
                    nrm = nrm.resize((self.image_size, self.image_size), Image.BILINEAR)
                    nrm_t = _pil_to_tensor(nrm) * 2.0 - 1.0
                    nrms.append(nrm_t)
                else:
                    nrms.append(torch.zeros(3, self.image_size, self.image_size))

            images_list.append(torch.stack(imgs, dim=0))
            masks_list.append(torch.stack(msks, dim=0))
            depths_list.append(torch.stack(deps, dim=0))
            normals_list.append(torch.stack(nrms, dim=0))
            Ks_list.append(cp['K'])
            c2w_list.append(cp['c2w'])

        images   = torch.stack(images_list, dim=0)    # (V, T, 3, H, W)
        masks    = torch.stack(masks_list,  dim=0)    # (V, T, 1, H, W)
        depths   = torch.stack(depths_list, dim=0)    # (V, T, 1, H, W)
        normals  = torch.stack(normals_list, dim=0)   # (V, T, 3, H, W)
        Ks       = torch.stack(Ks_list,     dim=0)    # (V, 3, 3)
        viewmats = torch.stack(c2w_list,    dim=0)    # (V, 4, 4)

        smplx_params = self._load_smplx_params(seq_dir, frame_slice)

        return {
            'images':       images,
            'masks':        masks,
            'depths':       depths,
            'normals':      normals,
            'Ks':           Ks,
            'viewmats':     viewmats,
            'smplx_params': smplx_params,
            'frame_ids':    torch.tensor(frame_slice, dtype=torch.long),
            'view_ids':     torch.tensor(
                [self.all_cam_ids.index(c) for c in camera_ids], dtype=torch.long
            ),
        }

    def _load_smplx_params(
        self, seq_dir: str, frame_ids: List[int]
    ) -> Dict[str, torch.Tensor]:
        """Load per-frame SMPL-X params from MVHumanNet++ .npz files.

        MVHumanNet++ stores 6-dim PCA hand poses (vs 45-dim in DNA-Rendering).
        We pad hand poses to 45-dim with zeros for compatibility.
        """
        T = len(frame_ids)

        betas_list, body_pose_list, global_orient_list = [], [], []
        transl_list, jaw_pose_list = [], []
        lhand_list, rhand_list, expr_list = [], [], []

        # Auto-detect SMPL directory: full dataset uses smplx_params_new/
        smpl_dir = 'smplx_params_new' if os.path.isdir(os.path.join(seq_dir, 'smplx_params_new')) else 'smplx_params'
        for fid in frame_ids:
            smpl_path = os.path.join(seq_dir, smpl_dir, f'{fid:04d}.npz')
            if os.path.exists(smpl_path):
                p = np.load(smpl_path)
                betas_list.append(torch.from_numpy(
                    p['betas'].astype(np.float32)).flatten()[:10])
                body_pose_list.append(torch.from_numpy(
                    p['body_pose'].astype(np.float32)).flatten()[:63])
                global_orient_list.append(torch.from_numpy(
                    p['global_orient'].astype(np.float32)).flatten()[:3])
                transl_list.append(torch.from_numpy(
                    p['transl'].astype(np.float32)).flatten()[:3])
                jaw_pose_list.append(torch.from_numpy(
                    p['jaw_pose'].astype(np.float32)).flatten()[:3])
                expr_list.append(torch.from_numpy(
                    p.get('expression', np.zeros(10, dtype=np.float32))
                    .astype(np.float32)).flatten()[:10])

                # Hand poses: MVHumanNet++ stores 6-dim PCA, pad to 45-dim
                lh_raw = p.get('left_hand_pose', np.zeros(6, dtype=np.float32))
                rh_raw = p.get('right_hand_pose', np.zeros(6, dtype=np.float32))
                lh = np.zeros(45, dtype=np.float32)
                rh = np.zeros(45, dtype=np.float32)
                lh[:min(len(lh_raw.flatten()), 6)] = lh_raw.flatten()[:6]
                rh[:min(len(rh_raw.flatten()), 6)] = rh_raw.flatten()[:6]
                lhand_list.append(torch.from_numpy(lh))
                rhand_list.append(torch.from_numpy(rh))
            else:
                # Fallback: zero params
                betas_list.append(torch.zeros(10))
                body_pose_list.append(torch.zeros(63))
                global_orient_list.append(torch.zeros(3))
                transl_list.append(torch.zeros(3))
                jaw_pose_list.append(torch.zeros(3))
                expr_list.append(torch.zeros(10))
                lhand_list.append(torch.zeros(45))
                rhand_list.append(torch.zeros(45))

        return {
            'betas':            torch.stack(betas_list),           # (T, 10)
            'body_pose':        torch.stack(body_pose_list),       # (T, 63)
            'global_orient':    torch.stack(global_orient_list),   # (T, 3)
            'transl':           torch.stack(transl_list),          # (T, 3)
            'expression':       torch.stack(expr_list),            # (T, 10)
            'jaw_pose':         torch.stack(jaw_pose_list),        # (T, 3)
            'left_hand_pose':   torch.stack(lhand_list),           # (T, 45)
            'right_hand_pose':  torch.stack(rhand_list),           # (T, 45)
        }


class RandomWindowDataset(Dataset):
    """Infinite dataset that yields random temporal windows from a sequence pool.

    Designed for DataLoader with num_workers > 0 to parallelize I/O-heavy
    get_specific_window calls. Each __getitem__ randomly picks a sequence,
    start index, and camera subset, then loads the full window.

    Args:
        ds:        MVHumanNetppDataset instance (for get_specific_window)
        seq_pool:  list of sequence IDs to sample from
        seq_meta:  dict sid → {'max_start': int} (maximum valid start_idx)
        T:         number of consecutive frames per window
        V:         number of camera views per window
        length:    virtual dataset length (controls "epoch" size; use a large
                   value so DataLoader never runs out)
    """

    def __init__(
        self,
        ds: MVHumanNetppDataset,
        seq_pool: List[str],
        seq_meta: Dict[str, dict],
        T: int = 8,
        V: int = 4,
        length: int = 1000000,
    ):
        self.ds = ds
        self.seq_pool = seq_pool
        self.seq_meta = seq_meta
        self.T = T
        self.V = V
        self._length = length

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Dict:
        sid = random.choice(self.seq_pool)
        meta = self.seq_meta[sid]
        start_idx = random.randint(0, meta['max_start'])
        cam_idx = random.sample(range(16), self.V)
        cam_ids = [f'cam_{i:02d}' for i in cam_idx]
        window = self.ds.get_specific_window(sid, start_idx, self.T, cam_ids)
        return {
            'sid': sid,
            'start_idx': start_idx,
            'window': window,
        }
