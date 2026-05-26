"""
DNARenderingDataset: multi-sequence DNA-Rendering dataset (Stage 1+).

Scans a root directory of pre-processed sequences (each with the same
structure as DebugSingleSequenceDataset) and treats each (sequence,
frame_start, camera_subset) triple as one training item.

Directory structure (per sequence):
  <root>/<seq_id>/transforms.json
  <root>/<seq_id>/images/{cam_id}/{frame:06d}.webp
  <root>/<seq_id>/fmasks/{cam_id}/{frame:06d}.png
  <root>/<seq_id>/smplx_params_mhmr/{frame:06d}.json

__getitem__ returns the same dict format as DebugSingleSequenceDataset.
"""

from __future__ import annotations
import json
import os
import random
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF


class DNARenderingDataset(Dataset):
    """
    Multi-sequence DNA-Rendering dataset.

    Args:
        data_root:        root directory containing processed sequence subdirs
        num_frames:       consecutive frames per item (T)
        num_views:        cameras per item (randomly sampled)
        image_size:       resize target (square)
        split:            'train' or 'val'
        min_frames:       skip sequences with fewer frames than this
        require_smplx:    if True, only include sequences with smplx_params_mhmr/
        max_sequences:    cap number of sequences (for quick debugging)
    """

    def __init__(
        self,
        data_root: str,
        num_frames: int = 16,
        num_views: int = 4,
        image_size: int = 512,
        split: str = 'train',
        min_frames: int = 32,
        require_smplx: bool = True,
        max_sequences: Optional[int] = None,
    ):
        self.data_root  = data_root
        self.num_frames = num_frames
        self.num_views  = num_views
        self.image_size = image_size
        self.split      = split

        self.sequences = self._scan_sequences(
            data_root, min_frames, require_smplx, max_sequences
        )
        if not self.sequences:
            raise RuntimeError(f"No valid sequences found in {data_root}")

        # Build flat index: (seq_idx, frame_start) pairs
        self._index = []
        for si, seq in enumerate(self.sequences):
            n_valid = seq['n_frames'] - num_frames + 1
            if n_valid > 0:
                self._index.extend([(si, fs) for fs in range(n_valid)])

        # Shuffle for train; keep ordered for val
        if split == 'val':
            self._index = self._index[::max(1, len(self._index) // 200)]
        else:
            random.shuffle(self._index)

        print(f"[DNARenderingDataset] {len(self.sequences)} seqs, "
              f"{len(self._index)} items ({split})")

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        si, frame_start = self._index[idx]
        seq = self.sequences[si]

        cam_ids_all = seq['cam_ids']
        if self.split == 'val':
            cam_ids = cam_ids_all[:self.num_views]
        else:
            perm = torch.randperm(len(cam_ids_all))[:self.num_views].tolist()
            cam_ids = [cam_ids_all[i] for i in perm]

        frame_ids = seq['frame_ids'][frame_start: frame_start + self.num_frames]
        root      = seq['root']

        images_list, masks_list, Ks_list, c2w_list = [], [], [], []
        cameras = seq['cameras']

        for cam_id in cam_ids:
            cam_info = cameras[cam_id]
            K, c2w = self._parse_camera(cam_info)

            imgs, msks = [], []
            for fid in frame_ids:
                imgs.append(self._load_image(root, cam_id, fid))
                msks.append(self._load_mask(root, cam_id, fid))

            images_list.append(torch.stack(imgs))   # (T, 3, H, W)
            masks_list.append(torch.stack(msks))    # (T, 1, H, W)
            Ks_list.append(K)
            c2w_list.append(c2w)

        smplx_params = self._load_smplx(root, frame_ids, seq.get('smplx_dir'))

        return {
            'images':       torch.stack(images_list),   # (V, T, 3, H, W)
            'masks':        torch.stack(masks_list),    # (V, T, 1, H, W)
            'Ks':           torch.stack(Ks_list),       # (V, 3, 3)
            'viewmats':     torch.stack(c2w_list),      # (V, 4, 4)
            'smplx_params': smplx_params,
            'frame_ids':    torch.tensor(frame_ids, dtype=torch.long),
            'view_ids':     torch.tensor(
                [cam_ids_all.index(c) for c in cam_ids], dtype=torch.long
            ),
        }

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _scan_sequences(self, root, min_frames, require_smplx, max_seq):
        seqs = []
        entries = sorted(os.listdir(root))
        for name in entries:
            path = os.path.join(root, name)
            tf   = os.path.join(path, 'transforms.json')
            if not os.path.isfile(tf):
                continue
            smplx_dir = os.path.join(path, 'smplx_params_mhmr')
            if require_smplx and not os.path.isdir(smplx_dir):
                continue

            with open(tf) as f:
                data = json.load(f)
            frames_meta = data['frames']
            cameras = {
                c['camera_label']: c for c in frames_meta
            }
            cam_ids = sorted(cameras.keys())
            if not cam_ids:
                continue

            # Count actual image files
            first_cam = cam_ids[0]
            img_dir   = os.path.join(path, 'images', first_cam)
            if not os.path.isdir(img_dir):
                continue
            frame_files = sorted(f for f in os.listdir(img_dir) if f.endswith('.webp'))
            if len(frame_files) < min_frames:
                continue

            frame_ids_seq = [int(os.path.splitext(f)[0]) for f in frame_files]

            seqs.append({
                'root':      path,
                'name':      name,
                'cameras':   cameras,
                'cam_ids':   cam_ids,
                'frame_ids': frame_ids_seq,
                'n_frames':  len(frame_ids_seq),
                'smplx_dir': smplx_dir if os.path.isdir(smplx_dir) else None,
            })
            if max_seq and len(seqs) >= max_seq:
                break
        return seqs

    def _parse_camera(self, cam_info: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_w, orig_h = float(cam_info['w']), float(cam_info['h'])
        sx = self.image_size / orig_w
        sy = self.image_size / orig_h
        K = torch.tensor([
            [cam_info['fl_x'] * sx, 0., cam_info['cx'] * sx],
            [0., cam_info['fl_y'] * sy, cam_info['cy'] * sy],
            [0., 0., 1.],
        ], dtype=torch.float32)
        c2w = torch.tensor(cam_info['transform_matrix'], dtype=torch.float32)
        if c2w.shape == (3, 4):
            c2w = torch.cat([c2w, torch.tensor([[0., 0., 0., 1.]])], dim=0)
        return K, c2w

    def _load_image(self, root, cam_id, fid):
        path = os.path.join(root, 'images', cam_id, f'{fid:06d}.webp')
        img = Image.open(path).convert('RGB')
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        return TF.to_tensor(img)

    def _load_mask(self, root, cam_id, fid):
        path = os.path.join(root, 'fmasks', cam_id, f'{fid:06d}.png')
        if not os.path.exists(path):
            return torch.ones(1, self.image_size, self.image_size)
        mask = Image.open(path).convert('L')
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        return TF.to_tensor(mask)

    def _load_smplx(self, root, frame_ids, smplx_dir):
        T = len(frame_ids)
        betas, body_pose, global_orient, transl = [], [], [], []
        jaw_pose, lhand, rhand = [], [], []

        for fid in frame_ids:
            p = None
            if smplx_dir:
                path = os.path.join(smplx_dir, f'{fid:06d}.json')
                if os.path.isfile(path):
                    with open(path) as f:
                        raw = json.load(f)
                    p = {k: torch.tensor(v, dtype=torch.float32)
                         for k, v in raw.items()
                         if k not in ('pad_ratio', 'img_size_wh', 'focal', 'princpt')}

            if p is None:
                betas.append(torch.zeros(10))
                body_pose.append(torch.zeros(63))
                global_orient.append(torch.zeros(3))
                transl.append(torch.zeros(3))
                jaw_pose.append(torch.zeros(3))
                lhand.append(torch.zeros(45))
                rhand.append(torch.zeros(45))
            else:
                betas.append(p.get('betas', torch.zeros(10)).flatten()[:10])
                bp = p.get('body_pose', torch.zeros(21, 3))
                body_pose.append(bp.flatten()[:63])
                global_orient.append(p.get('root_pose', torch.zeros(3)).flatten()[:3])
                transl.append(p.get('trans', torch.zeros(3)).flatten()[:3])
                jaw_pose.append(p.get('jaw_pose', torch.zeros(3)).flatten()[:3])
                lh = p.get('lhand_pose', torch.zeros(15, 3))
                rh = p.get('rhand_pose', torch.zeros(15, 3))
                lhand.append(lh.flatten()[:45])
                rhand.append(rh.flatten()[:45])

        return {
            'betas':            torch.stack(betas),
            'body_pose':        torch.stack(body_pose),
            'global_orient':    torch.stack(global_orient),
            'transl':           torch.stack(transl),
            'expression':       torch.zeros(T, 10),
            'jaw_pose':         torch.stack(jaw_pose),
            'left_hand_pose':   torch.stack(lhand),
            'right_hand_pose':  torch.stack(rhand),
        }
