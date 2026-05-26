"""
ActorsHQDataset: cross-domain evaluation dataset (Stage 1+).

Directory structure:
  <root>/Actor{N}/Sequence{M}/4x/
    calibration.csv    – camera parameters (normalized)
    rgbs/Cam{ID}/Cam{ID}_rgb{frame:06d}.jpg
    masks/Cam{ID}/Cam{ID}_mask{frame:06d}.png
  <root>/Actor{N}/Sequence{M}/scene.json  – {num_frames: N}

Calibration CSV columns:
  name, w, h, rx, ry, rz, tx, ty, tz, fx, fy, px, py
  where:
    rx,ry,rz  – Rodrigues rotation vector (world-to-camera)
    tx,ty,tz  – translation (world-to-camera)
    fx,fy     – normalized focal lengths (multiply by w,h for pixel coords)
    px,py     – normalized principal point

__getitem__ returns same dict format as DebugSingleSequenceDataset.
"""

from __future__ import annotations
import csv
import json
import os
import random
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF


class ActorsHQDataset(Dataset):
    """
    ActorsHQ cross-domain test/eval dataset.

    Args:
        data_root:    root directory containing Actor{N}/Sequence{M}/ subdirs
        num_frames:   consecutive frames per item (T)
        num_views:    cameras per item (randomly sampled)
        image_size:   resize target (square)
        split:        'train' or 'val'
        actors:       list of actor IDs to include (e.g. ['Actor01']); None = all
        sequences:    list of sequence IDs (e.g. ['Sequence1']); None = all
        downscale:    '4x' (default) or '2x' — choose resolution
    """

    def __init__(
        self,
        data_root: str,
        num_frames: int = 16,
        num_views: int = 4,
        image_size: int = 512,
        split: str = 'val',
        actors: Optional[List[str]] = None,
        sequences: Optional[List[str]] = None,
        downscale: str = '4x',
    ):
        self.data_root  = data_root
        self.num_frames = num_frames
        self.num_views  = num_views
        self.image_size = image_size
        self.split      = split
        self.downscale  = downscale

        self.seqs = self._scan_sequences(data_root, actors, sequences, downscale)
        if not self.seqs:
            raise RuntimeError(f"No valid ActorsHQ sequences found in {data_root}")

        self._index = []
        for si, seq in enumerate(self.seqs):
            n_valid = seq['n_frames'] - num_frames + 1
            if n_valid > 0:
                self._index.extend([(si, fs) for fs in range(n_valid)])

        if split == 'val':
            # Fixed sparse sample for evaluation
            step = max(1, len(self._index) // 100)
            self._index = self._index[::step]

        print(f"[ActorsHQDataset] {len(self.seqs)} seq(s), {len(self._index)} items ({split})")

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        si, frame_start = self._index[idx]
        seq = self.seqs[si]

        cam_ids_all = seq['cam_ids']
        if self.split == 'val':
            cam_ids = cam_ids_all[:self.num_views]
        else:
            perm = torch.randperm(len(cam_ids_all))[:self.num_views].tolist()
            cam_ids = [cam_ids_all[i] for i in perm]

        frame_ids = list(range(frame_start, frame_start + self.num_frames))
        root_4x   = seq['root_4x']
        cameras   = seq['cameras']

        images_list, masks_list, Ks_list, c2w_list = [], [], [], []
        for cam_id in cam_ids:
            cam_info = cameras[cam_id]
            K, c2w   = self._parse_camera(cam_info)

            imgs, msks = [], []
            for fid in frame_ids:
                imgs.append(self._load_image(root_4x, cam_id, fid))
                msks.append(self._load_mask(root_4x, cam_id, fid))

            images_list.append(torch.stack(imgs))
            masks_list.append(torch.stack(msks))
            Ks_list.append(K)
            c2w_list.append(c2w)

        # ActorsHQ has no SMPL-X params by default — return zeros (for eval)
        smplx_params = self._zero_smplx(self.num_frames)

        return {
            'images':       torch.stack(images_list),
            'masks':        torch.stack(masks_list),
            'Ks':           torch.stack(Ks_list),
            'viewmats':     torch.stack(c2w_list),
            'smplx_params': smplx_params,
            'frame_ids':    torch.tensor(frame_ids, dtype=torch.long),
            'view_ids':     torch.tensor(
                [cam_ids_all.index(c) for c in cam_ids], dtype=torch.long
            ),
        }

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _scan_sequences(self, root, actors, sequences, downscale):
        seqs = []
        for actor in sorted(os.listdir(root)):
            if actors and actor not in actors:
                continue
            actor_dir = os.path.join(root, actor)
            if not os.path.isdir(actor_dir):
                continue
            for seq_name in sorted(os.listdir(actor_dir)):
                if sequences and seq_name not in sequences:
                    continue
                seq_dir  = os.path.join(actor_dir, seq_name)
                root_4x  = os.path.join(seq_dir, downscale)
                calib_f  = os.path.join(root_4x, 'calibration.csv')
                scene_f  = os.path.join(seq_dir, 'scene.json')
                if not os.path.isfile(calib_f) or not os.path.isfile(scene_f):
                    continue

                with open(scene_f) as f:
                    scene = json.load(f)
                n_frames = int(scene.get('num_frames', 0))
                if n_frames < self.num_frames:
                    continue

                cameras, cam_ids = self._load_calibration(calib_f)
                if not cam_ids:
                    continue

                seqs.append({
                    'actor':    actor,
                    'sequence': seq_name,
                    'root_4x':  root_4x,
                    'cameras':  cameras,
                    'cam_ids':  cam_ids,
                    'n_frames': n_frames,
                })
        return seqs

    def _load_calibration(self, calib_path: str) -> Tuple[dict, List[str]]:
        """Parse calibration.csv into camera dicts keyed by name."""
        cameras = {}
        cam_ids = []
        with open(calib_path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row['name'].strip()
                cameras[name] = {
                    'w':   int(row['w']),
                    'h':   int(row['h']),
                    'rx':  float(row['rx']),
                    'ry':  float(row['ry']),
                    'rz':  float(row['rz']),
                    'tx':  float(row['tx']),
                    'ty':  float(row['ty']),
                    'tz':  float(row['tz']),
                    'fx':  float(row['fx']),
                    'fy':  float(row['fy']),
                    'px':  float(row['px']),
                    'py':  float(row['py']),
                }
                cam_ids.append(name)
        return cameras, cam_ids

    def _parse_camera(self, cam_info: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert ActorsHQ calibration to K and c2w (OpenGL convention)."""
        w, h = cam_info['w'], cam_info['h']
        sx = self.image_size / w
        sy = self.image_size / h

        # Pixel intrinsics
        fx_px = cam_info['fx'] * w * sx
        fy_px = cam_info['fy'] * h * sy
        cx_px = cam_info['px'] * w * sx
        cy_px = cam_info['py'] * h * sy
        K = torch.tensor([
            [fx_px, 0.,    cx_px],
            [0.,    fy_px, cy_px],
            [0.,    0.,    1.   ],
        ], dtype=torch.float32)

        # World-to-camera rotation from Rodrigues vector
        rvec = np.array([cam_info['rx'], cam_info['ry'], cam_info['rz']], dtype=np.float64)
        import cv2
        R_w2c, _ = cv2.Rodrigues(rvec)  # (3, 3)
        t_w2c    = np.array([cam_info['tx'], cam_info['ty'], cam_info['tz']], dtype=np.float64)

        # Build w2c matrix
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R_w2c
        w2c[:3, 3]  = t_w2c

        # Invert to c2w
        c2w = np.linalg.inv(w2c)

        # Convert from OpenCV (Y-down, Z-forward) to OpenGL (Y-up, Z-backward)
        # by flipping Y and Z columns of the rotation (same as multiplying by diag(1,-1,-1))
        c2w[:3, 1:3] *= -1

        return K, torch.tensor(c2w[:4], dtype=torch.float32)

    def _load_image(self, root_4x: str, cam_id: str, fid: int) -> torch.Tensor:
        path = os.path.join(root_4x, 'rgbs', cam_id, f'{cam_id}_rgb{fid:06d}.jpg')
        img = Image.open(path).convert('RGB')
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        return TF.to_tensor(img)

    def _load_mask(self, root_4x: str, cam_id: str, fid: int) -> torch.Tensor:
        path = os.path.join(root_4x, 'masks', cam_id, f'{cam_id}_mask{fid:06d}.png')
        if not os.path.exists(path):
            return torch.ones(1, self.image_size, self.image_size)
        mask = Image.open(path).convert('L')
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        return TF.to_tensor(mask)

    @staticmethod
    def _zero_smplx(T: int) -> Dict[str, torch.Tensor]:
        return {
            'betas':            torch.zeros(T, 10),
            'body_pose':        torch.zeros(T, 63),
            'global_orient':    torch.zeros(T, 3),
            'transl':           torch.zeros(T, 3),
            'expression':       torch.zeros(T, 10),
            'jaw_pose':         torch.zeros(T, 3),
            'left_hand_pose':   torch.zeros(T, 45),
            'right_hand_pose':  torch.zeros(T, 45),
        }
