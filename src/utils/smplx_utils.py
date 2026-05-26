"""
SMPL-X utilities: model loading, UV LUT construction, LBS computation.

Key outputs:
  uv_xyz_lut:    (H_uv, W_uv, 3)   UV→3D mesh vertex positions (T-pose)
  uv_normal_lut: (H_uv, W_uv, 3)   UV→3D mesh face normals
  uv_valid_mask: (H_uv, W_uv)      bool, True = valid body texel

SMPL-X NPZ UV fields:
  vt: (11313, 2)   UV vertex coordinates ∈ [0,1]
  ft: (20908, 3)   face UV indices  → vt
  f:  (20908, 3)   face 3D indices  → v_template
  v_template: (10475, 3)  T-pose vertex positions
  weights: (10475, 55)    skinning weights
"""

from __future__ import annotations
import os
from typing import Optional, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class SMPLXUtils:
    """
    Loads SMPL-X model and provides UV LUTs and LBS utilities.

    Args:
        smplx_path:    directory containing SMPLX_NEUTRAL.npz etc.
        uv_resolution: target UV texture resolution
        gender:        'neutral' | 'male' | 'female'
    """

    def __init__(
        self,
        smplx_path: str,
        uv_resolution: int = 512,
        gender: str = 'neutral',
    ):
        self.smplx_path = smplx_path
        self.uv_resolution = uv_resolution
        self.gender = gender
        self._model = None
        self._lut_cache: Dict[str, torch.Tensor] = {}

        # Raw SMPL-X mesh data (loaded from .npz directly for efficiency)
        self._vt = None       # UV vertices     (11313, 2)
        self._ft = None       # face UV indices  (20908, 3)
        self._f  = None       # face 3D indices  (20908, 3)
        self._v_template = None  # T-pose verts (10475, 3)
        self._weights = None     # skinning W   (10475, 55)

        self._try_load_model()
        self._try_load_npz()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _try_load_model(self):
        """Load smplx model (for forward pass / per-frame LBS)."""
        # smplx.create expects the *parent* directory of 'smplx' folder
        parent_dir = os.path.dirname(self.smplx_path)
        npz_file = os.path.join(self.smplx_path, f'SMPLX_{self.gender.upper()}.npz')
        if not os.path.exists(npz_file):
            print(f"[WARN] SMPL-X model not found at {npz_file}. "
                  "Download from https://smpl-x.is.tue.mpg.de/")
            return
        try:
            import smplx
            self._model = smplx.create(
                parent_dir, model_type='smplx', gender=self.gender,
                use_pca=False, flat_hand_mean=True,
            )
            self._model.eval()
            for p in self._model.parameters():
                p.requires_grad_(False)
            print("[INFO] SMPL-X model loaded.")
        except Exception as e:
            print(f"[WARN] smplx.create failed: {e}. Install via: pip install smplx")

    def _try_load_npz(self):
        """Load raw NPZ for UV data (faster than smplx forward pass)."""
        npz_file = os.path.join(self.smplx_path, f'SMPLX_{self.gender.upper()}.npz')
        if not os.path.exists(npz_file):
            return
        npz = np.load(npz_file, allow_pickle=True)
        self._vt = npz['vt'].astype(np.float32)          # (11313, 2), ∈ [0,1]
        self._ft = npz['ft'].astype(np.int64)             # (20908, 3)
        self._f  = npz['f'].astype(np.int64)              # (20908, 3)
        self._v_template = npz['v_template'].astype(np.float32)  # (10475, 3)
        self._weights = npz['weights'].astype(np.float32)         # (10475, 55)

    # ------------------------------------------------------------------
    # UV Lookup Table Construction
    # ------------------------------------------------------------------

    def build_uv_luts(
        self,
        betas: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build UV→3D lookup tables in canonical T-pose space.

        The LUT encodes the SMPL-X surface in T-pose (zero body_pose,
        zero global_orient, zero transl).  LBS joint transforms then map
        these canonical positions to posed world space at runtime.

        Args:
            betas: (1, 10) shape parameters for body-shape blending (optional).
                   If None, uses raw v_template (mean shape).

        Returns:
            uv_xyz_lut:    (H, W, 3)  float32  T-pose vertex positions
            uv_normal_lut: (H, W, 3)  float32  T-pose face normals
            uv_valid_mask: (H, W)     bool
        """
        if 'uv_xyz_lut' in self._lut_cache:
            return (
                self._lut_cache['uv_xyz_lut'],
                self._lut_cache['uv_normal_lut'],
                self._lut_cache['uv_valid_mask'],
            )

        H = W = self.uv_resolution

        if self._vt is None:
            print("[WARN] SMPL-X NPZ not loaded. Using placeholder UV LUT.")
            uv_xyz    = torch.zeros(H, W, 3)
            uv_normal = torch.zeros(H, W, 3); uv_normal[..., 2] = 1.0
            uv_valid  = torch.ones(H, W, dtype=torch.bool)
        else:
            # Always T-pose; optionally apply betas shape blending
            v3d = self._get_tpose_verts(betas)   # (V, 3) numpy
            uv_xyz, uv_normal, uv_valid = self._rasterize_uv_lut(H, W, v3d=v3d)

        self._lut_cache['uv_xyz_lut']    = uv_xyz
        self._lut_cache['uv_normal_lut'] = uv_normal
        self._lut_cache['uv_valid_mask'] = uv_valid
        return uv_xyz, uv_normal, uv_valid

    def _get_tpose_verts(self, betas: Optional[torch.Tensor] = None) -> np.ndarray:
        """Return T-pose vertices (zero pose, zero transl) with optional shape."""
        if self._model is not None and betas is not None:
            b = betas.cpu().float()
            if b.dim() == 1:
                b = b.unsqueeze(0)
            with torch.no_grad():
                out = self._model(
                    betas=b[:, :10],
                    body_pose=torch.zeros(b.shape[0], 63),
                    global_orient=torch.zeros(b.shape[0], 3),
                    transl=torch.zeros(b.shape[0], 3),
                    return_verts=True,
                )
            return out.vertices[0].numpy()
        # Fallback: raw template (mean shape)
        return self._v_template

    def _rasterize_uv_lut(self, H: int, W: int, v3d: Optional[np.ndarray] = None):
        """
        Vectorized CPU rasterization: for each UV pixel find its triangle,
        compute barycentric coords, and interpolate 3D position and normal.

        Strategy:
          Per-face bounding box → only test pixels inside bbox per face.
          Avoids O(H*W*F) full broadcast; runs in < 30s for 512×512.
        """
        print(f"[INFO] Building SMPL-X UV LUT ({H}x{W})… ", end='', flush=True)

        vt = self._vt            # (V_uv, 2)
        ft = self._ft            # (F, 3)
        f  = self._f             # (F, 3)
        v3 = v3d if v3d is not None else self._v_template  # (V3d, 3)

        # Pixel grid: uv_u ∈ [0,1] left→right, uv_v ∈ [0,1] bottom→top
        # Image rows go top→bottom so row r → uv_v = 1 - (r+0.5)/H
        uu = (np.arange(W) + 0.5) / W                  # (W,)
        vv = 1.0 - (np.arange(H) + 0.5) / H            # (H,) flipped
        grid_u, grid_v = np.meshgrid(uu, vv)           # (H, W) each

        uv_xyz    = np.zeros((H, W, 3), dtype=np.float32)
        uv_normal = np.zeros((H, W, 3), dtype=np.float32)
        uv_valid  = np.zeros((H, W), dtype=bool)
        # depth buffer: store face-index at each pixel (for z-order tie-break)
        face_buf  = np.full((H, W), -1, dtype=np.int32)

        # Pre-compute face normals
        v3f = v3[f]                                      # (F, 3, 3)
        e1, e2 = v3f[:, 1] - v3f[:, 0], v3f[:, 2] - v3f[:, 0]
        normals = np.cross(e1, e2)
        normals /= (np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-8)

        # UV face vertices
        uvf = vt[ft]             # (F, 3, 2)
        A, B_pt, C_pt = uvf[:, 0], uvf[:, 1], uvf[:, 2]
        AB = B_pt - A; AC = C_pt - A
        denom = AB[:, 0]*AC[:, 1] - AB[:, 1]*AC[:, 0]   # (F,)
        valid_f = np.abs(denom) > 1e-10
        denom = np.where(valid_f, denom, 1.0)

        # Face bounding boxes in pixel coords
        bbox_u_min = np.floor(np.minimum(A[:, 0], np.minimum(B_pt[:, 0], C_pt[:, 0])) * W).astype(int)
        bbox_u_max = np.ceil( np.maximum(A[:, 0], np.maximum(B_pt[:, 0], C_pt[:, 0])) * W).astype(int)
        bbox_v_min_uv = np.minimum(A[:, 1], np.minimum(B_pt[:, 1], C_pt[:, 1]))
        bbox_v_max_uv = np.maximum(A[:, 1], np.maximum(B_pt[:, 1], C_pt[:, 1]))
        # Convert v (uv) → row: row = (1 - uv_v) * H → flip
        bbox_r_min = np.floor((1.0 - bbox_v_max_uv) * H).astype(int)
        bbox_r_max = np.ceil( (1.0 - bbox_v_min_uv) * H).astype(int)

        # Clamp to image bounds
        bbox_u_min = np.clip(bbox_u_min, 0, W)
        bbox_u_max = np.clip(bbox_u_max, 0, W)
        bbox_r_min = np.clip(bbox_r_min, 0, H)
        bbox_r_max = np.clip(bbox_r_max, 0, H)

        F_total = ft.shape[0]
        for fi in range(F_total):
            if not valid_f[fi]:
                continue
            r0, r1 = bbox_r_min[fi], bbox_r_max[fi]
            c0, c1 = bbox_u_min[fi], bbox_u_max[fi]
            if r0 >= r1 or c0 >= c1:
                continue

            # Pixel coords in UV space for this bbox
            pu = grid_u[r0:r1, c0:c1].reshape(-1)       # (P,)
            pv = grid_v[r0:r1, c0:c1].reshape(-1)        # (P,)
            pix = np.stack([pu, pv], axis=-1)             # (P, 2)

            # Barycentric coords
            AP = pix - A[fi]                             # (P, 2)
            u  = (AP[:, 0]*AC[fi, 1] - AP[:, 1]*AC[fi, 0]) / denom[fi]
            v_b = (AB[fi, 0]*AP[:, 1] - AB[fi, 1]*AP[:, 0]) / denom[fi]
            w_b  = 1.0 - u - v_b
            inside = (u >= 0) & (v_b >= 0) & (w_b >= 0)

            if not inside.any():
                continue

            # Convert inside-pixels to global row/col
            rows = np.arange(r0, r1)
            cols = np.arange(c0, c1)
            rr, cc = np.meshgrid(rows, cols, indexing='ij')
            rr_flat = rr.reshape(-1)[inside]
            cc_flat = cc.reshape(-1)[inside]
            u_in   = u[inside]
            v_in   = v_b[inside]
            w_in   = w_b[inside]

            # Interpolate 3D positions
            pos = (w_in[:, None] * v3[f[fi, 0]]
                 + u_in[:, None] * v3[f[fi, 1]]
                 + v_in[:, None] * v3[f[fi, 2]])         # (P_in, 3)

            uv_xyz[rr_flat, cc_flat]    = pos
            uv_normal[rr_flat, cc_flat] = normals[fi]
            uv_valid[rr_flat, cc_flat]  = True

        print("done.")
        print(f"[INFO] Valid UV texels: {uv_valid.sum()} / {H*W} "
              f"({100*uv_valid.mean():.1f}%)")
        return (
            torch.from_numpy(uv_xyz),
            torch.from_numpy(uv_normal),
            torch.from_numpy(uv_valid),
        )

    def save_lut_cache(self, cache_path: str):
        """Save LUTs to disk to avoid recomputation."""
        luts = self.build_uv_luts()
        torch.save({
            'uv_xyz_lut':    luts[0],
            'uv_normal_lut': luts[1],
            'uv_valid_mask': luts[2],
        }, cache_path)
        print(f"[INFO] UV LUT saved to {cache_path}")

    def load_lut_cache(self, cache_path: str) -> bool:
        """Load pre-computed LUTs from disk."""
        if not os.path.exists(cache_path):
            return False
        data = torch.load(cache_path, map_location='cpu', weights_only=True)
        self._lut_cache['uv_xyz_lut']    = data['uv_xyz_lut']
        self._lut_cache['uv_normal_lut'] = data['uv_normal_lut']
        self._lut_cache['uv_valid_mask'] = data['uv_valid_mask']
        print(f"[INFO] UV LUT loaded from {cache_path}")
        return True

    # ------------------------------------------------------------------
    # Body anchors for encoder
    # ------------------------------------------------------------------

    def get_body_anchors(
        self,
        smplx_params: Dict[str, torch.Tensor],
        device: torch.device,
        n_anchors: int = 2048,
    ) -> torch.Tensor:
        """
        Sample body anchor points from SMPL-X T-pose mesh surface.

        Returns:
            (B, n_anchors, 3)
        """
        if self._model is None or self._v_template is None:
            B = smplx_params.get('betas', torch.zeros(1, 10)).shape[0]
            return torch.randn(B, n_anchors, 3, device=device) * 0.3

        B = smplx_params['betas'].shape[0]
        betas = smplx_params['betas'][:, :10].to(device)

        # Use T-pose vertices with shape blendshapes
        v_shaped = self._get_shaped_verts(betas)          # (B, V, 3)

        # Random surface sampling (uniform over vertices for simplicity)
        idx = torch.randperm(v_shaped.shape[1], device=device)[:n_anchors]
        return v_shaped[:, idx, :].to(device)

    def _get_shaped_verts(self, betas: torch.Tensor) -> torch.Tensor:
        """Compute T-pose vertices with shape blendshapes."""
        if self._model is not None:
            B = betas.shape[0]
            with torch.no_grad():
                out = self._model.to(betas.device)(
                    betas=betas[:, :10],
                    body_pose=torch.zeros(B, 63, device=betas.device),
                    global_orient=torch.zeros(B, 3, device=betas.device),
                    return_verts=True,
                )
            return out.vertices.detach()
        # Fallback: template vertices (no shape)
        B = betas.shape[0]
        v = torch.from_numpy(self._v_template).unsqueeze(0).expand(B, -1, -1)
        return v.to(betas.device)

    # ------------------------------------------------------------------
    # Skinning weights per UV texel
    # ------------------------------------------------------------------

    def get_uv_skinning_weights(
        self,
        uv_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Bilinearly interpolated skinning weights for each valid UV texel.

        Uses the template vertex skinning weights + barycentric interp over UV.
        Cached after first computation — skinning weights don't change per frame.

        Returns:
            (N_gs, J)  where N_gs = uv_valid_mask.sum()
        """
        if self._weights is None or self._vt is None:
            N_gs = int(uv_valid_mask.sum().item())
            J = 55
            w = torch.ones(N_gs, J) / J
            return w

        # Return cached weights if already built
        if 'skinning_weights' in self._lut_cache:
            return self._lut_cache['skinning_weights']

        H = W = self.uv_resolution
        _, uv_normal, uv_valid = self.build_uv_luts()

        # Build UV→vertex skinning weight map via same rasterization
        weights_map = self._build_weight_map(H, W)      # (H, W, J) on CPU
        weights_flat = weights_map.view(-1, 55)         # (H*W, J) on CPU
        mask_flat = uv_valid_mask.bool().cpu().flatten()  # (H*W,) on CPU
        result = weights_flat[mask_flat]                 # (N_gs, J) on CPU

        # Cache for subsequent calls (~900ms saving per call)
        self._lut_cache['skinning_weights'] = result
        return result

    def build_full_weight_map(self) -> torch.Tensor:
        """
        Build the FULL (H, W, J) skinning weight map (without masking).

        Returns:
            (H, W, J) float32 tensor of skinning weights for every UV texel.
            Cached after first call.
        """
        if 'full_weight_map' in self._lut_cache:
            return self._lut_cache['full_weight_map']

        H = W = self.uv_resolution
        weight_map = self._build_weight_map(H, W)  # (H, W, J) on CPU
        self._lut_cache['full_weight_map'] = weight_map
        return weight_map

    def _build_weight_map(self, H: int, W: int) -> torch.Tensor:
        """Build (H, W, J) skinning weight map via same bbox-based rasterization."""
        vt = self._vt; ft = self._ft; f = self._f
        W_v = self._weights          # (V3d, J)
        J = W_v.shape[1]

        uvf = vt[ft]
        A, B_pt, C_pt = uvf[:, 0], uvf[:, 1], uvf[:, 2]
        AB = B_pt - A; AC = C_pt - A
        denom = AB[:, 0]*AC[:, 1] - AB[:, 1]*AC[:, 0]
        valid_f = np.abs(denom) > 1e-10
        denom = np.where(valid_f, denom, 1.0)

        uu = (np.arange(W) + 0.5) / W
        vv = 1.0 - (np.arange(H) + 0.5) / H
        grid_u, grid_v = np.meshgrid(uu, vv)
        weight_map = np.zeros((H, W, J), dtype=np.float32)

        bbox_u_min = np.clip(np.floor(np.minimum(A[:,0], np.minimum(B_pt[:,0], C_pt[:,0]))*W).astype(int), 0, W)
        bbox_u_max = np.clip(np.ceil( np.maximum(A[:,0], np.maximum(B_pt[:,0], C_pt[:,0]))*W).astype(int), 0, W)
        bbox_r_min = np.clip(np.floor((1.0-np.maximum(A[:,1], np.maximum(B_pt[:,1], C_pt[:,1])))*H).astype(int), 0, H)
        bbox_r_max = np.clip(np.ceil( (1.0-np.minimum(A[:,1], np.minimum(B_pt[:,1], C_pt[:,1])))*H).astype(int), 0, H)

        for fi in range(ft.shape[0]):
            if not valid_f[fi]: continue
            r0, r1 = bbox_r_min[fi], bbox_r_max[fi]
            c0, c1 = bbox_u_min[fi], bbox_u_max[fi]
            if r0 >= r1 or c0 >= c1: continue
            pu = grid_u[r0:r1, c0:c1].reshape(-1)
            pv = grid_v[r0:r1, c0:c1].reshape(-1)
            AP = np.stack([pu, pv], -1) - A[fi]
            u  = (AP[:,0]*AC[fi,1] - AP[:,1]*AC[fi,0]) / denom[fi]
            v_b = (AB[fi,0]*AP[:,1] - AB[fi,1]*AP[:,0]) / denom[fi]
            w_b = 1.0 - u - v_b
            inside = (u >= 0) & (v_b >= 0) & (w_b >= 0)
            if not inside.any(): continue
            rows = np.arange(r0, r1); cols = np.arange(c0, c1)
            rr, cc = np.meshgrid(rows, cols, indexing='ij')
            rr_in = rr.reshape(-1)[inside]; cc_in = cc.reshape(-1)[inside]
            sk = w_b[inside,None]*W_v[f[fi,0]] + u[inside,None]*W_v[f[fi,1]] + v_b[inside,None]*W_v[f[fi,2]]
            weight_map[rr_in, cc_in] = sk
        return torch.from_numpy(weight_map)

    # ------------------------------------------------------------------
    # LBS wrapper
    # ------------------------------------------------------------------

    def compute_lbs(
        self,
        smplx_params: Dict[str, torch.Tensor],
        uv_valid_mask: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute per-Gaussian skinning weights and joint transforms.

        Returns:
            lbs_weights:      (B, N_gs, J)
            joint_transforms: (B, J, 4, 4)
        """
        from ..utils.lbs import compute_lbs_transforms
        lbs_w, joints_T = compute_lbs_transforms(
            smplx_params=smplx_params,
            smplx_model=self._model,
            uv_valid_mask=uv_valid_mask,
            uv_resolution=self.uv_resolution,
            device=device,
            smplx_utils=self,
        )
        return lbs_w.to(device), joints_T.to(device)
