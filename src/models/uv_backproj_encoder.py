"""
Module 1 (Stage 1): UV back-projection encoder.

Projects LBS-posed SMPL-X body surface points into multi-view DINOv2 feature
maps, bilinear-samples image features at projected 2D coordinates, and assembles
a UV feature map F_uv (B, D, H_uv, W_uv) for the Gaussian decoder.

Pipeline:
  1. DINOv2 ViT-B/14  →  spatial patch features per view (B*V, D, h, w)
  2. Project LBS-posed UV positions to each view's image plane
  3. Bilinear-sample features at projected 2D coordinates  →  (B, V, N_gs, D)
  4. Visibility-weighted average over views  →  (B, N_gs, D)
  5. Scatter to UV texel map  →  (B, D, H_uv, W_uv)
  6. Lightweight CNN refines the map (fills occluded/boundary texels)
"""

from __future__ import annotations
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class UVBackProjEncoder(nn.Module):
    """
    Args:
        feature_dim:      output UV feature dimension D (default 1024)
        pretrained_path:  path to LHM pretrained weights root (optional)
        freeze_backbone:  freeze DINOv2 weights (recommended for Stage 1)
    """

    BACKBONE_DIM = 768   # DINOv2-B hidden dim
    PATCH_SIZE   = 14    # DINOv2-B/14

    def __init__(
        self,
        feature_dim: int = 1024,
        pretrained_path: Optional[str] = None,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.feature_dim    = feature_dim
        self.freeze_backbone = freeze_backbone

        # NaN tracking (set in forward, checked by training script)
        self._nan_in_encoder = False
        self._nan_location = None

        # ---- image backbone ----
        self.backbone = self._build_dinov2(freeze_backbone)

        # ---- linear projection: backbone_dim → feature_dim ----
        self.feat_proj = nn.Sequential(
            nn.Linear(self.BACKBONE_DIM, feature_dim),
            nn.LayerNorm(feature_dim),
        )

        # ---- UV map refinement CNN ----
        # Fills occluded texels and smooths feature discontinuities.
        C = feature_dim
        self.uv_refine = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1, groups=min(32, C)),  # depthwise
            nn.Conv2d(C, C, 1),
            nn.GroupNorm(min(32, C), C),
            nn.SiLU(),
            nn.Conv2d(C, C, 3, padding=1, groups=min(32, C)),
            nn.Conv2d(C, C, 1),
            nn.GroupNorm(min(32, C), C),
            nn.SiLU(),
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        images: torch.Tensor,
        posed_uvxyz: torch.Tensor,
        K: torch.Tensor,
        w2c: torch.Tensor,
        uv_valid_mask: torch.Tensor,
        uv_resolution: int,
    ) -> torch.Tensor:
        """
        Args:
            images:        (B, V, 3, H, W)  normalized to [0,1]
            posed_uvxyz:   (B, N_gs, 3)     world-space UV surface positions after LBS
            K:             (B, V, 3, 3)     camera intrinsics
            w2c:           (B, V, 4, 4)     world-to-camera matrices (OpenCV)
            uv_valid_mask: (H_uv, W_uv) bool  valid UV texels
            uv_resolution: int               H_uv = W_uv = uv_resolution

        Returns:
            F_uv: (B, D, H_uv, W_uv)  UV feature map
        """
        B, V, C, H, W = images.shape
        N_gs  = posed_uvxyz.shape[1]
        D     = self.feature_dim
        H_uv  = W_uv = uv_resolution
        device = images.device

        # ---- 1. Extract DINOv2 spatial feature maps ----
        feat_maps = self._extract_features(images, B, V, C, H, W)
        # feat_maps: (B, V, D, h_feat, w_feat)
        h_feat, w_feat = feat_maps.shape[-2:]

        # ---- 2 & 3. Project posed UV points → sample per-view features ----
        agg_feats = torch.zeros(B, N_gs, D, device=device, dtype=feat_maps.dtype)
        agg_count = torch.zeros(B, N_gs, 1, device=device, dtype=torch.float)

        # Homogeneous posed points: (B, N_gs, 4)
        ones  = torch.ones(B, N_gs, 1, device=device)
        pts_h = torch.cat([posed_uvxyz, ones], dim=-1)

        for v in range(V):
            K_v   = K[:, v]    # (B, 3, 3)
            w2c_v = w2c[:, v]  # (B, 4, 4)

            # World → camera space: (B, N_gs, 4)
            # pts_cam[b,n] = w2c_v[b] @ pts_h[b,n]
            pts_cam = torch.bmm(pts_h, w2c_v.transpose(-1, -2))  # (B, N_gs, 4)
            x_c = pts_cam[..., 0]
            y_c = pts_cam[..., 1]
            z_c = pts_cam[..., 2]

            # Perspective project → pixel coords
            z_safe = z_c.clamp(min=1e-4)
            px = K_v[:, 0, 0:1] * (x_c / z_safe) + K_v[:, 0, 2:3]  # (B, N_gs)
            py = K_v[:, 1, 1:2] * (y_c / z_safe) + K_v[:, 1, 2:3]

            # Normalize to [-1, 1] for grid_sample
            px_n = (px / (W - 1)) * 2.0 - 1.0
            py_n = (py / (H - 1)) * 2.0 - 1.0

            # Visibility: in front of camera and within image bounds
            visible = (z_c > 0.01) & (px_n.abs() <= 1.0) & (py_n.abs() <= 1.0)  # (B, N_gs)

            # grid_sample grid: (B, 1, N_gs, 2)
            grid = torch.stack([px_n, py_n], dim=-1).unsqueeze(1)
            feat_v = feat_maps[:, v]  # (B, D, h_feat, w_feat)
            sampled = F.grid_sample(
                feat_v, grid,
                mode='bilinear', align_corners=True, padding_mode='border'
            )
            # sampled: (B, D, 1, N_gs) → (B, N_gs, D)
            sampled = sampled.squeeze(2).permute(0, 2, 1)

            vis = visible.float().unsqueeze(-1)   # (B, N_gs, 1)
            agg_feats += sampled * vis
            agg_count += vis

        # ---- 4. Average over visible views ----
        feat_per_gs = agg_feats / (agg_count + 1e-7)   # (B, N_gs, D)

        # ---- 5. Scatter to UV map ----
        F_uv = torch.zeros(B, D, H_uv, W_uv, device=device, dtype=feat_per_gs.dtype)
        ys, xs = torch.where(uv_valid_mask)            # each (N_gs,)
        # feat_per_gs.permute(0,2,1): (B, D, N_gs)
        F_uv[:, :, ys, xs] = feat_per_gs.permute(0, 2, 1)

        # ---- 6. Refine UV map (fp32 for numerical stability) ----
        with torch.amp.autocast('cuda', enabled=False):
            F_uv = self.uv_refine(F_uv.float())

        # NaN detection: track source for training script
        if torch.isnan(F_uv).any() or torch.isinf(F_uv).any():
            self._nan_in_encoder = True
            self._nan_location = 'uv_refine'

        # GroupNorm inside uv_refine may upcast to fp32 — force back
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
            if target_dtype and F_uv.dtype != target_dtype:
                F_uv = F_uv.to(target_dtype)

        return F_uv

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_features(self, images, B, V, C, H, W):
        """
        Run DINOv2 on all views, return spatial feature maps.

        Returns: (B, V, D, h_feat, w_feat)
        """
        ps = self.PATCH_SIZE
        # Resize to nearest multiple of patch_size
        h_p = max(ps, (H // ps) * ps)
        w_p = max(ps, (W // ps) * ps)
        h_feat = h_p // ps
        w_feat = w_p // ps

        imgs_flat = images.reshape(B * V, C, H, W)
        if h_p != H or w_p != W:
            imgs_flat = F.interpolate(imgs_flat, (h_p, w_p), mode='bilinear', align_corners=False)

        # DINOv2 forward: (B*V, L+1, backbone_dim)  [L = h_feat * w_feat]
        if self.freeze_backbone:
            with torch.no_grad():
                tokens = self.backbone(imgs_flat)
        else:
            tokens = self.backbone(imgs_flat)

        # Drop CLS token, reshape to spatial grid
        patch_tokens = tokens[:, 1:, :]                               # (B*V, L, 768)
        feat_spatial = (
            patch_tokens
            .view(B * V, h_feat, w_feat, self.BACKBONE_DIM)
            .permute(0, 3, 1, 2)                                      # (B*V, 768, h, w)
        )

        # Project backbone_dim → feature_dim
        feat_spatial = (
            self.feat_proj(feat_spatial.permute(0, 2, 3, 1))          # (B*V, h, w, D)
            .permute(0, 3, 1, 2)                                       # (B*V, D, h, w)
        )
        # LayerNorm inside feat_proj may upcast to fp32 — force back to autocast dtype
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
            if target_dtype and feat_spatial.dtype != target_dtype:
                feat_spatial = feat_spatial.to(target_dtype)
        return feat_spatial.view(B, V, self.feature_dim, h_feat, w_feat)

    def _build_dinov2(self, freeze: bool) -> nn.Module:
        """
        Build DINOv2 backbone via torch.hub (weights cached at first call).
        Falls back to _DINOv2Stub if unavailable.
        """
        try:
            import os
            hub_dir = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
            if os.path.isdir(hub_dir):
                model = torch.hub.load(hub_dir, 'dinov2_vitb14', source='local', pretrained=True)
            else:
                model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=True)
            if freeze:
                model.eval()
                for p in model.parameters():
                    p.requires_grad = False
            backbone = _DINOv2HubWrapper(model)
            print(f"[UVBackProjEncoder] DINOv2-B/14 loaded via torch.hub (frozen={freeze})")
            return backbone
        except Exception as e:
            print(f"[UVBackProjEncoder] DINOv2 unavailable ({e}), using stub backbone")
            return _DINOv2Stub()


class _DINOv2HubWrapper(nn.Module):
    """Wraps a raw DINOv2 model to match the (B, L+1, D) output contract."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, L+1, 768): CLS token prepended to patch tokens."""
        outs = self.model(x, is_training=True)
        return torch.cat([
            outs['x_norm_clstoken'].unsqueeze(1),
            outs['x_norm_patchtokens'],
        ], dim=1)


class _DINOv2Stub(nn.Module):
    """Minimal fallback when LHM DINOv2 wrapper cannot be imported."""

    BACKBONE_DIM = 768

    def __init__(self):
        super().__init__()
        # Small conv so the stub has some learned parameters
        self.proj = nn.Sequential(
            nn.Conv2d(3, self.BACKBONE_DIM, kernel_size=14, stride=14),
            nn.LayerNorm([self.BACKBONE_DIM, 1, 1]),  # placeholder — norm shape fixed at runtime
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, L+1, 768) mirroring Dinov2Wrapper output."""
        B, C, H, W = x.shape
        ps = 14
        h_p, w_p = (H // ps) * ps, (W // ps) * ps
        if h_p != H or w_p != W:
            x = F.interpolate(x, (h_p, w_p), mode='bilinear', align_corners=False)
        # Patchify via unfold
        patches = x.unfold(2, ps, ps).unfold(3, ps, ps)   # (B, 3, h, w, 14, 14)
        bsz, ch, nh, nw, _, _ = patches.shape
        patches = patches.contiguous().view(bsz, ch, nh * nw, ps * ps).permute(0, 2, 1, 3)
        # (B, L, 3, 196) → flatten
        patch_flat = patches.reshape(bsz, nh * nw, ch * ps * ps)   # (B, L, 588)
        # Project to 768 with a simple linear (lazy — created on first call)
        if not hasattr(self, '_linear') or self._linear.in_features != patch_flat.shape[-1]:
            self._linear = nn.Linear(patch_flat.shape[-1], self.BACKBONE_DIM).to(x.device)
        tokens = self._linear(patch_flat)                            # (B, L, 768)
        # Prepend a zero CLS token to match Dinov2Wrapper's output format
        cls = torch.zeros(bsz, 1, self.BACKBONE_DIM, device=x.device, dtype=x.dtype)
        return torch.cat([cls, tokens], dim=1)                       # (B, L+1, 768)
