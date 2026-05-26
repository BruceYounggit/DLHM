"""
Module 2: UV-space temporal aggregation (GIGA-style + temporal extension).

Pipeline per frame t:
  1. Project each view's image onto SMPL-X UV texture via rasterization.
  2. Splat encoder image tokens into UV feature space via camera projection + UV lookup.
  3. Accumulate across views (visibility-weighted average).
  4. (Optional) UV-space temporal module: spatiotemporal attention over T frames.
  5. Output: F_uv_canonical (D x H_uv x W_uv) + dynamic latents ζ_t (d,) per frame.

Stage 0 (temporal.enabled=False): no temporal aggregation; each frame processed
independently and F_uv_canonical = single-frame UV feature.
"""

from __future__ import annotations
from typing import Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.checkpoint import checkpoint as ckpt


class UVAggregation(nn.Module):
    """
    UV-space multi-view aggregation and optional temporal fusion.

    Args:
        cfg:         temporal sub-config (model.temporal section)
        feature_dim: token feature dimension D (default 1024)
        uv_resolution: UV texture resolution (H_uv = W_uv, default 512)
        dynamic_latent_dim: dimension of per-frame dynamic latent ζ_t
    """

    def __init__(
        self,
        cfg: DictConfig,
        feature_dim: int = 1024,
        uv_resolution: int = 512,
        dynamic_latent_dim: int = 256,
    ):
        super().__init__()
        self.cfg = cfg
        self.feature_dim = feature_dim
        self.uv_resolution = uv_resolution
        self.dynamic_latent_dim = dynamic_latent_dim
        self.temporal_enabled = getattr(cfg, 'enabled', False)

        # Project image tokens (D) to UV feature space channels
        self.token_to_uv = nn.Conv2d(feature_dim, feature_dim, kernel_size=1)

        if self.temporal_enabled:
            self._build_temporal_module(cfg)
            # Dynamic latent head: pool UV features → per-frame latent
            self.dynamic_latent_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(8),
                nn.Flatten(),
                nn.Linear(feature_dim * 64, dynamic_latent_dim),
            )

    def _build_temporal_module(self, cfg: DictConfig):
        num_layers = getattr(cfg, 'num_layers', 4)
        module_type = getattr(cfg, 'type', 'spatiotemporal_attention')
        if module_type == 'spatiotemporal_attention':
            self.temporal_module = SpatioTemporalAttention(
                feature_dim=self.feature_dim,
                num_layers=num_layers,
                uv_resolution=self.uv_resolution,
            )
        else:
            self.temporal_module = TemporalConv3D(
                feature_dim=self.feature_dim,
                num_layers=num_layers,
            )

    # ------------------------------------------------------------------

    def splat_tokens_to_uv(
        self,
        image_tokens: torch.Tensor,
        uv_coords: torch.Tensor,
        visibility_mask: torch.Tensor,
        uv_resolution: int,
    ) -> torch.Tensor:
        """
        Scatter image tokens into UV space via bilinear splatting.

        Args:
            image_tokens:    (B, N_view, L, D)
            uv_coords:       (B, N_view, L, 2)  UV coords ∈ [0,1] for each token
            visibility_mask: (B, N_view, L)     boolean, True = visible
            uv_resolution:   target UV grid size

        Returns:
            uv_feature: (B, D, H_uv, W_uv)
        """
        B, N_view, L, D = image_tokens.shape
        H = W = uv_resolution
        uv_feat = torch.zeros(B, D, H, W, device=image_tokens.device)
        weight_sum = torch.zeros(B, 1, H, W, device=image_tokens.device)

        for v in range(N_view):
            tokens = image_tokens[:, v]      # (B, L, D)
            coords = uv_coords[:, v]         # (B, L, 2)  ∈ [0,1]
            vis = visibility_mask[:, v]      # (B, L)

            # Convert to pixel indices
            px = (coords[..., 0] * (W - 1)).long().clamp(0, W - 1)
            py = (coords[..., 1] * (H - 1)).long().clamp(0, H - 1)

            for b in range(B):
                valid = vis[b]               # (L,)
                vx = px[b][valid]
                vy = py[b][valid]
                vt = tokens[b][valid]        # (K, D)
                # Accumulate (simple scatter_add)
                idx = vy * W + vx            # (K,)
                uv_flat = uv_feat[b].view(D, -1)  # (D, H*W)
                uv_flat.scatter_add_(1, idx.unsqueeze(0).expand(D, -1), vt.T)
                w_flat = weight_sum[b].view(1, -1)
                w_flat.scatter_add_(1, idx.unsqueeze(0), torch.ones(1, len(idx), device=idx.device))

        denom = weight_sum.clamp(min=1.0)
        uv_feat = uv_feat / denom
        return uv_feat

    def forward(
        self,
        image_tokens: torch.Tensor,
        uv_coords: torch.Tensor,
        visibility_masks: torch.Tensor,
        rgb_textures: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            image_tokens:    (B, T, N_view, L, D)  per-frame encoder features
            uv_coords:       (B, T, N_view, L, 2)  UV coords per token
            visibility_masks:(B, T, N_view, L)     visibility flags
            rgb_textures:    (B, T, 3, H_uv, W_uv) optional partial RGB textures

        Returns:
            F_uv_canonical: (B, D, H_uv, W_uv)
            dynamic_latents: (B, T, dynamic_latent_dim) or None
        """
        B, T, N_view, L, D = image_tokens.shape

        # --- per-frame UV feature splatting ---
        uv_per_frame = []
        for t in range(T):
            uv_feat_t = self.splat_tokens_to_uv(
                image_tokens[:, t],
                uv_coords[:, t],
                visibility_masks[:, t],
                self.uv_resolution,
            )
            uv_per_frame.append(uv_feat_t)

        if not self.temporal_enabled:
            # Stage 0: just use the first frame's UV feature
            F_uv_canonical = uv_per_frame[0]
            return F_uv_canonical, None

        # --- temporal aggregation ---
        uv_stack = torch.stack(uv_per_frame, dim=1)           # (B, T, D, H, W)
        F_uv_canonical = self.temporal_module(uv_stack)        # (B, D, H, W)

        # --- dynamic latents ---
        dynamic_latents = []
        for t in range(T):
            zeta_t = self.dynamic_latent_head(uv_per_frame[t])
            dynamic_latents.append(zeta_t)
        dynamic_latents = torch.stack(dynamic_latents, dim=1)  # (B, T, d)

        return F_uv_canonical, dynamic_latents


class SpatioTemporalAttention(nn.Module):
    """4-layer spatiotemporal attention for UV-space temporal aggregation."""

    def __init__(self, feature_dim: int, num_layers: int, uv_resolution: int):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=feature_dim,
                nhead=8,
                dim_feedforward=feature_dim * 2,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        ])
        self.out_proj = nn.Conv2d(feature_dim, feature_dim, 1)

    def forward(self, uv_stack: torch.Tensor) -> torch.Tensor:
        """
        Args:
            uv_stack: (B, T, D, H, W)
        Returns:
            (B, D, H, W)
        """
        B, T, D, H, W = uv_stack.shape
        # Flatten spatial + temporal for attention
        x = uv_stack.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, D)
        for layer in self.layers:
            x = layer(x)
        # Mean pool over time
        x = x.mean(dim=1)                                      # (B*H*W, D)
        x = x.view(B, H, W, D).permute(0, 3, 1, 2)            # (B, D, H, W)
        return self.out_proj(x)


class AvgPoolTemporal(nn.Module):
    """Simple temporal average pooling (Strategy A baseline)."""

    def forward(self, uv_stack: torch.Tensor) -> torch.Tensor:
        """
        Args:
            uv_stack: (B, T, D, H, W)
        Returns:
            (B, D, H, W) — mean over T dimension
        """
        return uv_stack.mean(dim=1)


class TemporalConv3D(nn.Module):
    """3D conv temporal module as alternative to attention."""

    def __init__(self, feature_dim: int, num_layers: int):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv3d(feature_dim, feature_dim, kernel_size=(3, 1, 1), padding=(1, 0, 0))
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.GroupNorm(8, feature_dim) for _ in range(num_layers)
        ])
        # NaN tracking (set in forward, checked by training script)
        self._nan_in_temporal = False
        self._nan_location = None

    def _layer(self, x: torch.Tensor, conv: nn.Module, norm: nn.Module,
                dtype_in: torch.dtype) -> torch.Tensor:
        h = conv(x) + x
        h = norm(h)
        if h.dtype != dtype_in:
            h = h.to(dtype_in)
        return F.silu(h)

    def forward(self, uv_stack: torch.Tensor) -> torch.Tensor:
        """
        Args:
            uv_stack: (B, T, D, H, W)
        Returns:
            (B, D, H, W)
        """
        dtype_in = uv_stack.dtype
        # NaN check on input
        if torch.isnan(uv_stack).any() or torch.isinf(uv_stack).any():
            self._nan_in_temporal = True
            self._nan_location = 'temporal_input'
        x = uv_stack.permute(0, 2, 1, 3, 4)                   # (B, D, T, H, W)
        # Force fp32 for temporal conv to avoid bf16 numerical issues
        with torch.amp.autocast('cuda', enabled=False):
            x_fp32 = x.float()
            for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
                x_fp32 = ckpt(self._layer, x_fp32, conv, norm, x_fp32.dtype,
                              use_reentrant=False)
                if torch.isnan(x_fp32).any() or torch.isinf(x_fp32).any():
                    if not self._nan_in_temporal:
                        self._nan_in_temporal = True
                        self._nan_location = f'temporal_layer{i}'
            x = x_fp32.to(dtype_in)
        out = x.mean(dim=2)                                   # (B, D, H, W)
        if torch.isnan(out).any() or torch.isinf(out).any():
            if not self._nan_in_temporal:
                self._nan_in_temporal = True
                self._nan_location = 'temporal_output'
        return out
