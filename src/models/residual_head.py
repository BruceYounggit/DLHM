"""
Residual Gaussian Refinement Head (Stage 3 v7).

Learned-query cross-attention module that predicts additional "residual"
Gaussians on top of the persistent UV-topology representation. Residual
Gaussians are NOT bound to the fixed UV grid — each query learns to place
itself adaptively via predicted UV coordinates, bilinearly sampled from
the UV LUTs for canonical position and LBS weights.

Design principle (from direction.md):
  "Add local adaptive refinement on top of persistent UV Gaussians.
   Do NOT destroy UV correspondence, canonical persistence, semantic
   consistency, or temporal identity."
"""

from __future__ import annotations
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gaussian_decoder import GaussianParams


class ResidualDecoderLayer(nn.Module):
    """One transformer decoder layer: cross-attn → self-attn → FFN."""

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, queries: torch.Tensor, uv_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            queries: (B, N_res, D) learnable residual queries
            uv_seq:  (B, H*W, D) flattened UV feature map
        Returns:
            queries: (B, N_res, D) refined queries
        """
        q = queries + self.cross_attn(self.norm1(queries), uv_seq, uv_seq)[0]
        q = q + self.self_attn(self.norm2(q), q, q)[0]
        q = q + self.ffn(self.norm3(q))
        return q


class ResidualGaussianHead(nn.Module):
    """
    Predicts residual Gaussians via learned queries × UV feature cross-attention.

    Each of the ``num_residual`` learned queries cross-attends to the UV feature
    map to discover under-represented regions, then decodes into a full Gaussian
    parameter set.  UV coordinates are predicted as **offsets** from fixed anchor
    positions (anchors are sampled from the valid UV region at init time), so
    residuals always start attached to the body surface.

    Args:
        feature_dim:   UV feature channel count (matches model.feature_dim).
        num_residual:  Number of residual Gaussian queries (default 2048).
        sh_degree:     Spherical harmonics degree (0-4).
        num_layers:    Transformer decoder layer count.
        num_heads:     Multi-head attention head count.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        num_residual: int = 2048,
        sh_degree: int = 3,
        num_layers: int = 4,
        num_heads: int = 4,
        spatial_downsample: int = 4,
        uv_offset_range: float = 0.05,
    ):
        super().__init__()
        self.num_residual = num_residual
        self.spatial_downsample = spatial_downsample
        self.uv_offset_range = uv_offset_range
        K = (sh_degree + 1) ** 2
        self.sh_dim = K * 3  # 48 for sh_degree=3

        # ---- Anchor UV positions (set via init_anchors_from_mask) ----
        # (1, num_residual, 2) — fixed buffer, NOT learned
        self.register_buffer(
            'anchor_uv',
            torch.full((1, num_residual, 2), 0.5),  # fallback: centre of UV atlas
        )

        # ---- Learnable queries ----
        self.queries = nn.Parameter(
            torch.randn(1, num_residual, feature_dim) * 0.02
        )

        # ---- Spatial downsampler ----
        if spatial_downsample > 1:
            self.downsampler = nn.Conv2d(
                feature_dim, feature_dim,
                kernel_size=spatial_downsample,
                stride=spatial_downsample,
                bias=False,
            )
            nn.init.kaiming_normal_(self.downsampler.weight, mode='fan_out')
        else:
            self.downsampler = None

        # ---- Transformer decoder layers ----
        self.layers = nn.ModuleList([
            ResidualDecoderLayer(feature_dim, num_heads)
            for _ in range(num_layers)
        ])

        # ---- Output heads (small MLPs for expressivity) ----
        # head_uv: tanh → offset in [-uv_offset_range, +uv_offset_range]
        self.head_uv = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, 2),
        )
        self.head_offset = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GELU(),
            nn.Linear(feature_dim // 2, 1),
        )
        self.head_scale = nn.Linear(feature_dim, 3)
        self.head_rotation = nn.Linear(feature_dim, 4)
        self.head_opacity = nn.Linear(feature_dim, 1)
        self.head_sh = nn.Linear(feature_dim, self.sh_dim)
        self.head_semantic = nn.Linear(feature_dim, 3)
        self.head_confidence = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 4),
            nn.GELU(),
            nn.Linear(feature_dim // 4, 1),
        )

        self._init_weights()

    def init_anchors_from_mask(self, uv_valid_mask: torch.Tensor):
        """
        Sample anchor UV positions from the valid UV region.

        Call this once after construction with the same uv_valid_mask used
        by the persistent Gaussians.  Anchors are registered as a fixed buffer
        so residuals start attached to the body surface.

        Args:
            uv_valid_mask: (H, W) bool tensor, True = valid UV texel.
        """
        H, W = uv_valid_mask.shape
        valid_ys, valid_xs = torch.where(uv_valid_mask)
        n_valid = len(valid_ys)

        if n_valid < self.num_residual:
            # Allow replacement (unlikely — UV atlas typically has >> 2048 valid texels)
            indices = torch.randint(0, n_valid, (self.num_residual,),
                                    device=uv_valid_mask.device)
        else:
            indices = torch.randperm(n_valid, device=uv_valid_mask.device)[:self.num_residual]

        u = valid_xs[indices].float() / (W - 1)
        v = valid_ys[indices].float() / (H - 1)
        self.anchor_uv = torch.stack([u, v], dim=-1).unsqueeze(0)  # (1, N_res, 2)

    def _init_weights(self):
        """Zero-init output heads so residuals start neutral (no contribution).

        head_uv is NOT zero-initialised: its last-layer weights get small
        random values so different queries scatter around their anchors
        (bias=0 → tanh(0)=0 → zero offset at init).
        """
        head_modules = [
            self.head_offset, self.head_scale,
            self.head_rotation, self.head_opacity, self.head_sh,
            self.head_semantic, self.head_confidence,
        ]
        for module in head_modules:
            last_linear = None
            if isinstance(module, nn.Sequential):
                for m in reversed(module):
                    if isinstance(m, nn.Linear):
                        last_linear = m
                        break
            else:
                last_linear = module

            if last_linear is not None:
                nn.init.zeros_(last_linear.weight)
                if last_linear.bias is not None:
                    nn.init.zeros_(last_linear.bias)

        # head_uv: small random weights (for diverse initial offsets), zero bias
        head_uv_last = self.head_uv[-1]  # nn.Linear(feature_dim, 2)
        nn.init.normal_(head_uv_last.weight, std=0.001)
        nn.init.zeros_(head_uv_last.bias)

        # Override specific biases for stable initial behaviour
        # rotation: identity quaternion (w=1, xyz=0)
        nn.init.constant_(self.head_rotation.bias[0], 1.0)
        # scale: softplus(-4) ≈ 0.018 m ≈ 1.5 px radius → subtle, model grows them
        nn.init.constant_(self.head_scale.bias, -4.0)
        # opacity: sigmoid(-1) ≈ 0.27 → visible but not dominant initially
        nn.init.constant_(self.head_opacity.bias, -1.0)

    def forward(
        self,
        uv_features: torch.Tensor,
        uv_xyz_lut: torch.Tensor,
        uv_normal_lut: torch.Tensor,
        weight_map: Optional[torch.Tensor] = None,
    ) -> Tuple[GaussianParams, torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            uv_features:    (B, D, H, W) UV feature map (after temporal fusion).
            uv_xyz_lut:     (H, W, 3) canonical mesh positions per UV texel.
            uv_normal_lut:  (H, W, 3) canonical mesh normals per UV texel.
            weight_map:     (H, W, J) full skinning weight map, or None.

        Returns:
            residual_gaussians:  GaussianParams with (B, N_res, *) tensors.
            confidences:         (B, N_res, 1) in [0,1].
            lbs_weights:         (B, N_res, J) or None.
        """
        B, D, H, W = uv_features.shape
        device = uv_features.device

        # ---- Spatial downsampling for efficient cross-attention ----
        if self.downsampler is not None:
            uv_ds = self.downsampler(uv_features)  # (B, D, H//k, W//k)
            H_ds, W_ds = uv_ds.shape[2], uv_ds.shape[3]
        else:
            uv_ds = uv_features
            H_ds, W_ds = H, W

        # ---- Flatten UV features to sequence ----
        uv_seq = uv_ds.flatten(2).permute(0, 2, 1)  # (B, H_ds*W_ds, D)

        # ---- Refine queries through decoder layers ----
        queries = self.queries.expand(B, -1, -1)
        for layer in self.layers:
            queries = layer(queries, uv_seq)

        # ---- Decode Gaussian attributes ----
        # UV: tanh → offset ∈ [-uv_offset_range, +uv_offset_range]
        uv_offset = torch.tanh(self.head_uv(queries)) * self.uv_offset_range  # (B, N_res, 2)
        uv_coords = (self.anchor_uv.to(device) + uv_offset).clamp(0.0, 1.0)   # (B, N_res, 2)

        # Offset along normal: tanh × 2 cm max (small, residual-style)
        offset = torch.tanh(self.head_offset(queries)) * 0.02  # (B, N_res, 1)

        scales = F.softplus(self.head_scale(queries)) + 1e-6  # (B, N_res, 3)
        rotations = F.normalize(self.head_rotation(queries), dim=-1)  # (B, N_res, 4)
        opacities = torch.sigmoid(self.head_opacity(queries))  # (B, N_res, 1)
        sh_coeffs = self.head_sh(queries).view(B, -1, self.sh_dim // 3, 3)  # (B, N_res, K, 3)
        semantic = torch.clamp(self.head_semantic(queries), min=-10.0, max=10.0)  # (B, N_res, 3)
        confidence = torch.sigmoid(self.head_confidence(queries))  # (B, N_res, 1)

        # ---- Bilinear-sample UV LUTs at predicted UV coordinates ----
        # Grid coords for F.grid_sample: (x,y) in [-1, 1] with x=U, y=V
        grid = uv_coords * 2.0 - 1.0  # [0,1] → [-1,1]
        grid = grid.view(B, self.num_residual, 1, 2)  # (B, N_res, 1, 2)

        # Sample canonical XYZ
        xyz_lut_4d = uv_xyz_lut.permute(2, 0, 1).unsqueeze(0).float()  # (1, 3, H, W)
        sampled_xyz = F.grid_sample(xyz_lut_4d, grid, mode='bilinear',
                                    padding_mode='border', align_corners=True)
        sampled_xyz = sampled_xyz.squeeze(-1).permute(0, 2, 1)  # (B, N_res, 3)

        # Sample canonical normal
        n_lut_4d = uv_normal_lut.permute(2, 0, 1).unsqueeze(0).float()  # (1, 3, H, W)
        sampled_normal = F.grid_sample(n_lut_4d, grid, mode='bilinear',
                                       padding_mode='border', align_corners=True)
        sampled_normal = sampled_normal.squeeze(-1).permute(0, 2, 1)  # (B, N_res, 3)
        sampled_normal = F.normalize(sampled_normal, dim=-1)

        # Canonical mean = mesh position + offset along normal
        means = sampled_xyz + offset * sampled_normal  # (B, N_res, 3)

        # ---- Sample LBS skinning weights ----
        sampled_weights = None
        if weight_map is not None:
            wm = weight_map.permute(2, 0, 1).unsqueeze(0).float().to(device)  # (1, J, H, W)
            sampled_weights = F.grid_sample(wm, grid, mode='bilinear',
                                            padding_mode='border', align_corners=True)
            sampled_weights = sampled_weights.squeeze(-1).permute(0, 2, 1)  # (B, N_res, J)
            # Renormalize in case of interpolation artefacts
            sampled_weights = sampled_weights / (sampled_weights.sum(dim=-1, keepdim=True) + 1e-8)

        residual = GaussianParams(
            means=means,
            scales=scales,
            rotations=rotations,
            opacities=opacities,
            sh_coeffs=sh_coeffs,
            uv_positions=uv_coords,
            rigidity_score=None,  # residual Gaussians are flexible by default
            semantic_logits=semantic,
        )

        return residual, confidence, sampled_weights
