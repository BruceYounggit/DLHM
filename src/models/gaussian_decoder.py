"""
Module 3: MultiHeadUNet Gaussian decoder (GIGA-style + TagSplat topology).

Architecture:
  - Shared UNet encoder: processes F_uv_canonical (D x 512 x 512)
  - SMPL-X shape/motion code injected via cross-attention at bottleneck
  - Five decoder heads predict per-UV-texel Gaussian attributes:
      * position_offset_map: (3, H, W)  tanh × max_offset_cm
      * scale_map:           (3, H, W)  softplus
      * rotation_map:        (4, H, W)  quaternion, L2-normalized
      * opacity_map:         (1, H, W)  sigmoid
      * sh_map:              (48, H, W) SH coefficients (sh_degree=3 → 16 coeffs × 3)

  Valid UV mask applied to output to keep only body-surface texels.
  Canonical Gaussian positions = mesh_xyz[uv] + offset × mesh_normal[uv].
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.checkpoint import checkpoint as ckpt


@dataclass
class GaussianParams:
    """
    means:         (N_gs, 3)    world-space XYZ
    scales:        (N_gs, 3)    log-scale
    rotations:     (N_gs, 4)    unit quaternions
    opacities:     (N_gs, 1)    logit-opacities (sigmoid applied at render time)
    sh_coeffs:     (N_gs, K, 3) SH coefficients, K=(sh_degree+1)^2
    uv_positions:  (N_gs, 2)    corresponding UV coordinates (for loss/debug)
    """
    means: torch.Tensor
    scales: torch.Tensor
    rotations: torch.Tensor
    opacities: torch.Tensor
    sh_coeffs: torch.Tensor
    uv_positions: Optional[torch.Tensor] = None
    rigidity_score: Optional[torch.Tensor] = None  # (N_gs,) in [0,1], 0=flexible 1=rigid
    semantic_logits: Optional[torch.Tensor] = None  # (B, N_gs, 3) body/cloth/hair logits


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(),
        )

    def forward(self, x):
        dtype_in = x.dtype
        with torch.amp.autocast('cuda', enabled=False):
            out = self.net(x.float())
        if out.dtype != dtype_in:
            out = out.to(dtype_in)
        return out


class MultiHeadUNet(nn.Module):
    """
    UNet backbone with separate decoder heads for each Gaussian attribute.

    Args:
        cfg:           decoder sub-config (model.decoder section)
        in_channels:   input feature map channels (= feature_dim, 1024)
        base_channels: UNet base channels (default 64)
        sh_degree:     SH degree (default 3)
        max_offset_cm: position offset clamp in cm (default 2.0)
    """

    def __init__(
        self,
        cfg: DictConfig,
        in_channels: int = 1024,
        base_channels: int = 64,
        sh_degree: int = 3,
        max_offset_cm: float = 2.0,
    ):
        super().__init__()
        self.sh_degree = sh_degree
        self.max_offset_cm = max_offset_cm
        C = base_channels
        self.sh_coeffs_per_channel = (sh_degree + 1) ** 2   # 16 for sh_degree=3

        # NaN tracking (set in forward, checked by training script)
        self._nan_in_decoder = False
        self._nan_location = None

        # ---- input projection: feature_dim → base_channels ----
        self.input_proj = nn.Conv2d(in_channels, C * 8, kernel_size=1)

        # ---- UNet encoder path ----
        self.enc1 = DoubleConv(C * 8, C * 8)
        self.enc2 = DoubleConv(C * 8, C * 4)
        self.enc3 = DoubleConv(C * 4, C * 2)
        self.enc4 = DoubleConv(C * 2, C)

        self.pool = nn.MaxPool2d(2)

        # bottleneck
        self.bottleneck = DoubleConv(C, C)

        # shape/motion code injection at bottleneck via cross-attention
        self.smplx_code_dim = 256
        self.smplx_proj = nn.Linear(self.smplx_code_dim, C)
        self.bottleneck_attn = nn.MultiheadAttention(C, num_heads=4, batch_first=True)

        # ---- UNet decoder path ----
        self.up4 = nn.ConvTranspose2d(C, C, 2, stride=2)
        self.dec4 = DoubleConv(C * 2, C)
        self.up3 = nn.ConvTranspose2d(C, C * 2, 2, stride=2)
        self.dec3 = DoubleConv(C * 4, C * 2)
        self.up2 = nn.ConvTranspose2d(C * 2, C * 4, 2, stride=2)
        self.dec2 = DoubleConv(C * 8, C * 4)
        self.up1 = nn.ConvTranspose2d(C * 4, C * 8, 2, stride=2)
        self.dec1 = DoubleConv(C * 16, C * 8)

        # ---- Gaussian attribute heads ----
        feat_ch = C * 8
        self.head_offset   = nn.Conv2d(feat_ch, 3, 1)
        self.head_scale    = nn.Conv2d(feat_ch, 3, 1)
        self.head_rotation = nn.Conv2d(feat_ch, 4, 1)
        self.head_opacity  = nn.Conv2d(feat_ch, 1, 1)
        self.head_rigidity = nn.Conv2d(feat_ch, 1, 1)
        sh_out_ch = 3 * self.sh_coeffs_per_channel   # 48
        self.head_sh       = nn.Conv2d(feat_ch, sh_out_ch, 1)
        self.head_semantic = nn.Conv2d(feat_ch, 3, 1)  # body/cloth/hair logits

        # ---- FiLM conditioning blocks for identity-adaptive decoding ----
        # One FiLM block per decoder level (d4→d3→d2→d1), applied after
        # the decoder block at each spatial resolution.
        from .identity_adapter import FiLMBlock
        film_id_dim = 256  # identity embedding dimension
        self.film_d4 = FiLMBlock(C,         film_id_dim)    # after dec4:  C channels
        self.film_d3 = FiLMBlock(C * 2,     film_id_dim)    # after dec3:  C*2 channels
        self.film_d2 = FiLMBlock(C * 4,     film_id_dim)    # after dec2:  C*4 channels
        self.film_d1 = FiLMBlock(C * 8,     film_id_dim)    # after dec1:  C*8 channels

        # Zero-init all output head weights so initial output ≈ bias only.
        # Without this, random UNet features push head outputs far from bias,
        # causing many Gaussians to have sub-pixel scales (nearly invisible).
        for head in [self.head_offset, self.head_scale, self.head_rotation,
                     self.head_opacity, self.head_rigidity, self.head_sh,
                     self.head_semantic]:
            nn.init.zeros_(head.weight)

        # Initial opacity: sigmoid(0)=0.5 → semi-transparent; gives meaningful gradients
        # Initial scale: softplus(-4)≈0.018m ≈ 2px at depth 3m with fl≈330 → fills px properly
        # Initial rotation: identity quaternion (w=1, xyz=0) → rotation_head output ≈ (0,0,0,0)
        #   but after L2-norm it becomes (1,0,0,0) only if w-component is largest.
        #   Since all zeros → singular quat → normalize gives NaN. Fix: set rotation bias to (1,0,0,0).
        nn.init.constant_(self.head_opacity.bias,    0.0)   # sigmoid(0) = 0.5
        nn.init.constant_(self.head_rigidity.bias,   0.0)   # sigmoid(0) = 0.5 initial rigidity
        nn.init.constant_(self.head_scale.bias,     -4.0)   # softplus(-4) ≈ 0.018
        nn.init.constant_(self.head_rotation.bias[0], 1.0)  # w=1 → identity quat before norm
        nn.init.constant_(self.head_offset.bias,     0.0)   # zero offset → Gaussians stay on mesh surface
        nn.init.zeros_(self.head_sh.bias)                    # zero SH → dark Gaussians initially
        nn.init.zeros_(self.head_semantic.bias)              # uniform logits → balanced body/cloth/hair

    # ------------------------------------------------------------------

    def forward(
        self,
        F_uv: torch.Tensor,
        uv_xyz_lut: torch.Tensor,
        uv_normal_lut: torch.Tensor,
        uv_valid_mask: torch.Tensor,
        smplx_code: Optional[torch.Tensor] = None,
        identity_code: Optional[torch.Tensor] = None,
    ) -> GaussianParams:
        """
        Args:
            F_uv:           (B, D, H, W)  canonical UV feature map
            uv_xyz_lut:     (H, W, 3)     precomputed UV→3D mesh positions
            uv_normal_lut:  (H, W, 3)     precomputed UV→3D mesh normals
            uv_valid_mask:  (H, W)        boolean, True = valid body texel
            smplx_code:     (B, smplx_code_dim) optional shape/motion embedding
            identity_code:  (B, id_code_dim) optional identity conditioning for FiLM

        Returns:
            GaussianParams with tensors of shape (B*N_gs, ...)
        """
        B = F_uv.shape[0]

        # ---- UNet encoder path (checkpointed to save memory at high res) ----
        # input_proj in fp32: its bf16 backward produces NaN gradients for
        # specific identity/window combinations (e.g. seq=102729 at step ~293)
        with torch.amp.autocast('cuda', enabled=False):
            x = self.input_proj(F_uv.float())
        x = x.to(F_uv.dtype)              # (B, C*8, H, W)
        e1 = ckpt(self.enc1, x, use_reentrant=False)
        e2 = ckpt(self.enc2, self.pool(e1), use_reentrant=False)
        e3 = ckpt(self.enc3, self.pool(e2), use_reentrant=False)
        e4 = ckpt(self.enc4, self.pool(e3), use_reentrant=False)
        bot = self.bottleneck(self.pool(e4))

        # inject SMPL-X code at bottleneck
        if smplx_code is not None:
            bot = self._inject_smplx_code(bot, smplx_code)

        # ---- UNet decoder path (checkpointed, with skip connections) ----
        d4 = ckpt(self.dec4, torch.cat([self.up4(bot), e4], dim=1), use_reentrant=False)
        if identity_code is not None:
            d4 = self.film_d4(d4, identity_code)
        d3 = ckpt(self.dec3, torch.cat([self.up3(d4), e3], dim=1), use_reentrant=False)
        if identity_code is not None:
            d3 = self.film_d3(d3, identity_code)
        d2 = ckpt(self.dec2, torch.cat([self.up2(d3), e2], dim=1), use_reentrant=False)
        if identity_code is not None:
            d2 = self.film_d2(d2, identity_code)
        d1 = ckpt(self.dec1, torch.cat([self.up1(d2), e1], dim=1), use_reentrant=False)
        if identity_code is not None:
            d1 = self.film_d1(d1, identity_code)

        # ---- Numeric safety: sanitize NaN/Inf at every UNet stage ----
        # Replace NaN/Inf with 0 in-place so the forward pass can continue
        # without poisoning downstream stages.  The training script is still
        # notified (via _nan_in_decoder) so it can skip the optimizer step.
        def _check_and_sanitize(tensor, name):
            nan_mask = torch.isnan(tensor) | torch.isinf(tensor)
            if nan_mask.any():
                self._nan_location = name
                self._nan_in_decoder = True
                import sys
                print(f"[WARN] MultiHeadUNet: NaN/Inf in {name}! "
                      f"nan={(torch.isnan(tensor) & ~torch.isinf(tensor)).sum().item()} "
                      f"inf={torch.isinf(tensor).sum().item()} "
                      f"→ sanitizing",
                      file=sys.stderr, flush=True)
                # In-place sanitize so downstream stages don't see NaN
                tensor.data.masked_fill_(nan_mask, 0.0)
                # Fix zero-norm quaternion inputs to rotation head
                return True
            return False

        for t, lbl in [(F_uv, 'F_uv'), (e1, 'e1'), (e2, 'e2'), (e3, 'e3'), (e4, 'e4'),
                        (bot, 'bot'), (d4, 'd4'), (d3, 'd3'), (d2, 'd2'), (d1, 'd1')]:
            _check_and_sanitize(t, lbl)

        # ---- predict Gaussian attribute maps ----
        offset_map   = torch.tanh(self.head_offset(d1))           # (B, 3, H, W)
        offset_map   = offset_map * (self.max_offset_cm / 100.0)  # metres
        scale_map    = F.softplus(self.head_scale(d1)) + 1e-6     # (B, 3, H, W)
        rotation_map = self.head_rotation(d1)                     # (B, 4, H, W)
        # Stable normalization: F.normalize(v) = v/|v| → NaN grad when |v|→0.
        # Clamp the norm to prevent both forward NaN and backward Inf.
        rotation_norm = rotation_map.norm(dim=1, keepdim=True).clamp(min=1e-8)
        rotation_map = rotation_map / rotation_norm               # unit quaternion
        opacity_map  = torch.sigmoid(self.head_opacity(d1))       # (B, 1, H, W)
        rigidity_map = torch.sigmoid(self.head_rigidity(d1))     # (B, 1, H, W)
        sh_map       = self.head_sh(d1)                           # (B, 48, H, W)
        semantic_map = self.head_semantic(d1)                     # (B, 3, H, W)
        semantic_map = torch.clamp(semantic_map, min=-10.0, max=10.0)  # prevent extreme logits → NaN in entropy

        # ---- extract valid Gaussians via UV mask ----
        gaussians = self._extract_gaussians(
            offset_map, scale_map, rotation_map, opacity_map, rigidity_map, sh_map,
            semantic_map, uv_xyz_lut, uv_normal_lut, uv_valid_mask, B,
        )
        return gaussians

    def _inject_smplx_code(self, bot: torch.Tensor, smplx_code: torch.Tensor) -> torch.Tensor:
        """Cross-attend bottleneck features with SMPL-X shape/motion code."""
        B, C, H, W = bot.shape
        # Project SMPL-X code to bottleneck channel size
        kv = self.smplx_proj(smplx_code).unsqueeze(1)        # (B, 1, C)
        q = bot.flatten(2).permute(0, 2, 1)                  # (B, H*W, C)
        attn_out, _ = self.bottleneck_attn(q, kv, kv)
        return (q + attn_out).permute(0, 2, 1).view(B, C, H, W)

    def _extract_gaussians(
        self,
        offset_map, scale_map, rotation_map, opacity_map, rigidity_map, sh_map,
        semantic_map, uv_xyz_lut, uv_normal_lut, uv_valid_mask, B,
    ) -> GaussianParams:
        """
        Apply UV valid mask and compute world-space Gaussian means.

        canonical_mean = mesh_xyz + offset × mesh_normal
        """
        device = offset_map.device
        H, W = uv_valid_mask.shape
        mask = uv_valid_mask.bool()                            # (H, W)
        N_gs = mask.sum().item()

        # Extract valid pixels
        xyz_valid    = uv_xyz_lut[mask].to(device)            # (N_gs, 3)
        normal_valid = uv_normal_lut[mask].to(device)         # (N_gs, 3)

        # Flatten spatial dims and apply mask
        def extract(t):
            # t: (B, C, H, W) → (B, N_gs, C)
            t_flat = t.flatten(2).permute(0, 2, 1)            # (B, H*W, C)
            mask_flat = mask.flatten()                         # (H*W,)
            return t_flat[:, mask_flat, :]

        offsets   = extract(offset_map)                       # (B, N_gs, 3)
        scales    = extract(scale_map)                        # (B, N_gs, 3)
        rotations = extract(rotation_map)                     # (B, N_gs, 4)
        opacities = extract(opacity_map)                      # (B, N_gs, 1)
        rigidity  = extract(rigidity_map)                     # (B, N_gs, 1)
        sh_flat   = extract(sh_map)                           # (B, N_gs, 48)
        semantic  = extract(semantic_map)                     # (B, N_gs, 3)

        # Canonical means: mesh + offset along normal
        means = xyz_valid.unsqueeze(0) + offsets * normal_valid.unsqueeze(0)
        # means: (B, N_gs, 3)

        # Reshape SH to (B, N_gs, K, 3)
        K = self.sh_coeffs_per_channel
        sh_coeffs = sh_flat.view(B, N_gs, K, 3)

        # UV positions for debugging/loss
        ys, xs = torch.where(mask)
        uv_pos = torch.stack([xs.float() / W, ys.float() / H], dim=-1)
        uv_pos = uv_pos.unsqueeze(0).expand(B, -1, -1).to(device)

        return GaussianParams(
            means=means,
            scales=scales,
            rotations=rotations,
            opacities=opacities,
            sh_coeffs=sh_coeffs,
            uv_positions=uv_pos,
            rigidity_score=rigidity,
            semantic_logits=semantic,
        )
