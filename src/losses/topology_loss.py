"""
Topology loss: UV-space spatial smoothness (TagSplat-style).

Adjacent UV pixels → adjacent mesh texels → smooth Gaussian attributes.
Implemented as 2D image gradient (Sobel-like) on each attribute map.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.gaussian_decoder import GaussianParams


class TopologyLoss(nn.Module):
    """
    L_topology = mean over attribute maps of ||∂A/∂u||² + ||∂A/∂v||²

    Applied to: position offsets, scales, rotations, opacities, SH (DC term).
    Only valid UV pixels (uv_valid_mask) contribute.
    """

    def forward(
        self,
        canonical: GaussianParams,
        uv_valid_mask: torch.Tensor,
        uv_resolution: int,
    ) -> torch.Tensor:
        """
        Args:
            canonical:      canonical GaussianParams with (B, N_gs, ...) tensors
            uv_valid_mask:  (H_uv, W_uv) boolean
            uv_resolution:  H_uv = W_uv

        Returns:
            scalar topology loss
        """
        H = W = uv_resolution
        mask = uv_valid_mask.bool()
        N_gs = canonical.means.shape[1]
        B    = canonical.means.shape[0]

        # Reconstruct dense attribute maps from sparse (N_gs) tensors
        def to_map(attr: torch.Tensor, C: int) -> torch.Tensor:
            # attr: (B, N_gs, C) → (B, C, H, W) padded with 0 outside mask
            m = torch.zeros(B, C, H, W, device=attr.device, dtype=attr.dtype)
            flat_idx = torch.where(mask.flatten())[0]
            m_flat = m.view(B, C, -1)
            m_flat[:, :, flat_idx] = attr.permute(0, 2, 1)
            return m

        pos_map = to_map(canonical.means,     3)                        # positions
        scl_map = to_map(canonical.scales,    3)
        rot_map = to_map(canonical.rotations, 4)
        opc_map = to_map(canonical.opacities, 1)
        sh_dc   = to_map(canonical.sh_coeffs[:, :, 0, :], 3)           # DC SH term

        maps = [pos_map, scl_map, rot_map, opc_map, sh_dc]

        total = pos_map.new_zeros(1)
        for m in maps:
            total = total + _gradient_smoothness(m, mask)

        return total / len(maps)


def _gradient_smoothness(feat_map: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """
    Sum of squared spatial gradients within valid UV region.

    feat_map:   (B, C, H, W)
    valid_mask: (H, W) bool
    """
    dx = feat_map[:, :, :, 1:] - feat_map[:, :, :, :-1]   # (B, C, H, W-1)
    dy = feat_map[:, :, 1:, :] - feat_map[:, :, :-1, :]   # (B, C, H-1, W)

    mask_x = (valid_mask[:, 1:] & valid_mask[:, :-1]).unsqueeze(0).unsqueeze(0)
    mask_y = (valid_mask[1:, :] & valid_mask[:-1, :]).unsqueeze(0).unsqueeze(0)

    loss_x = (dx ** 2 * mask_x.float()).mean()
    loss_y = (dy ** 2 * mask_y.float()).mean()
    return loss_x + loss_y
