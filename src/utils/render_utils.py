"""
gsplat rendering wrapper.

gsplat.rasterization returns (render_colors, render_alphas, meta):
  render_colors: (C, H, W, 4) when render_mode='RGB+ED'  (RGB + depth)
  render_alphas: (C, H, W, 1)
"""

from __future__ import annotations
from typing import Tuple, Optional

import torch
import torch.nn.functional as F

from ..models.gaussian_decoder import GaussianParams


def render_gaussians(
    gaussians: GaussianParams,
    viewmat: torch.Tensor,
    K: torch.Tensor,
    height: int,
    width: int,
    sh_degree: int = 3,
    batch_idx: int = 0,
    near_plane: float = 0.01,
    far_plane: float = 100.0,
    background: Optional[torch.Tensor] = None,
    return_depth: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """
    Render a batch of Gaussians for a single camera using gsplat.

    bf16-safe: converts all inputs to float32 before rasterization.

    Args:
        gaussians:  GaussianParams with (B, N_gs, ...) tensors
        viewmat:    (B, 4, 4)  world-to-camera (w2c) transform
        K:          (B, 3, 3)  camera intrinsics
        height:     image height
        width:      image width
        sh_degree:  SH degree
        batch_idx:  batch element index
        near_plane, far_plane: clipping planes
        background: (3,) background color or None (black)

    Returns:
        rgb:   (3, H, W)  RGB in [0, 1]
        alpha: (1, H, W)  alpha in [0, 1]
        depth: (1, H, W)  Euclidean depth (expected depth)
    """
    try:
        from gsplat import rasterization
    except ImportError:
        return (
            torch.zeros(3, height, width, device=gaussians.means.device),
            torch.zeros(1, height, width, device=gaussians.means.device),
        )

    b = batch_idx
    device = gaussians.means.device

    # Convert to float32 (bf16-safe)
    means     = gaussians.means[b].float()           # (N_gs, 3)
    quats     = gaussians.rotations[b].float()        # (N_gs, 4)  [w,x,y,z]
    scales    = gaussians.scales[b].float()           # (N_gs, 3)
    opacities = gaussians.opacities[b, :, 0].float()  # (N_gs,)
    sh_coeffs = gaussians.sh_coeffs[b].float()       # (N_gs, K_sh, 3)

    vm = viewmat[b:b+1].float()    # (1, 4, 4)  w2c
    k  = K[b:b+1].float()          # (1, 3, 3)

    if background is None:
        background = torch.zeros(3, device=device)

    # gsplat expects quats as (N, 4) in [w, x, y, z] - our convention matches
    render_colors, render_alphas, _ = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=sh_coeffs,        # (N_gs, K_sh, 3)  SH coefficients
        viewmats=vm,
        Ks=k,
        width=width,
        height=height,
        sh_degree=sh_degree,
        render_mode='RGB+ED',
        near_plane=near_plane,
        far_plane=far_plane,
        packed=False,
        backgrounds=background.unsqueeze(0),  # (1, 3)
    )

    # render_colors: (1, H, W, 4)  → RGB=[..., :3], depth=[..., 3]
    # render_alphas: (1, H, W, 1)
    rgb   = render_colors[0, ..., :3].permute(2, 0, 1).clamp(0, 1)   # (3, H, W)
    alpha = render_alphas[0, ..., 0:1].permute(2, 0, 1).clamp(0, 1)  # (1, H, W)

    if return_depth:
        depth = render_colors[0, ..., 3:4].permute(2, 0, 1)          # (1, H, W)
        return rgb, alpha, depth
    return rgb, alpha


def render_gaussians_multi_view(
    gaussians: GaussianParams,
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    height: int,
    width: int,
    sh_degree: int = 3,
    near_plane: float = 0.01,
    far_plane: float = 100.0,
    background: Optional[torch.Tensor] = None,
    return_depth: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """
    Render Gaussians for C cameras at once (gsplat-native batching).

    bf16-safe: converts all inputs to float32 before rasterization.

    Args:
        gaussians: GaussianParams with (B, N_gs, ...) tensors
        viewmats:  (B, C, 4, 4) w2c transforms  OR  (C, 4, 4) when B=1
        Ks:        (B, C, 3, 3) intrinsics       OR  (C, 3, 3) when B=1
        height, width: image dimensions
        sh_degree: SH degree
        near_plane, far_plane: clipping
        background: (3,) or None (black)

    Returns:
        rgb:   (B, C, 3, H, W)  or  (C, 3, H, W) when B=1
        alpha: (B, C, 1, H, W)  or  (C, 1, H, W) when B=1
        depth: (B, C, 1, H, W)  or  (C, 1, H, W) when B=1
    """
    try:
        from gsplat import rasterization
    except ImportError:
        return (
            torch.zeros(3, height, width, device=gaussians.means.device),
            torch.zeros(1, height, width, device=gaussians.means.device),
        )

    # Normalize shapes: ensure (B, C, 4, 4) and (B, C, 3, 3)
    if viewmats.dim() == 3:
        viewmats = viewmats.unsqueeze(0)   # (1, C, 4, 4)
    if Ks.dim() == 3:
        Ks = Ks.unsqueeze(0)               # (1, C, 3, 3)

    B, C = viewmats.shape[0], viewmats.shape[1]
    N_gs = gaussians.means.shape[1]
    device = gaussians.means.device

    if background is None:
        background = torch.zeros(3, device=device)

    # Expand Gaussian params from (B, N_gs, ...) → (B, C, N_gs, ...)
    # Keep (B, C) as batch dims; gsplat natively handles multi-camera when
    # means batch dims match viewmats batch dims (both have (B, C) prefix).
    means     = gaussians.means.float().unsqueeze(1).expand(-1, C, -1, -1)       # (B, C, N_gs, 3)
    quats     = gaussians.rotations.float().unsqueeze(1).expand(-1, C, -1, -1)   # (B, C, N_gs, 4)
    scales    = gaussians.scales.float().unsqueeze(1).expand(-1, C, -1, -1)      # (B, C, N_gs, 3)
    opacities = gaussians.opacities[:, :, 0].float().unsqueeze(1).expand(-1, C, -1)  # (B, C, N_gs)
    sh_coeffs = gaussians.sh_coeffs.float().unsqueeze(1).expand(-1, C, -1, -1, -1)   # (B, C, N_gs, K, 3)

    # Merge B and C into batch dims: (B, C) → (B*C,) as first dimension(s)
    # gsplat needs batch dims matching between means and viewmats, plus an extra
    # C dimension for multi-camera (viewmats shape = batch_dims + (C, 4, 4)).
    # By setting C=1, each (B*C) batch item has exactly 1 camera.
    means     = means.flatten(0, 1)        # (B*C, N_gs, 3)
    quats     = quats.flatten(0, 1)        # (B*C, N_gs, 4)
    scales    = scales.flatten(0, 1)       # (B*C, N_gs, 3)
    opacities = opacities.flatten(0, 1)    # (B*C, N_gs)
    sh_coeffs = sh_coeffs.flatten(0, 1)    # (B*C, N_gs, K, 3)

    vm = viewmats.flatten(0, 1).unsqueeze(-3).float()  # (B*C, 1, 4, 4)
    k  = Ks.flatten(0, 1).unsqueeze(-3).float()        # (B*C, 1, 3, 3)

    bg = background.unsqueeze(0).unsqueeze(0).expand(B * C, 1, -1).float()  # (B*C, 1, 3)

    render_colors, render_alphas, _ = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=sh_coeffs,
        viewmats=vm,
        Ks=k,
        width=width,
        height=height,
        sh_degree=sh_degree,
        render_mode='RGB+ED',
        near_plane=near_plane,
        far_plane=far_plane,
        packed=False,
        backgrounds=bg,
    )

    # render_colors: (B*C, C_view=1, H, W, 4)
    # render_alphas: (B*C, C_view=1, H, W, 1)
    rgb   = render_colors[:, 0, :, :, :3].permute(0, 3, 1, 2).clamp(0, 1)  # (B*C, 3, H, W)
    alpha = render_alphas[:, 0, :, :, 0:1].permute(0, 3, 1, 2).clamp(0, 1)  # (B*C, 1, H, W)
    depth = render_colors[:, 0, :, :, 3:4].permute(0, 3, 1, 2)              # (B*C, 1, H, W)

    rgb   = rgb.reshape(B, C, 3, height, width)
    alpha = alpha.reshape(B, C, 1, height, width)

    if return_depth:
        depth = depth.reshape(B, C, 1, height, width)
        return (rgb.squeeze(0) if B == 1 else rgb,
                alpha.squeeze(0) if B == 1 else alpha,
                depth.squeeze(0) if B == 1 else depth)
    return (rgb.squeeze(0) if B == 1 else rgb,
            alpha.squeeze(0) if B == 1 else alpha)


def render_normal_map(
    gaussians: GaussianParams,
    viewmat: torch.Tensor,
    K: torch.Tensor,
    height: int,
    width: int,
    batch_idx: int = 0,
    near_plane: float = 0.01,
    far_plane: float = 100.0,
) -> torch.Tensor:
    """Render per-Gaussian normals (shortest-scale-axis direction) via gsplat.

    Uses sh_degree=None to pass normal vectors directly as colors, bypassing
    SH evaluation. The rendered output is an alpha-composited normal map.

    Args:
        gaussians: GaussianParams with (B, N_gs, ...) tensors
        viewmat:   (B, 4, 4) w2c
        K:         (B, 3, 3) intrinsics
        height, width: image dimensions

    Returns:
        normal_map: (3, H, W)  alpha-composited normals in [-1, 1]
    """
    try:
        from gsplat import rasterization
    except ImportError:
        return torch.zeros(3, height, width, device=gaussians.means.device)

    b = batch_idx
    device = gaussians.means.device

    means     = gaussians.means[b].float()
    quats     = gaussians.rotations[b].float()
    scales    = gaussians.scales[b].float()
    opacities = gaussians.opacities[b, :, 0].float()

    # Compute per-Gaussian normals: shortest scale axis direction
    normal_vecs = _gaussian_normals(quats, scales)  # (N_gs, 3) in [-1, 1]

    vm = viewmat[b:b+1].float()
    k  = K[b:b+1].float()

    render_colors, _, _ = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=normal_vecs,        # (N_gs, 3) — raw vectors, no SH
        viewmats=vm,
        Ks=k,
        width=width,
        height=height,
        sh_degree=None,             # bypass SH, use colors directly
        render_mode='RGB',
        near_plane=near_plane,
        far_plane=far_plane,
        packed=False,
    )

    # render_colors: (1, H, W, 3)  alpha-composited normal vectors
    normal_map = render_colors[0].permute(2, 0, 1)  # (3, H, W)
    return normal_map


def render_normal_map_multi_view(
    gaussians: GaussianParams,
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    height: int,
    width: int,
    near_plane: float = 0.01,
    far_plane: float = 100.0,
) -> torch.Tensor:
    """Render per-Gaussian normals for C cameras at once.

    Same batching pattern as render_gaussians_multi_view: passes normal vectors
    as colors with sh_degree=None, renders all C cameras in one gsplat call.

    Args:
        gaussians: GaussianParams with (B, N_gs, ...) tensors
        viewmats:  (B, C, 4, 4) w2c  OR  (C, 4, 4) when B=1
        Ks:        (B, C, 3, 3)       OR  (C, 3, 3) when B=1
        height, width: image dimensions

    Returns:
        normal_maps: (B, C, 3, H, W)  or  (C, 3, H, W) when B=1
    """
    try:
        from gsplat import rasterization
    except ImportError:
        return torch.zeros(3, height, width, device=gaussians.means.device)

    if viewmats.dim() == 3:
        viewmats = viewmats.unsqueeze(0)
    if Ks.dim() == 3:
        Ks = Ks.unsqueeze(0)

    B, C = viewmats.shape[0], viewmats.shape[1]
    N_gs = gaussians.means.shape[1]
    device = gaussians.means.device

    # Per-Gaussian normals
    quats_mv  = gaussians.rotations.float()
    scales_mv = gaussians.scales.float()
    normal_vecs = _gaussian_normals(
        quats_mv.reshape(-1, 4), scales_mv.reshape(-1, 3)
    ).reshape(B, N_gs, 3)  # (B, N_gs, 3)

    # Expand Gaussian params: (B, N_gs, ...) → (B, C, N_gs, ...)
    means     = gaussians.means.float().unsqueeze(1).expand(-1, C, -1, -1)
    quats     = quats_mv.unsqueeze(1).expand(-1, C, -1, -1)
    scales    = scales_mv.unsqueeze(1).expand(-1, C, -1, -1)
    opacities = gaussians.opacities[:, :, 0].float().unsqueeze(1).expand(-1, C, -1)
    normals   = normal_vecs.unsqueeze(1).expand(-1, C, -1, -1)  # (B, C, N_gs, 3)

    # Flatten (B, C) → (B*C,)
    means     = means.flatten(0, 1)
    quats     = quats.flatten(0, 1)
    scales    = scales.flatten(0, 1)
    opacities = opacities.flatten(0, 1)
    normals   = normals.flatten(0, 1)

    vm = viewmats.flatten(0, 1).unsqueeze(-3).float()  # (B*C, 1, 4, 4)
    k  = Ks.flatten(0, 1).unsqueeze(-3).float()        # (B*C, 1, 3, 3)

    render_colors, _, _ = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=normals,           # (B*C, N_gs, 3) — raw vectors, no SH
        viewmats=vm,
        Ks=k,
        width=width,
        height=height,
        sh_degree=None,            # bypass SH, use normals directly
        render_mode='RGB',
        near_plane=near_plane,
        far_plane=far_plane,
        packed=False,
    )

    # render_colors: (B*C, 1, H, W, 3)
    normal_maps = render_colors[:, 0].permute(0, 3, 1, 2)  # (B*C, 3, H, W)
    normal_maps = normal_maps.reshape(B, C, 3, height, width)
    return normal_maps.squeeze(0) if B == 1 else normal_maps


def _gaussian_normals(quats: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Compute per-Gaussian normal = direction of minimum scale axis.

    For a 3D Gaussian, the covariance is R @ diag(s²) @ R^T.
    The eigenvector with the smallest eigenvalue (= shortest axis) is the normal.

    Args:
        quats:  (N_gs, 4)  quaternions [w, x, y, z]
        scales: (N_gs, 3)  per-axis scales

    Returns:
        normals: (N_gs, 3)  unit vectors in [-1, 1]
    """
    # Quaternion → rotation matrix
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    N = quats.shape[0]
    R = torch.zeros(N, 3, 3, device=quats.device, dtype=quats.dtype)
    xx, yy, zz = x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z

    R[:, 0, 0] = 1 - 2 * (yy + zz)
    R[:, 0, 1] = 2 * (xy - wz)
    R[:, 0, 2] = 2 * (xz + wy)
    R[:, 1, 0] = 2 * (xy + wz)
    R[:, 1, 1] = 1 - 2 * (xx + zz)
    R[:, 1, 2] = 2 * (yz - wx)
    R[:, 2, 0] = 2 * (xz - wy)
    R[:, 2, 1] = 2 * (yz + wx)
    R[:, 2, 2] = 1 - 2 * (xx + yy)

    # Find index of minimum scale for each Gaussian
    min_idx = scales.argmin(dim=-1)  # (N_gs,)  ∈ {0, 1, 2}

    # Extract the corresponding column of R as the normal direction
    normals = R[torch.arange(N), :, min_idx]  # (N_gs, 3)
    return normals


def c2w_to_w2c(c2w: torch.Tensor) -> torch.Tensor:
    """Convert camera-to-world (c2w) 4×4 matrix to world-to-camera (w2c)."""
    R = c2w[..., :3, :3]
    t = c2w[..., :3, 3:4]
    R_inv = R.transpose(-1, -2)
    t_inv = -(R_inv @ t)
    w2c = torch.cat([
        torch.cat([R_inv, t_inv], dim=-1),
        c2w[..., 3:4, :],
    ], dim=-2)
    return w2c
