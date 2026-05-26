"""
UV utilities: projection, accumulation, lookup-table construction.

Provides:
  - uv_xyz_lut, uv_normal_lut, uv_valid_mask (from SMPLXUtils)
  - project_to_uv: project 3D points to UV space given camera
  - accumulate_rgb_texture: blend multi-view pixels onto UV canvas
  - token_to_uv_coords: map encoder tokens to UV coordinates

Detailed implementation in Step 3.
"""

from __future__ import annotations
from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .smplx_utils import SMPLXUtils


class UVUtils:
    """
    Manages UV↔3D mappings for D-LHM.

    Args:
        uv_resolution: UV texture resolution (H = W)
        smplx_utils:   SMPLXUtils instance for LUT construction
    """

    def __init__(self, uv_resolution: int, smplx_utils: SMPLXUtils):
        self.uv_resolution = uv_resolution
        self.smplx_utils = smplx_utils

        # Build LUTs (lazy: first call triggers construction)
        self.uv_xyz_lut, self.uv_normal_lut, self.uv_valid_mask = (
            smplx_utils.build_uv_luts()
        )

    # ------------------------------------------------------------------

    def project_to_uv(
        self,
        points_3d: torch.Tensor,
        smplx_params: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Project 3D points in world space to canonical UV coordinates.

        Inverse LBS is NOT needed because UV is defined on the template mesh.
        Instead: find nearest UV texel for each 3D point using the LUT.

        Args:
            points_3d:    (B, N, 3)  world-space 3D points
            smplx_params: SMPL-X pose/shape for current frame

        Returns:
            uv_coords:   (B, N, 2)  UV coordinates in [0, 1]
            valid:       (B, N)     bool, True = successfully projected
        """
        raise NotImplementedError("Implemented in Step 3")

    def accumulate_rgb_texture(
        self,
        images: torch.Tensor,
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
        smplx_params: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Rasterize multi-view images onto UV texture canvas.

        Args:
            images:       (B, N_view, 3, H, W)
            viewmats:     (B, N_view, 4, 4)  camera extrinsics (c2w)
            Ks:           (B, N_view, 3, 3)
            smplx_params: SMPL-X params for current frame

        Returns:
            rgb_texture:  (B, 3, H_uv, W_uv)  accumulated UV RGB
            vis_mask:     (B, 1, H_uv, W_uv)  visibility mask
        """
        raise NotImplementedError("Implemented in Step 3")

    def token_to_uv_coords(
        self,
        image_tokens: torch.Tensor,
        token_grid_size: int,
        smplx_params: Dict[str, torch.Tensor],
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Map image encoder tokens (on regular ViT grid) to UV coordinates via
        camera projection + UV lookup table.

        Args:
            image_tokens:   (B, N_view, L, D)  where L = grid_size^2
            token_grid_size: sqrt(L), e.g. 37 for ViT-B/14 on 518px input
            smplx_params:   SMPL-X params for current frame
            viewmats:       (B, N_view, 4, 4)
            Ks:             (B, N_view, 3, 3)

        Returns:
            uv_coords:    (B, N_view, L, 2)  UV coords ∈ [0,1] per token
            visibility:   (B, N_view, L)     bool
        """
        raise NotImplementedError("Implemented in Step 5")
