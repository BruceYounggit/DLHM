"""
Temporal losses: velocity smoothness, acceleration smoothness, optical flow.
"""

from __future__ import annotations
from typing import Optional, List
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalLoss(nn.Module):
    """
    L_temporal_velocity: ||Δμ_t - Δμ_{t-1}||²
    L_temporal_accel:    second-order smoothness on Δμ
    L_flow:              rendered flow vs GT flow (RAFT-computed, optional)
    """

    def velocity_loss(self, delta_mu: torch.Tensor) -> torch.Tensor:
        """
        Args:
            delta_mu: (B, T, N_gs, 3)  per-frame per-Gaussian position deltas
        Returns:
            scalar
        """
        if delta_mu.shape[1] < 2:
            return delta_mu.new_zeros(1).squeeze()
        diff = delta_mu[:, 1:] - delta_mu[:, :-1]    # (B, T-1, N_gs, 3)
        return (diff ** 2).mean()

    def acceleration_loss(self, delta_mu: torch.Tensor) -> torch.Tensor:
        """Second-order temporal smoothness."""
        if delta_mu.shape[1] < 3:
            return delta_mu.new_zeros(1).squeeze()
        v = delta_mu[:, 1:] - delta_mu[:, :-1]
        a = v[:, 1:] - v[:, :-1]
        return (a ** 2).mean()

    def flow_loss(
        self,
        rendered_frames: torch.Tensor,
        gt_frames: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Optical flow consistency loss (disabled in Stage 0).
        Args:
            rendered_frames: (B, T, 3, H, W)
            gt_frames:       (B, T, 3, H, W) optional GT for supervision
        Returns:
            scalar (zero if T < 2 or gt_frames is None)
        """
        if rendered_frames.shape[1] < 2 or gt_frames is None:
            return rendered_frames.new_zeros(1).squeeze()
        # Placeholder: RAFT-based flow supervision implemented in Step 7
        return rendered_frames.new_zeros(1).squeeze()

    def forward(
        self,
        delta_mu: Optional[torch.Tensor] = None,
        rendered_frames: Optional[torch.Tensor] = None,
        gt_frames: Optional[torch.Tensor] = None,
    ) -> dict:
        losses = {}
        if delta_mu is not None:
            losses['temporal_velocity'] = self.velocity_loss(delta_mu)
            losses['temporal_accel']    = self.acceleration_loss(delta_mu)
        if rendered_frames is not None:
            losses['flow'] = self.flow_loss(rendered_frames, gt_frames)
        return losses
