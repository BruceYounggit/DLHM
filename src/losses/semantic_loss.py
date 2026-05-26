"""
Semantic-aware losses for Stage 3 identity-adaptive training.

Operates on per-Gaussian semantic logits (body/cloth/hair, 3 classes) and
rigidity scores to enforce meaningful semantic decomposition:

1. Semantic entropy: push Gaussians toward one-hot decisions (not uniform)
2. Body rigidity prior: Gaussians classified as "body" should be highly rigid
3. Semantic smoothness: adjacent UV texels should have similar semantic types
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticLoss(nn.Module):
    """
    Args:
        entropy_weight:       weight for semantic entropy loss
        smoothness_weight:    weight for UV-space semantic smoothness
        rigidity_prior_weight:weight for body→rigid, cloth/hair→flexible prior
        num_classes:          3 (body=0, cloth=1, hair=2)
    """

    def __init__(
        self,
        entropy_weight: float = 0.01,
        smoothness_weight: float = 0.001,
        rigidity_prior_weight: float = 0.01,
        num_classes: int = 3,
    ):
        super().__init__()
        self.entropy_weight = entropy_weight
        self.smoothness_weight = smoothness_weight
        self.rigidity_prior_weight = rigidity_prior_weight
        self.num_classes = num_classes

    def forward(
        self,
        semantic_logits: torch.Tensor,
        rigidity_scores: torch.Tensor,
        uv_valid_mask: torch.Tensor,
        uv_resolution: int,
    ) -> dict:
        """
        Args:
            semantic_logits:  (B, N_gs, 3) raw logits for body/cloth/hair
            rigidity_scores:  (B, N_gs, 1) or (B, N_gs) in [0,1]
            uv_valid_mask:    (H, W) bool
            uv_resolution:    int, H = W
        Returns:
            dict of {'semantic_entropy': ..., 'semantic_smoothness': ...,
                     'body_rigidity_prior': ...}
        """
        B, N_gs, C = semantic_logits.shape
        H = W = uv_resolution
        rigidity = rigidity_scores.squeeze(-1)  # (B, N_gs)

        # 1. Semantic entropy: penalize uniform distributions over classes
        # Numerically stable: clamp log-probs to avoid 0 * (-inf) = NaN
        probs = F.softmax(semantic_logits, dim=-1)      # (B, N_gs, 3)
        log_probs = torch.clamp(F.log_softmax(semantic_logits, dim=-1), min=-100.0)
        entropy = -(probs * log_probs).sum(dim=-1)       # (B, N_gs)
        sem_entropy = entropy.mean()

        # 2. Body rigidity prior:
        #    body (class 0) → high rigidity (rig → 1)
        #    cloth/hair (class 1,2) → low rigidity (rig → 0)
        body_prob = probs[:, :, 0]                       # (B, N_gs), prob of "body"
        nonbody_prob = 1.0 - body_prob                   # cloth + hair probability
        # Penalize high body_prob * low rigidity (body should be rigid)
        body_rigidity = (body_prob * (1.0 - rigidity)).mean()
        # Penalize high nonbody_prob * high rigidity (cloth/hair should be flexible)
        nonbody_rigidity = (nonbody_prob * rigidity).mean()
        rigidity_prior = body_rigidity + nonbody_rigidity

        # 3. Semantic smoothness: spatial gradient of semantic map in UV space
        mask = uv_valid_mask.bool()
        flat_idx = torch.where(mask.flatten())[0].to(semantic_logits.device)

        # Scatter to dense map
        sem_map = torch.zeros(B, C, H, W, device=semantic_logits.device, dtype=semantic_logits.dtype)
        sem_map_flat = sem_map.view(B, C, -1)
        sem_map_flat[:, :, flat_idx] = semantic_logits.permute(0, 2, 1)

        # Spatial gradients
        dx = sem_map[:, :, :, 1:] - sem_map[:, :, :, :-1]   # (B, C, H, W-1)
        dy = sem_map[:, :, 1:, :] - sem_map[:, :, :-1, :]   # (B, C, H-1, W)
        mask_x = (mask[:, 1:] & mask[:, :-1]).unsqueeze(0).unsqueeze(0)
        mask_y = (mask[1:, :] & mask[:-1, :]).unsqueeze(0).unsqueeze(0)
        smoothness = (
            (dx ** 2 * mask_x.float()).mean() +
            (dy ** 2 * mask_y.float()).mean()
        )

        return {
            'semantic_entropy': sem_entropy,
            'semantic_smoothness': smoothness,
            'body_rigidity_prior': rigidity_prior,
        }
