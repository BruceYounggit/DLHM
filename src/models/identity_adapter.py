"""
Identity-adaptive conditioning for Stage 3 multi-identity training.

IdentityAdapter: learnable per-sequence embedding → FiLM modulation of decoder features.
FiLMBlock: feature-wise linear modulation γ * x + β, where (γ, β) are predicted from
           the identity code via small MLPs.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class IdentityAdapter(nn.Module):
    """Learnable per-identity embedding table.

    Args:
        num_identities:  number of training sequences/identities
        dim:             embedding dimension
        decoder_channels:channel count of the decoder UNet for FiLM projection
    """

    def __init__(
        self,
        num_identities: int = 7,
        dim: int = 256,
        decoder_channels: int = 512,  # C*8 where C=base_ch=64
    ):
        super().__init__()
        self.embedding = nn.Embedding(num_identities, dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

        # Project to decoder feature dimension for FiLM conditioning
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, decoder_channels),
        )

    def forward(self, identity_idx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            identity_idx: (B,) int64 tensor of sequence indices [0, num_identities)
        Returns:
            identity_code: (B, decoder_channels) conditioning vector
        """
        emb = self.embedding(identity_idx)              # (B, dim)
        return self.proj(emb)                            # (B, decoder_channels)


class FiLMBlock(nn.Module):
    """Feature-wise Linear Modulation: out = γ * x + β.

    Given an identity code (B, C), predicts per-channel scale γ and shift β,
    then applies element-wise modulation to the feature map.

    Args:
        in_channels: channel count of the feature map being modulated
        id_code_dim: dimension of identity code input
        hidden_dim:  hidden dimension of the γ/β prediction MLP
    """

    def __init__(
        self,
        in_channels: int,
        id_code_dim: int = 256,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(id_code_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_channels * 2),
        )
        # Zero-init the output so FiLM starts as identity mapping: γ=1, β=0
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, id_code: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:       (B, C, H, W) feature map
            id_code: (B, id_code_dim) identity conditioning vector
        Returns:
            (B, C, H, W) modulated feature map
        """
        B, C = x.shape[:2]
        params = self.net(id_code)                       # (B, C*2)
        gamma, beta = params.chunk(2, dim=-1)            # each (B, C)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1) + 1.0  # start at γ≈1
        beta  = beta.unsqueeze(-1).unsqueeze(-1)          # start at β≈0
        return gamma * x + beta
