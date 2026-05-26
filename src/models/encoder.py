"""
Module 1: Per-frame multi-modal encoder based on LHM MBHT.

Reuses LHM's Multimodal Body-Head Transformer backbone:
- DINOv2 ViT extracts image tokens per view
- Body anchor points (sampled from SMPL-X T-pose surface) provide body tokens
- Cross-attention fuses image tokens with body tokens
- Head feature pyramid provides multi-scale facial features
- Outputs fused feature F_t^v in R^(L x D), D=1024

Stage 0: load LHM pretrained weights; VGGT interface reserved but disabled.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict

import torch
import torch.nn as nn
from omegaconf import DictConfig


@dataclass
class EncoderOutput:
    """
    image_tokens: (B, N_view, L, D)  -- per-view fused token sequence
    head_features: list of (B, N_view, C_i, H_i, W_i)  -- head pyramid (multi-scale)
    """
    image_tokens: torch.Tensor
    head_features: Optional[list] = None


class MBHTEncoder(nn.Module):
    """
    Multimodal Body-Head Transformer encoder (LHM-style).

    Wraps DINOv2 image backbone + body anchor cross-attention + head feature
    pyramid.  When cfg.use_vggt=True the DINOv2 backbone is swapped for a VGGT
    encoder (reserved interface, not yet implemented).

    Args:
        cfg: encoder sub-config (model.encoder section of d_lhm_debug.yaml)
        feature_dim: output token dimension D (default 1024)
        smplx_path: path to SMPL-X model files
        pretrained_path: path to LHM pretrained weights
    """

    def __init__(
        self,
        cfg: DictConfig,
        feature_dim: int = 1024,
        smplx_path: Optional[str] = None,
        pretrained_path: Optional[str] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.feature_dim = feature_dim
        self.use_vggt = getattr(cfg, "use_vggt", False)
        self.use_head_pyramid = getattr(cfg, "use_head_pyramid", True)

        # --- image backbone ---
        if self.use_vggt:
            # Reserved: replace DINOv2 with VGGT
            self._build_vggt_encoder(pretrained_path)
        else:
            self._build_dinov2_encoder(cfg, pretrained_path)

        # --- body anchor positional encoding ---
        # Body anchors are sampled from SMPL-X T-pose; each anchor → body token
        self.body_anchor_pe = nn.Sequential(
            nn.Linear(3, 256),
            nn.SiLU(),
            nn.Linear(256, feature_dim),
        )

        # --- cross-attention: image tokens attend to body tokens ---
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=8,
            batch_first=True,
        )
        self.cross_attn_norm = nn.LayerNorm(feature_dim)

        # projection from backbone dim to feature_dim (if needed)
        backbone_dim = 768  # DINOv2-B
        if backbone_dim != feature_dim:
            self.feat_proj = nn.Linear(backbone_dim, feature_dim)
        else:
            self.feat_proj = nn.Identity()

        # --- head feature pyramid (LHM-style) ---
        if self.use_head_pyramid:
            self._build_head_pyramid()

    # ------------------------------------------------------------------
    # Private builders (called from __init__)
    # ------------------------------------------------------------------

    def _build_dinov2_encoder(self, cfg: DictConfig, pretrained_path: Optional[str]):
        """Build DINOv2 ViT-B/14 backbone (optionally loading LHM weights)."""
        import sys, os
        lhm_root = os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..', 'LHM')
        if os.path.isdir(lhm_root) and lhm_root not in sys.path:
            sys.path.insert(0, os.path.abspath(lhm_root))
        try:
            from LHM.models.encoders.dinov2_wrapper import Dinov2Wrapper
            self.image_backbone = Dinov2Wrapper(
                model_name='dinov2_vitb14',
                freeze=True,
                encoder_feat_dim=768,
            )
        except Exception:
            # Fallback: lightweight stub so skeleton imports succeed
            self.image_backbone = _DINOv2Stub()

    def _build_vggt_encoder(self, pretrained_path: Optional[str]):
        """Reserved VGGT encoder interface (not yet implemented)."""
        raise NotImplementedError(
            "VGGT encoder not yet integrated. Set use_vggt=false in config."
        )

    def _build_head_pyramid(self):
        """Multi-scale head feature extractor (LHM-style)."""
        self.head_pyramid = nn.ModuleList([
            nn.Conv2d(768, 256, 1),
            nn.Conv2d(768, 128, 1),
            nn.Conv2d(768, 64, 1),
        ])

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        images: torch.Tensor,
        body_anchors: torch.Tensor,
        head_bbox: Optional[torch.Tensor] = None,
    ) -> EncoderOutput:
        """
        Args:
            images:       (B, N_view, 3, H, W)   input RGB frames, values in [0,1]
            body_anchors: (B, N_anchor, 3)        SMPL-X T-pose surface anchor XYZ
            head_bbox:    (B, N_view, 4) optional bounding boxes for head crops

        Returns:
            EncoderOutput with
              image_tokens: (B, N_view, L, D)
              head_features: list of (B, N_view, C, H', W')  or None
        """
        B, N_view, C, H, W = images.shape

        # -- image tokens via DINOv2 --
        imgs_flat = images.view(B * N_view, C, H, W)
        img_feats = self.image_backbone(imgs_flat)            # (B*V, L_img, 768)
        img_feats = self.feat_proj(img_feats)                  # (B*V, L_img, D)

        # -- body tokens via anchor PE --
        body_tokens = self.body_anchor_pe(body_anchors)        # (B, N_anchor, D)
        body_tokens_exp = body_tokens.unsqueeze(1).expand(
            -1, N_view, -1, -1
        ).reshape(B * N_view, -1, self.feature_dim)            # (B*V, N_anchor, D)

        # -- cross-attention: image tokens as Q, body tokens as KV --
        fused, _ = self.cross_attn(
            query=img_feats,
            key=body_tokens_exp,
            value=body_tokens_exp,
        )
        fused = self.cross_attn_norm(img_feats + fused)        # residual
        image_tokens = fused.view(B, N_view, -1, self.feature_dim)

        # -- head feature pyramid (optional) --
        head_features = None
        if self.use_head_pyramid and hasattr(self, 'head_pyramid'):
            head_features = self._extract_head_features(img_feats, head_bbox, B, N_view, H, W)

        return EncoderOutput(image_tokens=image_tokens, head_features=head_features)

    def _extract_head_features(self, img_feats, head_bbox, B, N_view, H, W):
        """Extract multi-scale head features from backbone feature maps."""
        # Simplified: reshape tokens back to spatial grid and apply pyramid conv
        L = img_feats.shape[1]
        grid_size = int(L ** 0.5)
        feat_map = img_feats.view(B * N_view, grid_size, grid_size, -1).permute(0, 3, 1, 2)
        head_feats = []
        for conv in self.head_pyramid:
            head_feats.append(
                conv(feat_map).view(B, N_view, *conv(feat_map).shape[1:])
            )
        return head_feats

    def load_lhm_pretrained(self, pretrained_path: str):
        """Load LHM pretrained weights for the encoder backbone."""
        import os, torch
        ckpt_path = os.path.join(pretrained_path, 'model.safetensors')
        if not os.path.exists(ckpt_path):
            import glob
            candidates = glob.glob(os.path.join(pretrained_path, '*.safetensors'))
            if not candidates:
                print(f"[WARN] No pretrained weights found at {pretrained_path}, skipping.")
                return
            ckpt_path = candidates[0]
        try:
            from safetensors.torch import load_file
            state = load_file(ckpt_path)
            # Extract encoder-relevant keys
            enc_state = {
                k.replace('encoder.', ''): v
                for k, v in state.items()
                if k.startswith('encoder.')
            }
            missing, unexpected = self.image_backbone.load_state_dict(enc_state, strict=False)
            print(f"[INFO] Loaded LHM encoder weights: {len(enc_state)} keys, "
                  f"missing={len(missing)}, unexpected={len(unexpected)}")
        except Exception as e:
            print(f"[WARN] Failed to load pretrained encoder: {e}")


class _DINOv2Stub(nn.Module):
    """Lightweight fallback when LHM DINOv2 wrapper is unavailable at import time."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 768)

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)          # (B, H*W, 3)
        return self.proj(tokens)                        # (B, H*W, 768)
