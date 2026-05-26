"""
D-LHM: Dynamic Large Human Reconstruction Model (PyTorch Lightning).

Stage 0 (debug_overfit):
  - Learnable UV feature map instead of encoder
  - No temporal aggregation (single frame)
  - LBS rigid deformation (no non-rigid residuals)
  - gsplat rendering + multi-term loss
"""

from __future__ import annotations
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

# pytorch_lightning is only needed for LightningModule-based training.
# Overfit tests use direct forward() and don't need Lightning.
try:
    import pytorch_lightning as pl
    _has_pl = True
except Exception:
    _has_pl = False
    pl = None

from .gaussian_decoder import MultiHeadUNet, GaussianParams
from .deformation import DeformationModule
from .uv_backproj_encoder import UVBackProjEncoder
from .uv_aggregation import AvgPoolTemporal, SpatioTemporalAttention, TemporalConv3D
from .identity_adapter import IdentityAdapter
from ..losses.render_loss import RenderLoss
from ..losses.temporal_loss import TemporalLoss
from ..losses.topology_loss import TopologyLoss
from ..losses.semantic_loss import SemanticLoss
from ..utils.smplx_utils import SMPLXUtils
from ..utils.uv_utils import UVUtils
from ..utils.render_utils import render_gaussians, render_gaussians_multi_view, c2w_to_w2c


# LUT cache path (persistent between runs)
_LUT_CACHE_PATH = '/tmp/smplx_uv_lut_{res}.pt'


class _DummyLightningModule(nn.Module):
    """Minimal replacement for pl.LightningModule when pytorch_lightning is unavailable."""
    def log(self, *args, **kwargs):
        pass
    def save_hyperparameters(self, *args, **kwargs):
        pass

_pl_base = pl.LightningModule if _has_pl else _DummyLightningModule


class DLHM(_pl_base):
    """
    D-LHM main model.

    Args:
        cfg: full OmegaConf config from d_lhm_debug.yaml
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))

        m = cfg.model
        self.uv_resolution  = m.uv_resolution
        self.sh_degree      = m.sh_degree
        self.feature_dim    = m.feature_dim
        self.stage          = cfg.training.stage
        self.temporal_on    = m.temporal.enabled
        self.deform_on      = m.deformation.enabled
        self.image_size     = cfg.debug.image_size

        # ---- SMPL-X + UV utilities ----
        self.smplx_utils = SMPLXUtils(
            smplx_path=cfg.paths.smplx_path,
            uv_resolution=self.uv_resolution,
        )
        # Load or build UV LUTs (always T-pose; LBS handles world-space placement)
        lut_path = _LUT_CACHE_PATH.format(res=self.uv_resolution)
        if not self.smplx_utils.load_lut_cache(lut_path):
            self.smplx_utils.build_uv_luts()
            self.smplx_utils.save_lut_cache(lut_path)

        uv_xyz, uv_normal, uv_valid = self.smplx_utils.build_uv_luts()

        # Apply SMPL body scale: shrink silhouette to better match mask boundaries
        self.smpl_scale = float(getattr(m, 'smpl_scale', 0.95))
        if abs(self.smpl_scale - 1.0) > 1e-6:
            center = uv_xyz[uv_valid].mean(dim=0)            # (3,)
            uv_xyz_scaled = uv_xyz.clone()
            uv_xyz_scaled[uv_valid] = center + (uv_xyz_scaled[uv_valid] - center) * self.smpl_scale
            uv_xyz = uv_xyz_scaled

        # Register LUTs as non-gradient buffers
        self.register_buffer('uv_xyz_lut',    uv_xyz)        # (H, W, 3)
        self.register_buffer('uv_normal_lut', uv_normal)     # (H, W, 3)
        self.register_buffer('uv_valid_mask', uv_valid)      # (H, W) bool

        # ---- Module 3: Gaussian decoder ----
        self.gaussian_decoder = MultiHeadUNet(
            cfg=m.decoder,
            in_channels=self.feature_dim,
            base_channels=m.decoder.base_channels,
            sh_degree=self.sh_degree,
            max_offset_cm=m.deformation.max_offset_cm,
        )

        # ---- Stage 1+: UV back-projection encoder ----
        if self.stage != 0:
            self.encoder = UVBackProjEncoder(
                feature_dim=self.feature_dim,
                pretrained_path=cfg.paths.pretrained_path,
                freeze_backbone=True,
            )
        else:
            # Stage 0 fallback: not used, but keep for parameter counting
            self.learnable_uv_feat = nn.Parameter(
                torch.randn(1, self.feature_dim, self.uv_resolution, self.uv_resolution) * 0.02
            )

        # ---- SMPL-X conditioning projection ----
        # betas(10) + body_pose(63) + global_orient(3) = 76
        smplx_raw_dim = 76
        self.smplx_code_proj = nn.Linear(smplx_raw_dim, 256)

        # ---- Module 4: deformation ----
        self.deformation = DeformationModule(
            cfg=m.deformation,
            feature_dim=self.feature_dim,
        )

        # ---- Stage 3: identity-adaptive conditioning ----
        id_cfg = getattr(m, 'identity', None)
        if id_cfg is not None:
            self.identity_adapter = IdentityAdapter(
                num_identities=getattr(id_cfg, 'num_identities', 7),
                dim=getattr(id_cfg, 'dim', 256),
                decoder_channels=m.decoder.base_channels * 8,
            )
        else:
            self.identity_adapter = None

        # ---- Stage 0 direct per-Gaussian parameters (bypass shared UNet decoder) ----
        # Standard 3DGS approach: each Gaussian optimized independently, no shared weights.
        # Avoids the majority-background gradient collapse that kills the shared decoder.
        if self.stage == 0:
            N_gs = int(uv_valid.sum().item())
            K_sh = (self.sh_degree + 1) ** 2   # 16 for sh_degree=3
            self.direct_log_opacity = nn.Parameter(torch.full((N_gs,), -4.0))
            self.direct_log_scale   = nn.Parameter(torch.full((N_gs, 3), -4.0))
            self.direct_rotations   = nn.Parameter(torch.zeros(N_gs, 4))
            self.direct_rotations.data[:, 0] = 1.0   # identity quaternion
            self.direct_sh          = nn.Parameter(torch.zeros(N_gs, K_sh, 3))  # (N_gs, K, 3)

        # ---- Losses ----
        lw = cfg.training.loss_weights
        self.render_loss   = RenderLoss(lpips_weight=lw.perceptual)
        self.temporal_loss = TemporalLoss()
        self.topology_loss = TopologyLoss()
        self.loss_weights  = lw

        # Stage 3 semantic loss (optional, controlled by config)
        sem_cfg = getattr(m, 'semantic', None)
        if sem_cfg is not None:
            self.semantic_loss = SemanticLoss(
                entropy_weight=getattr(sem_cfg, 'entropy_weight', 0.01),
                smoothness_weight=getattr(sem_cfg, 'smoothness_weight', 0.001),
                rigidity_prior_weight=getattr(sem_cfg, 'rigidity_prior_weight', 0.01),
                num_classes=getattr(sem_cfg, 'num_classes', 3),
            )
        else:
            self.semantic_loss = None

        # ---- Stage 1+ temporal aggregation ----
        if self.stage != 0 and self.temporal_on:
            t_cfg = m.temporal
            t_type = getattr(t_cfg, 'type', 'spatiotemporal_attention')
            n_layers = getattr(t_cfg, 'num_layers', 4)
            if t_type == 'avg_pool':
                self.temporal_module = AvgPoolTemporal()
            elif t_type == 'spatiotemporal_attention':
                self.temporal_module = SpatioTemporalAttention(
                    feature_dim=self.feature_dim,
                    num_layers=n_layers,
                    uv_resolution=self.uv_resolution,
                )
            else:
                self.temporal_module = TemporalConv3D(
                    feature_dim=self.feature_dim,
                    num_layers=n_layers,
                )

        # Module 1 wired: Stage 0 → direct params, Stage 1+ → UVBackProjEncoder

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Args:
            batch:
              images:       (B, N_view, T, 3, H, W)
              masks:        (B, N_view, T, 1, H, W)
              Ks:           (B, N_view, 3, 3)
              viewmats:     (B, N_view, 4, 4)  c2w
              smplx_params: dict of (B, T, ...) or (B, ...)

        Returns:
            dict with rendered, rendered_mask, canonical_gaussians
        """
        images     = batch['images']      # (B, N_view, T, 3, H, W)
        masks      = batch['masks']
        Ks         = batch['Ks']          # (B, N_view, 3, 3)
        c2w_mats   = batch['viewmats']    # (B, N_view, 4, 4)  c2w
        smplx_params = batch['smplx_params']

        B, N_view, T, _, H, W = images.shape
        device = images.device

        # NeRF/OpenGL c2w → OpenCV c2w: flip Y and Z camera axes
        # transforms.json stores c2w in Blender/NeRF convention (camera looks -Z),
        # but gsplat expects OpenCV convention (camera looks +Z).
        c2w_opencv = c2w_mats.clone()
        c2w_opencv[..., :3, 1:3] *= -1
        # Convert c2w → w2c for gsplat
        w2c_mats = c2w_to_w2c(c2w_opencv.view(B * N_view, 4, 4)).view(B, N_view, 4, 4)

        # ---- Build canonical Gaussians ----
        if self.stage == 0:
            # Direct per-Gaussian params (no shared decoder).
            # Each Gaussian only receives gradient from its own pixels → no background dominance.
            mesh_pos = self.uv_xyz_lut[self.uv_valid_mask].to(device)   # (N_gs, 3)
            opacities = torch.sigmoid(self.direct_log_opacity).unsqueeze(0).expand(B, -1).unsqueeze(-1)  # (B, N_gs, 1)
            scales    = (F.softplus(self.direct_log_scale) + 1e-6).unsqueeze(0).expand(B, -1, -1)       # (B, N_gs, 3)
            rotations = F.normalize(self.direct_rotations, dim=-1).unsqueeze(0).expand(B, -1, -1)       # (B, N_gs, 4)
            sh_coeffs = self.direct_sh.unsqueeze(0).expand(B, -1, -1, -1)                               # (B, N_gs, K, 3)
            canonical_gaussians = GaussianParams(
                means    = mesh_pos.unsqueeze(0).expand(B, -1, -1),   # (B, N_gs, 3)
                scales   = scales,
                rotations= rotations,
                opacities= opacities,
                sh_coeffs= sh_coeffs,
            )
        else:
            # Stage 1+: UV back-projection encoder (all T frames) → temporal aggregation → UNet decoder
            precomputed = batch.get('precomputed_F_uv_frames', None)
            if precomputed is not None:
                # Use cached features (massive speedup for overfit training)
                F_uv_frames = [precomputed[t].to(device) for t in range(T)]
            else:
                tpose_uvxyz_b = self.uv_xyz_lut[self.uv_valid_mask].unsqueeze(0).expand(B, -1, -1)
                F_uv_frames = []
                for t_enc in range(T):
                    smplx_t_enc = _slice_smplx_t(smplx_params, t=t_enc)
                    lbs_w_enc, jt_enc = self.smplx_utils.compute_lbs(smplx_t_enc, self.uv_valid_mask, device)
                    posed_uvxyz_t = _apply_lbs_positions(tpose_uvxyz_b, lbs_w_enc, jt_enc, device)
                    F_uv_t = self.encoder(
                        images[:, :, t_enc],
                        posed_uvxyz_t,
                        Ks,
                        w2c_mats,
                        self.uv_valid_mask,
                        self.uv_resolution,
                    )
                    F_uv_frames.append(F_uv_t)

            # _encoder_only: skip temporal fusion, decoder, and rendering.
            # Returns per-frame UV features only — used during full-sequence
            # pre-computation to cache encoder outputs without rendering cost.
            if batch.get('_encoder_only', False):
                return {'F_uv_frames': torch.stack(F_uv_frames, dim=1)}

            if self.temporal_on and T > 1 and hasattr(self, 'temporal_module'):
                # Temporal aggregation: (B, T, D, H_uv, W_uv) → (B, D, H_uv, W_uv)
                F_uv = self.temporal_module(torch.stack(F_uv_frames, dim=1))
            else:
                F_uv = F_uv_frames[0]  # single frame: use frame 0

            # Export per-frame features for caching (requested via batch flag)
            if batch.get('_export_uv_frames', False):
                uv_frames_out = torch.stack(F_uv_frames, dim=1)  # (B, T, D, H, W)

            smplx_code = self._build_smplx_code(smplx_params, t=0, device=device)
            identity_code = self._build_identity_code(batch, device)
            canonical_gaussians = self.gaussian_decoder(
                F_uv,
                self.uv_xyz_lut,
                self.uv_normal_lut,
                self.uv_valid_mask,
                smplx_code,
                identity_code=identity_code,
            )

        # ---- Render per frame × view ----
        rendered_frames = []
        rendered_masks  = []
        posed_means_list = []  # (T,) list of (B, N_gs, 3) for temporal loss

        for t in range(T):
            smplx_t = _slice_smplx_t(smplx_params, t)
            smplx_tm1 = _slice_smplx_t(smplx_params, max(t - 1, 0)) if t > 0 else None
            smplx_tm2 = _slice_smplx_t(smplx_params, max(t - 2, 0)) if t > 1 else None

            # LBS deformation
            lbs_weights, joint_transforms = self.smplx_utils.compute_lbs(
                smplx_t, self.uv_valid_mask, device
            )
            posed = self.deformation(
                canonical_gaussians, smplx_t,
                lbs_weights, joint_transforms,
                smplx_params_t_minus1=smplx_tm1,
                smplx_params_t_minus2=smplx_tm2,
            )
            posed_means_list.append(posed.means)  # (B, N_gs, 3)

            frame_rgbs   = []
            frame_alphas = []
            for v in range(N_view):
                bg = None if self.stage == 0 else torch.ones(3, device=device, dtype=torch.float32)
                rgb, alpha = render_gaussians(
                    gaussians=posed,
                    viewmat=w2c_mats[:, v],
                    K=Ks[:, v],
                    height=H, width=W,
                    sh_degree=self.sh_degree,
                    batch_idx=0,
                    background=bg,
                )
                frame_rgbs.append(rgb.unsqueeze(0))
                frame_alphas.append(alpha.unsqueeze(0))

            frame_rgb  = torch.stack(frame_rgbs,   dim=1)
            frame_alph = torch.stack(frame_alphas, dim=1)
            rendered_frames.append(frame_rgb)
            rendered_masks.append(frame_alph)

        rendered  = torch.stack(rendered_frames, dim=2)  # (1, V, T, 3, H, W)
        rendered_m = torch.stack(rendered_masks, dim=2)  # (1, V, T, 1, H, W)

        # Repeat batch dim if B > 1 (render only supports batch_idx=0 now)
        if B > 1:
            rendered   = rendered.expand(B, -1, -1, -1, -1, -1)
            rendered_m = rendered_m.expand(B, -1, -1, -1, -1, -1)

        # Per-frame deformation deltas for temporal loss
        delta_mu = None
        if len(posed_means_list) >= 2:
            delta_mu = torch.stack([
                posed_means_list[t] - posed_means_list[t - 1]
                for t in range(1, len(posed_means_list))
            ], dim=1)  # (B, T-1, N_gs, 3)

        out = {
            'rendered':            rendered,
            'rendered_mask':       rendered_m,
            'canonical_gaussians': canonical_gaussians,
            'delta_mu':            delta_mu,
        }
        if self.stage != 0:
            out['F_uv'] = F_uv
        if batch.get('_export_uv_frames', False):
            out['F_uv_frames'] = uv_frames_out  # (B, T, D, H, W) per-frame features
        return out

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        out = self(batch)

        gt_images = batch['images']    # (B, V, T, 3, H, W)
        gt_masks  = batch['masks']     # (B, V, T, 1, H, W)

        losses = self._compute_losses(out, gt_images, gt_masks)
        total  = sum(
            float(getattr(self.loss_weights, k, 1.0)) * v
            for k, v in losses.items()
        )

        self.log('train/loss', total, prog_bar=True, on_step=True)
        for k, v in losses.items():
            self.log(f'train/{k}', v, on_step=True)

        if batch_idx % 50 == 0:
            psnr = _compute_psnr(out['rendered'], gt_images)
            self.log('train/psnr', psnr, prog_bar=True, on_step=True)

        return total

    def validation_step(self, batch: Dict[str, Any], batch_idx: int):
        with torch.no_grad():
            out = self(batch)
        gt_images = batch['images']
        gt_masks  = batch['masks']
        losses = self._compute_losses(out, gt_images, gt_masks)
        total = sum(float(getattr(self.loss_weights, k, 1.0)) * v for k, v in losses.items())
        psnr = _compute_psnr(out['rendered'], gt_images)
        self.log('val/loss',  total, prog_bar=True)
        self.log('val/psnr',  psnr,  prog_bar=True)

    def configure_optimizers(self):
        t = self.cfg.training
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=t.learning_rate, weight_decay=t.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=t.max_steps
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'},
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_losses(self, out, gt_images, gt_masks):
        pred      = out['rendered']       # (B, V, T, 3, H, W)  — white background
        losses = {}

        if self.stage == 0:
            # Foreground-masked L1 with black background.
            # Each body Gaussian only covers person pixels (LBS places it at body surface).
            # Avoids degenerate all-white solution: no bg-pixel loss means no net SH push toward white.
            # No mask BCE needed: fg Gaussians get alpha↑ gradient from fg pixels; bg Gaussians get no gradient.
            fg = (gt_masks > 0.5).expand_as(pred)
            losses['render'] = F.l1_loss(pred[fg], gt_images[fg]) if fg.any() else pred.sum() * 0.0
        else:
            # Stage 1+: foreground-masked L1 + mask BCE
            pred_mask = out['rendered_mask']
            fg = (gt_masks > 0.5).expand_as(pred)
            losses['render'] = F.l1_loss(pred[fg], gt_images[fg]) if fg.any() else pred.sum() * 0.0
            losses['mask'] = F.binary_cross_entropy(
                pred_mask.clamp(1e-6, 1 - 1e-6), gt_masks.float()
            )

        losses['topology'] = self.topology_loss(
            out['canonical_gaussians'], self.uv_valid_mask, self.uv_resolution
        )
        canon = out['canonical_gaussians']
        mesh_pos = self.uv_xyz_lut[self.uv_valid_mask].unsqueeze(0)  # (1, N_gs, 3)
        offset_sq = ((canon.means - mesh_pos.to(canon.means.device)) ** 2).mean(dim=-1)  # (B, N_gs)

        if canon.rigidity_score is not None and self.stage != 0:
            # Rigidity-weighted: rigid Gaussians penalized more for offset from mesh.
            # 0.01 * mean(rigidity) prevents collapse to all-zero rigidity.
            rig = canon.rigidity_score.squeeze(-1)  # (B, N_gs)
            losses['canonical_offset'] = (rig * offset_sq).mean() + 0.01 * rig.mean()
        else:
            losses['canonical_offset'] = offset_sq.mean()

        # Temporal losses (velocity + acceleration on per-frame deformation deltas)
        if out.get('delta_mu') is not None and self.deform_on:
            temporal_losses = self.temporal_loss(delta_mu=out['delta_mu'])
            for k, v in temporal_losses.items():
                losses[k] = v

        # Semantic losses (Stage 3): entropy, smoothness, body-rigidity prior
        if (self.semantic_loss is not None
                and canon.semantic_logits is not None
                and canon.rigidity_score is not None):
            sem_losses = self.semantic_loss(
                canon.semantic_logits,
                canon.rigidity_score,
                self.uv_valid_mask,
                self.uv_resolution,
            )
            for k, v in sem_losses.items():
                losses[k] = v

        return losses

    def _build_smplx_code(
        self,
        smplx_params: Dict[str, torch.Tensor],
        t: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Build 256-dim SMPL-X conditioning code from betas + body_pose + global_orient."""
        parts = []
        if 'betas' in smplx_params:
            bp = smplx_params['betas']
            bp = bp[:, t] if bp.dim() == 3 else bp
            parts.append(bp[..., :10].to(device))
        if 'body_pose' in smplx_params:
            p = smplx_params['body_pose']
            p = p[:, t] if p.dim() == 3 else p
            parts.append(p[..., :63].to(device))
        if 'global_orient' in smplx_params:
            g = smplx_params['global_orient']
            g = g[:, t] if g.dim() == 3 else g
            parts.append(g[..., :3].to(device))
        if not parts:
            return None
        code = torch.cat(parts, dim=-1)           # (B, 76)
        # Pad or trim to smplx_raw_dim
        if code.shape[-1] < 76:
            code = F.pad(code, (0, 76 - code.shape[-1]))
        else:
            code = code[..., :76]
        return self.smplx_code_proj(code.float())  # (B, 256)

    def _build_identity_code(
        self,
        batch: Dict[str, Any],
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Build identity conditioning code from batch identity index.

        Returns the raw 256-dim embedding (not the FiLM projection) which is
        consumed by FiLMBlocks inside the decoder.

        Returns None if identity_adapter is not configured or identity_idx is
        not in the batch (backward compatible with Stage 1/2).
        """
        if self.identity_adapter is None:
            return None
        identity_idx = batch.get('identity_idx', None)
        if identity_idx is None:
            return None
        return self.identity_adapter.embedding(identity_idx.to(device))

    def freeze_motion(self):
        """Freeze motion-related modules for identity-adaptive finetune.

        After this call, only the identity adapter, decoder, and semantic head
        receive gradients. Encoder, temporal module, and deformation stay frozen.
        """
        # Freeze encoder backbone
        if hasattr(self, 'encoder'):
            for p in self.encoder.parameters():
                p.requires_grad = False

        # Freeze temporal module
        if hasattr(self, 'temporal_module'):
            for p in self.temporal_module.parameters():
                p.requires_grad = False

        # Freeze deformation
        for p in self.deformation.parameters():
            p.requires_grad = False

        # Freeze SMPL-X code projection
        for p in self.smplx_code_proj.parameters():
            p.requires_grad = False

        print("[freeze_motion] Frozen: encoder, temporal, deformation, smplx_code_proj")
        print("[freeze_motion] Trainable: identity_adapter, gaussian_decoder")

    @staticmethod
    def _compute_psnr(pred, gt):
        return _compute_psnr(pred, gt)



# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------

def _compute_psnr(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    mse = F.mse_loss(pred.clamp(0, 1), gt.clamp(0, 1))
    return -10.0 * torch.log10(mse + 1e-8)


def _apply_lbs_positions(
    tpose_xyz: torch.Tensor,
    lbs_weights: torch.Tensor,
    joint_transforms: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    LBS-transform T-pose positions to posed world space.

    Args:
        tpose_xyz:       (B, N_gs, 3)  T-pose positions
        lbs_weights:     (B, N_gs, J)  skinning weights
        joint_transforms:(B, J, 4, 4)  world-space joint transform matrices

    Returns: (B, N_gs, 3) posed positions
    """
    B, N_gs, _ = tpose_xyz.shape
    lbs_weights      = lbs_weights.to(device)
    joint_transforms = joint_transforms.to(device)
    # Blend transform matrices: (B, N_gs, 4, 4)
    T = (lbs_weights.unsqueeze(-1).unsqueeze(-1) * joint_transforms.unsqueeze(1)).sum(dim=2)
    ones     = torch.ones(B, N_gs, 1, device=device, dtype=tpose_xyz.dtype)
    means_h  = torch.cat([tpose_xyz, ones], dim=-1).unsqueeze(-1)  # (B, N_gs, 4, 1)
    return (T @ means_h).squeeze(-1)[..., :3]                       # (B, N_gs, 3)


def _slice_smplx_t(
    smplx_params: Dict[str, torch.Tensor], t: int
) -> Dict[str, torch.Tensor]:
    """
    Slice per-frame SMPL-X params at time t.

    Input shapes can be (B, features) or (B, T, features).
    Always returns (B, features) for each key.
    """
    out = {}
    for k, v in smplx_params.items():
        if isinstance(v, torch.Tensor) and v.dim() == 3:
            # (B, T, features) → (B, features)
            out[k] = v[:, min(t, v.shape[1] - 1)]
        else:
            # Already (B, features) or (T, features) from dataset
            out[k] = v
    return out
