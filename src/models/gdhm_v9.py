"""
GDHM v9: Non-Rigid Regularization + Body-Part-Aware Canonical Constraints.

Extends v8 with mechanisms that address the deformation bottleneck identified
by the comprehensive diagnostic (diagnose_deformation.py):

  V9.1 — Non-Rigid Residual Regularization:
       Penalises large |d_mu| from DynamicDeformNet, forcing the encoder and
       Gaussian decoder to produce better canonical positions.

  V9.2 — Body-Part-Weighted Canonical Offset:
       Precomputes per-body-part weight map from SMPL-X T-pose coords.
       Legs (highest deformation) get higher weight, head gets lower.

  V9.3 — Strengthened Canonical Offset:
       canonical_offset loss weight increased from 0.001 -> 0.05 (50x).

Inherits all v8 mechanisms (P0 UV Dropout, P1 Temporal Gate, P2 Delta-Loss).
"""

from __future__ import annotations
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

try:
    import pytorch_lightning as pl
    _has_pl = True
except Exception:
    _has_pl = False
    pl = None

from .gaussian_decoder import MultiHeadUNet, GaussianParams
from .residual_head import ResidualGaussianHead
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
from ..utils.render_utils import (
    render_gaussians, render_gaussians_multi_view,
    render_normal_map, render_normal_map_multi_view,
    c2w_to_w2c,
)


_LUT_CACHE_PATH = '/tmp/smplx_uv_lut_{res}.pt'


# Re-use the same helpers as v6
class _DummyLightningModule(nn.Module):
    def log(self, *args, **kwargs):
        pass
    def save_hyperparameters(self, *args, **kwargs):
        pass

_pl_base = pl.LightningModule if _has_pl else _DummyLightningModule


def _slice_smplx_t(smplx_params: Dict, t: int) -> Dict:
    """Extract per-frame SMPL-X params at time t from batched dict."""
    out = {}
    for k in ['betas', 'body_pose', 'global_orient', 'transl',
              'jaw_pose', 'leye_pose', 'reye_pose', 'left_hand_pose', 'right_hand_pose']:
        v = smplx_params.get(k)
        if v is None:
            continue
        if v.dim() >= 3:
            out[k] = v[:, t] if v.shape[1] > t else v[:, 0]
        else:
            out[k] = v
    return out


def _apply_lbs_positions(
    tpose_uvxyz: torch.Tensor,
    lbs_weights: torch.Tensor,
    joint_transforms: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Apply LBS to canonical positions → posed positions (chunked over N)."""
    tpose_uvxyz = tpose_uvxyz.to(device).float()
    lbs_weights = lbs_weights.to(device).float()
    joint_transforms = joint_transforms.to(device).float()
    B, N, _ = tpose_uvxyz.shape
    J = joint_transforms.shape[1]

    CHUNK = 8192
    posed = torch.empty(B, N, 3, device=device, dtype=tpose_uvxyz.dtype)
    for start in range(0, N, CHUNK):
        end = min(start + CHUNK, N)
        w_chunk = lbs_weights[:, start:end, :]  # (B, chunk, J)
        x_chunk = tpose_uvxyz[:, start:end, :]  # (B, chunk, 3)
        x_h = torch.cat([x_chunk, torch.ones(B, end - start, 1, device=device)], dim=-1)
        T = (w_chunk.view(B, end - start, J, 1, 1) * joint_transforms.view(B, 1, J, 4, 4)).sum(dim=2)
        posed[:, start:end, :] = (T @ x_h.unsqueeze(-1)).squeeze(-1)[..., :3]
    return posed


def _compute_psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Foreground PSNR on white-composited images."""
    pred = pred.detach().float(); gt = gt.detach().float()
    m = torch.max(gt)
    return float(10.0 * torch.log10(m * m / F.mse_loss(pred, gt)))


def _merge_gaussians(
    persistent: GaussianParams,
    residual: GaussianParams,
    residual_rigidity: Optional[torch.Tensor] = None,
) -> GaussianParams:
    """Concatenate persistent and residual Gaussians along N_gs dimension."""
    B = persistent.means.shape[0]
    device = persistent.means.device
    N_res = residual.means.shape[1]

    merged = GaussianParams(
        means    = torch.cat([persistent.means, residual.means.to(device)], dim=1),
        scales   = torch.cat([persistent.scales, residual.scales.to(device)], dim=1),
        rotations= torch.cat([persistent.rotations, residual.rotations.to(device)], dim=1),
        opacities= torch.cat([persistent.opacities, residual.opacities.to(device)], dim=1),
        sh_coeffs= torch.cat([persistent.sh_coeffs, residual.sh_coeffs.to(device)], dim=1),
    )

    # UV positions
    if persistent.uv_positions is not None and residual.uv_positions is not None:
        merged.uv_positions = torch.cat(
            [persistent.uv_positions, residual.uv_positions.to(device)], dim=1,
        )

    # Rigidity: residuals default to 0 (fully flexible)
    if persistent.rigidity_score is not None:
        if residual_rigidity is not None:
            res_rig = residual_rigidity.to(device)
        else:
            res_rig = torch.zeros(B, N_res, 1, device=device)
        merged.rigidity_score = torch.cat([persistent.rigidity_score, res_rig], dim=1)

    # Semantic logits
    if persistent.semantic_logits is not None and residual.semantic_logits is not None:
        merged.semantic_logits = torch.cat(
            [persistent.semantic_logits, residual.semantic_logits.to(device)], dim=1,
        )

    return merged


def _sanitize_gaussians(g: GaussianParams, label: str = "") -> GaussianParams:
    """Replace NaN/Inf values in Gaussian parameters with safe defaults.

    NaN Gaussians would be culled at render time, but their presence in
    the computation graph causes NaN gradients during backward. Sanitizing
    them before rendering keeps the backward pass clean while maintaining
    the same number of Gaussians (avoids renderer crash from 0 Gaussians).
    """
    n_nan = torch.isnan(g.means).sum().item() + torch.isnan(g.rotations).sum().item()
    n_inf = torch.isinf(g.means).sum().item() + torch.isinf(g.rotations).sum().item()
    if n_nan > 0 or n_inf > 0:
        import sys
        print(f"[_sanitize_gaussians] {label}: fixing nan={n_nan} inf={n_inf} "
              f"in means/rotations", file=sys.stderr, flush=True)
        g = GaussianParams(
            means=torch.nan_to_num(g.means, nan=0.0, posinf=0.0, neginf=0.0),
            scales=torch.nan_to_num(g.scales, nan=-4.0, posinf=10.0, neginf=-10.0).clamp(min=-10.0, max=10.0),
            rotations=torch.nan_to_num(g.rotations, nan=0.0, posinf=0.0, neginf=0.0),
            opacities=torch.nan_to_num(g.opacities, nan=0.0, posinf=0.0, neginf=0.0),
            sh_coeffs=torch.nan_to_num(g.sh_coeffs, nan=0.0, posinf=0.0, neginf=0.0),
            uv_positions=torch.nan_to_num(g.uv_positions, nan=0.5) if g.uv_positions is not None else None,
            rigidity_score=torch.nan_to_num(g.rigidity_score, nan=0.5) if g.rigidity_score is not None else None,
            semantic_logits=torch.nan_to_num(g.semantic_logits, nan=0.0) if g.semantic_logits is not None else None,
        )
        # Fix zero-norm quaternions → identity
        r_norm = g.rotations.norm(dim=-1, keepdim=True)
        zero_mask = r_norm < 1e-8
        if zero_mask.any():
            identity = torch.tensor([1.0, 0.0, 0.0, 0.0], device=g.rotations.device, dtype=g.rotations.dtype)
            g.rotations = torch.where(zero_mask.expand_as(g.rotations),
                                      identity.view(1, 1, 4).expand_as(g.rotations),
                                      g.rotations)
            g.rotations = g.rotations / g.rotations.norm(dim=-1, keepdim=True).clamp(min=1e-10)
    return g


class GDHMv9(_pl_base):
    """
    GDHM v9: Non-Rigid Regularization + Body-Part-Aware Canonical Constraints.

    V9.1: Non-Rigid Residual Regularization — penalises large |delta_mu|
    V9.2: Body-Part-Weighted Canonical Offset — stronger constraint on legs/torso
    V9.3: Strengthened canonical_offset weight: 0.001 -> 0.05

    Inherits all v8 mechanisms.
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

        # ---- Residual head config ----
        res_cfg = getattr(m, 'residual', None)
        self.residual_on = (res_cfg is not None and getattr(res_cfg, 'enabled', True)
                            and self.stage != 0)
        if self.residual_on:
            self.num_residual = getattr(res_cfg, 'num_residual', 2048)
            self.res_num_layers = getattr(res_cfg, 'num_layers', 4)
            self.res_num_heads  = getattr(res_cfg, 'num_heads', 4)
            self.res_spatial_ds = getattr(res_cfg, 'spatial_downsample', 4)
            self.confidence_sparsity_weight = getattr(res_cfg, 'confidence_sparsity_weight', 0.001)
        else:
            self.num_residual = 0

        # ---- v8: UV Gaussian Dropout (P0) ----
        v8_cfg = getattr(m, 'v8', None)
        self.uv_dropout_rate = float(getattr(v8_cfg, 'uv_dropout_rate', 0.25))
        self.temporal_gate_on = bool(getattr(v8_cfg, 'temporal_gate_on', True))
        self.delta_loss_weight = float(getattr(v8_cfg, 'delta_loss_weight', 0.05))

        # ---- v9: Non-rigid regularization + body-part-aware losses ----
        v9_cfg = getattr(m, 'v9', None)
        self.nr_reg_weight = float(getattr(v9_cfg, 'nr_reg_weight', 0.01)
                                    if v9_cfg is not None else 0.01)
        self.body_part_canonical_weight = bool(getattr(
            v9_cfg, 'body_part_canonical_weight', True) if v9_cfg is not None else True)

        # ---- SMPL-X + UV utilities ----
        self.smplx_utils = SMPLXUtils(
            smplx_path=cfg.paths.smplx_path,
            uv_resolution=self.uv_resolution,
        )
        lut_path = _LUT_CACHE_PATH.format(res=self.uv_resolution)
        if not self.smplx_utils.load_lut_cache(lut_path):
            self.smplx_utils.build_uv_luts()
            self.smplx_utils.save_lut_cache(lut_path)

        uv_xyz, uv_normal, uv_valid = self.smplx_utils.build_uv_luts()

        self.smpl_scale = float(getattr(m, 'smpl_scale', 0.95))
        if abs(self.smpl_scale - 1.0) > 1e-6:
            center = uv_xyz[uv_valid].mean(dim=0)
            uv_xyz_scaled = uv_xyz.clone()
            uv_xyz_scaled[uv_valid] = center + (uv_xyz_scaled[uv_valid] - center) * self.smpl_scale
            uv_xyz = uv_xyz_scaled

        self.register_buffer('uv_xyz_lut',    uv_xyz)
        self.register_buffer('uv_normal_lut', uv_normal)
        self.register_buffer('uv_valid_mask', uv_valid)

        # ---- Full skinning weight map for residual LBS lookup ----
        if self.residual_on:
            weight_map = self.smplx_utils.build_full_weight_map()  # (H, W, 55) CPU
            self.register_buffer('full_weight_map', weight_map)
            # Also store the actual joint count
            self.num_joints = weight_map.shape[-1]
        else:
            self.register_buffer('full_weight_map', torch.zeros(1, 1, 1))
            self.num_joints = 55

        # ---- v9: Body-part weight map for canonical offset loss ----
        # Higher weight → stronger canonical constraint where deformation is largest.
        # Uses SMPL-X T-pose coords (Y ∈ [-1.3, 0.42], X ∈ [-0.86, 0.86]).
        body_part_map = torch.ones(self.uv_resolution, self.uv_resolution, dtype=torch.float32)
        if self.stage != 0:
            x = uv_xyz[..., 0]  # (H, W)
            y = uv_xyz[..., 1]
            # Legs: largest deformation → 3× weight
            leg_mask = (y < -0.30) & uv_valid
            body_part_map[leg_mask] = 3.0
            # Torso: moderate deformation → 2× weight
            torso_mask = (y >= -0.30) & (y <= 0.10) & (x.abs() < 0.25) & uv_valid
            body_part_map[torso_mask] = 2.0
            # Arms: moderate deformation → 1.5× weight
            arm_mask = (x.abs() > 0.20) & (y > -0.50) & uv_valid
            body_part_map[arm_mask] = 1.5
            # Head: controlled deformation → 1.0× (default)
            # Invalid regions stay at 1.0
        self.register_buffer('body_part_weight_map', body_part_map)

        # ---- Gaussian decoder ----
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
            self.learnable_uv_feat = nn.Parameter(
                torch.randn(1, self.feature_dim, self.uv_resolution, self.uv_resolution) * 0.02
            )

        # ---- SMPL-X conditioning projection ----
        smplx_raw_dim = 76
        self.smplx_code_proj = nn.Linear(smplx_raw_dim, 256)

        # ---- Deformation ----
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

        # ---- Stage 0 direct per-Gaussian parameters ----
        if self.stage == 0:
            N_gs = int(uv_valid.sum().item())
            K_sh = (self.sh_degree + 1) ** 2
            self.direct_log_opacity = nn.Parameter(torch.full((N_gs,), -4.0))
            self.direct_log_scale   = nn.Parameter(torch.full((N_gs, 3), -4.0))
            self.direct_rotations   = nn.Parameter(torch.zeros(N_gs, 4))
            self.direct_rotations.data[:, 0] = 1.0
            self.direct_sh          = nn.Parameter(torch.zeros(N_gs, K_sh, 3))

        # ---- Losses ----
        lw = cfg.training.loss_weights
        self.render_loss   = RenderLoss(lpips_weight=lw.perceptual)
        self.temporal_loss = TemporalLoss()
        self.topology_loss = TopologyLoss()
        self.loss_weights  = lw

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

        # ---- Residual Gaussian head (v7 addition) ----
        if self.residual_on:
            self.residual_head = ResidualGaussianHead(
                feature_dim=self.feature_dim,
                num_residual=self.num_residual,
                sh_degree=self.sh_degree,
                num_layers=self.res_num_layers,
                num_heads=self.res_num_heads,
                spatial_downsample=self.res_spatial_ds,
            )
            # Initialise anchors from the valid UV region so residuals start
            # attached to the body surface (zero offset → at anchor).
            self.residual_head.init_anchors_from_mask(self.uv_valid_mask)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        images     = batch['images']
        masks      = batch['masks']
        Ks         = batch['Ks']
        c2w_mats   = batch['viewmats']
        smplx_params = batch['smplx_params']

        B, N_view, T, _, H, W = images.shape
        device = images.device

        c2w_opencv = c2w_mats.clone()
        c2w_opencv[..., :3, 1:3] *= -1
        w2c_mats = c2w_to_w2c(c2w_opencv.view(B * N_view, 4, 4)).view(B, N_view, 4, 4)

        # ---- Build canonical Gaussians ----
        if self.stage == 0:
            mesh_pos = self.uv_xyz_lut[self.uv_valid_mask].to(device)
            opacities = torch.sigmoid(self.direct_log_opacity).unsqueeze(0).expand(B, -1).unsqueeze(-1)
            scales    = (F.softplus(self.direct_log_scale) + 1e-6).unsqueeze(0).expand(B, -1, -1)
            rotations = F.normalize(self.direct_rotations, dim=-1).unsqueeze(0).expand(B, -1, -1)
            sh_coeffs = self.direct_sh.unsqueeze(0).expand(B, -1, -1, -1)
            canonical_gaussians = GaussianParams(
                means    = mesh_pos.unsqueeze(0).expand(B, -1, -1),
                scales   = scales,
                rotations= rotations,
                opacities= opacities,
                sh_coeffs= sh_coeffs,
            )
            residual_confidences = None
            residual_lbs_weights = None
        else:
            precomputed = batch.get('precomputed_F_uv_frames', None)
            if precomputed is not None:
                F_uv_frames = [precomputed[t].to(device) for t in range(T)]
            else:
                tpose_uvxyz_b = self.uv_xyz_lut[self.uv_valid_mask].unsqueeze(0).expand(B, -1, -1)
                F_uv_frames = []
                for t_enc in range(T):
                    smplx_t_enc = _slice_smplx_t(smplx_params, t=t_enc)
                    lbs_w_enc, jt_enc = self.smplx_utils.compute_lbs(
                        smplx_t_enc, self.uv_valid_mask, device
                    )
                    posed_uvxyz_t = _apply_lbs_positions(
                        tpose_uvxyz_b, lbs_w_enc, jt_enc, device
                    )
                    F_uv_t = self.encoder(
                        images[:, :, t_enc],
                        posed_uvxyz_t,
                        Ks,
                        w2c_mats,
                        self.uv_valid_mask,
                        self.uv_resolution,
                    )
                    F_uv_frames.append(F_uv_t)

            if batch.get('_encoder_only', False):
                return {'F_uv_frames': torch.stack(F_uv_frames, dim=1)}

            if self.temporal_on and T > 1 and hasattr(self, 'temporal_module'):
                F_uv = self.temporal_module(torch.stack(F_uv_frames, dim=1))
            else:
                F_uv = F_uv_frames[0]

            smplx_code = self._build_smplx_code(smplx_params, t=0, device=device)
            identity_code = self._build_identity_code(batch, device)
            persistent_gaussians = self.gaussian_decoder(
                F_uv,
                self.uv_xyz_lut,
                self.uv_normal_lut,
                self.uv_valid_mask,
                smplx_code,
                identity_code=identity_code,
            )

            # ---- v8 P0: UV Gaussian Dropout ----
            # Randomly mask persistent opacity to create "holes" that
            # residuals must fill.  Only active during training.
            if self.training and self.uv_dropout_rate > 0:
                N_p = persistent_gaussians.opacities.shape[1]
                keep = (torch.rand(B, N_p, 1, device=device)
                        > self.uv_dropout_rate).float()
                persistent_gaussians.opacities = (
                    persistent_gaussians.opacities * keep
                )

            # ---- v8 P0/P1: Residual Gaussian refinement ----
            residual_confidences = None
            residual_lbs_weights = None
            if self.residual_on:
                # P1: Compute UV-space temporal-feature-change gate.
                # Where per-frame and temporally-fused features differ,
                # the persistent branch is unreliable → open the gate.
                temporal_gate = None
                if self.temporal_gate_on and T > 1 and self.training:
                    # F_uv_frames[0] is the first-frame encoder feature
                    # (no temporal fusion).  F_uv is post-temporal-fusion.
                    F_ref = F_uv_frames[0]  # (B, D, H, W)
                    # Temporal change map in UV space
                    t_diff = (F_uv - F_ref).abs().mean(dim=1, keepdim=True)  # (B, 1, H, W)
                    # Normalise to [0,1] with a soft threshold
                    t_gate = (t_diff / (t_diff.std() + 1e-6)).sigmoid()  # (B, 1, H, W)
                    # Downsample to match residual head's internal resolution
                    if self.res_spatial_ds > 1:
                        t_gate = F.avg_pool2d(
                            t_gate, self.res_spatial_ds,
                            stride=self.res_spatial_ds,
                        )  # (B, 1, H//k, W//k)
                    temporal_gate = t_gate  # stored for per-query sampling

                wm = self.full_weight_map  # (H, W, J)
                res_gaussians, conf, res_lbs = self.residual_head(
                    uv_features=F_uv,         # (B, D, H, W)
                    uv_xyz_lut=self.uv_xyz_lut,
                    uv_normal_lut=self.uv_normal_lut,
                    weight_map=wm,
                )
                residual_lbs_weights = res_lbs  # (B, N_res, J) or None

                # P1: Gate residual confidences by temporal error.
                # Sample the temporal gate at each residual's predicted UV position.
                if temporal_gate is not None and conf is not None:
                    uv_pos = res_gaussians.uv_positions  # (B, N_res, 2) in [0,1]
                    grid_t = uv_pos * 2.0 - 1.0           # → [-1, 1]
                    grid_t = grid_t.view(B, self.num_residual, 1, 2)
                    gate_sampled = F.grid_sample(
                        temporal_gate, grid_t,
                        mode='bilinear', padding_mode='border',
                        align_corners=True,
                    )  # (B, 1, N_res, 1)
                    gate_sampled = gate_sampled.squeeze(-1).permute(0, 2, 1)  # (B, N_res, 1)
                    # Gate: only activate residuals in temporally unstable regions
                    residual_confidences = conf * gate_sampled
                else:
                    residual_confidences = conf

                # Merge persistent + residual
                canonical_gaussians = _merge_gaussians(
                    persistent_gaussians, res_gaussians,
                    residual_rigidity=None,  # residuals default to flexible (0)
                )
            else:
                canonical_gaussians = persistent_gaussians

        # ---- Extract per-Gaussian UV features (avoids zero-tensor padding in deformation) ----
        if self.stage != 0 and hasattr(canonical_gaussians, 'uv_positions') and canonical_gaussians.uv_positions is not None:
            uv_pos = canonical_gaussians.uv_positions  # (B, N_gs, 2) in [0,1]
            grid = uv_pos * 2.0 - 1.0                   # → [-1, 1]
            grid = grid.view(B, -1, 1, 2)               # (B, N_gs, 1, 2)
            uv_feat = F.grid_sample(
                F_uv, grid, mode='bilinear', padding_mode='border', align_corners=True,
            )  # (B, D, N_gs, 1)
            uv_feat = uv_feat.squeeze(-1).permute(0, 2, 1)  # (B, N_gs, D)
        else:
            uv_feat = None

        # Free encoder frame features before rendering (saves ~2 GB peak memory).
        # Only during training — export mode needs them at line 657.
        if self.stage != 0 and not batch.get('_export_uv_frames', False):
            del F_uv_frames
            torch.cuda.empty_cache()

        # ---- Render per frame × view (RGB + depth + normal) ----
        rendered_frames = []
        rendered_masks  = []
        depth_frames    = []
        normal_frames   = []
        posed_means_list = []
        nonrigid_deltas  = []   # v9: collect per-frame non-rigid residuals

        for t in range(T):
            smplx_t = _slice_smplx_t(smplx_params, t)
            smplx_tm1 = _slice_smplx_t(smplx_params, max(t - 1, 0)) if t > 0 else None
            smplx_tm2 = _slice_smplx_t(smplx_params, max(t - 2, 0)) if t > 1 else None

            # Persistent LBS weights — only for persistent Gaussian count
            lbs_persistent, joint_transforms = self.smplx_utils.compute_lbs(
                smplx_t, self.uv_valid_mask, device
            )

            # Merge LBS weights if residuals active
            if self.residual_on and residual_lbs_weights is not None:
                res_lbs = residual_lbs_weights.to(device)  # (B, N_res, J)
                lbs_merged = torch.cat([lbs_persistent, res_lbs], dim=1)  # (B, N_gs_total, J)
            else:
                lbs_merged = lbs_persistent

            posed, nr_residuals = self.deformation(
                canonical_gaussians, smplx_t,
                lbs_merged, joint_transforms,
                smplx_params_t_minus1=smplx_tm1,
                smplx_params_t_minus2=smplx_tm2,
                uv_features=uv_feat,
                return_residuals=True,
            )
            posed_means_list.append(posed.means)
            if nr_residuals is not None:
                nonrigid_deltas.append(nr_residuals['delta_mu'])  # (B, N_gs, 3)

            # Sanitize NaN/Inf Gaussians before rendering to keep backward clean
            posed = _sanitize_gaussians(posed, label=f"frame_{t}")

            # Multi-view batch render
            bg = None if self.stage == 0 else torch.ones(3, device=device, dtype=torch.float32)
            rgb_mv, alpha_mv, depth_mv = render_gaussians_multi_view(
                gaussians=posed,
                viewmats=w2c_mats[:, :N_view],
                Ks=Ks[:, :N_view],
                height=H, width=W,
                sh_degree=self.sh_degree,
                background=bg,
                return_depth=True,
            )
            normal_mv = render_normal_map_multi_view(
                gaussians=posed,
                viewmats=w2c_mats[:, :N_view],
                Ks=Ks[:, :N_view],
                height=H, width=W,
            )
            rendered_frames.append(rgb_mv.unsqueeze(0))
            rendered_masks.append(alpha_mv.unsqueeze(0))
            depth_frames.append(depth_mv.unsqueeze(0))
            normal_frames.append(normal_mv.unsqueeze(0))

        rendered       = torch.stack(rendered_frames, dim=2)  # (1, V, T, 3, H, W)
        rendered_m     = torch.stack(rendered_masks,  dim=2)  # (1, V, T, 1, H, W)
        rendered_depth = torch.stack(depth_frames,    dim=2)  # (1, V, T, 1, H, W)
        rendered_norm  = torch.stack(normal_frames,   dim=2)  # (1, V, T, 3, H, W)

        if B > 1:
            rendered       = rendered.expand(B, -1, -1, -1, -1, -1)
            rendered_m     = rendered_m.expand(B, -1, -1, -1, -1, -1)
            rendered_depth = rendered_depth.expand(B, -1, -1, -1, -1, -1)
            rendered_norm  = rendered_norm.expand(B, -1, -1, -1, -1, -1)

        delta_mu = None
        if len(posed_means_list) >= 2:
            delta_mu = torch.stack([
                posed_means_list[t] - posed_means_list[t - 1]
                for t in range(1, len(posed_means_list))
            ], dim=1)

        out = {
            'rendered':        rendered,
            'rendered_mask':   rendered_m,
            'rendered_depth':  rendered_depth,
            'rendered_normal': rendered_norm,
            'canonical_gaussians': canonical_gaussians,
            'delta_mu':        delta_mu,
        }
        if self.stage != 0:
            out['F_uv'] = F_uv
        if self.residual_on and residual_confidences is not None:
            out['residual_confidences'] = residual_confidences
        if batch.get('_export_uv_frames', False):
            out['F_uv_frames'] = torch.stack(F_uv_frames, dim=1)
        # v9: expose non-rigid residuals for regularisation loss
        if nonrigid_deltas:
            out['nonrigid_delta_mu'] = torch.stack(nonrigid_deltas, dim=1)  # (B, T, N_gs, 3)
        return out

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        out = self(batch)
        losses = self._compute_losses(out, batch)
        total  = sum(
            float(getattr(self.loss_weights, k, 1.0)) * v
            for k, v in losses.items()
        )

        self.log('train/loss', total, prog_bar=True, on_step=True)
        for k, v in losses.items():
            self.log(f'train/{k}', v, on_step=True)

        if batch_idx % 50 == 0:
            psnr = _compute_psnr(out['rendered'], batch['images'])
            self.log('train/psnr', psnr, prog_bar=True, on_step=True)

        return total

    def validation_step(self, batch: Dict[str, Any], batch_idx: int):
        with torch.no_grad():
            out = self(batch)
        losses = self._compute_losses(out, batch)
        total = sum(float(getattr(self.loss_weights, k, 1.0)) * v for k, v in losses.items())
        psnr = _compute_psnr(out['rendered'], batch['images'])
        self.log('val/loss', total, prog_bar=True)
        self.log('val/psnr', psnr, prog_bar=True)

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
    # Losses
    # ------------------------------------------------------------------

    def _compute_losses(
        self,
        out: Dict[str, Any],
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        pred      = out['rendered']
        gt_images = batch['images']
        gt_masks  = batch['masks']
        losses = {}

        fg_mask = (gt_masks > 0.5)

        if self.stage == 0:
            fg = fg_mask.expand_as(pred)
            losses['render'] = F.l1_loss(pred[fg], gt_images[fg]) if fg.any() else pred.sum() * 0.0
        else:
            pred_mask = out['rendered_mask']
            fg = fg_mask.expand_as(pred)
            losses['render'] = F.l1_loss(pred[fg], gt_images[fg]) if fg.any() else pred.sum() * 0.0
            losses['mask'] = F.binary_cross_entropy(
                pred_mask.clamp(1e-6, 1 - 1e-6), gt_masks.float()
            )

        # ---- Depth loss ----
        gt_depths = batch.get('depths')
        if gt_depths is not None and 'rendered_depth' in out:
            pred_depth = out['rendered_depth']
            depth_fg = fg_mask & (gt_depths > 0)
            if depth_fg.any():
                losses['depth'] = F.l1_loss(pred_depth[depth_fg], gt_depths[depth_fg])
            else:
                losses['depth'] = pred_depth.sum() * 0.0

        # ---- Normal loss ----
        gt_normals = batch.get('normals')
        if gt_normals is not None and 'rendered_normal' in out:
            pred_norm = out['rendered_normal']
            norm_fg = fg_mask.expand_as(pred_norm) & (gt_normals.abs().sum(dim=2, keepdim=True) > 0.01)
            if norm_fg.any():
                losses['normal'] = F.l1_loss(pred_norm[norm_fg], gt_normals[norm_fg])
            else:
                losses['normal'] = pred_norm.sum() * 0.0

        # ---- v8 P2: Pose-Conditioned Δ-Loss (frame-difference) ----
        # Depth delta: constrains dynamic branch by penalising depth
        # changes that deviate from GT depth changes between frames.
        gt_depths = batch.get('depths')
        if (gt_depths is not None and 'rendered_depth' in out
                and self.delta_loss_weight > 0):
            pred_depth = out['rendered_depth']  # (B, V, T, 1, H, W)
            T_d = pred_depth.shape[2]
            if T_d > 1:
                pred_d = pred_depth[:, :, 1:] - pred_depth[:, :, :-1]
                gt_d   = gt_depths[:, :, 1:] - gt_depths[:, :, :-1]
                # Valid where both frames have foreground + GT depth
                dfg = (fg_mask[:, :, 1:] & fg_mask[:, :, :-1]
                       & (gt_depths[:, :, 1:] > 0) & (gt_depths[:, :, :-1] > 0))
                if dfg.any():
                    losses['depth_delta'] = (
                        F.l1_loss(pred_d[dfg], gt_d[dfg])
                        * self.delta_loss_weight
                    )

        # Normal delta: same idea for surface orientation changes.
        gt_normals = batch.get('normals')
        if (gt_normals is not None and 'rendered_normal' in out
                and self.delta_loss_weight > 0):
            pred_norm = out['rendered_normal']  # (B, V, T, 3, H, W)
            T_n = pred_norm.shape[2]
            if T_n > 1:
                pred_n = pred_norm[:, :, 1:] - pred_norm[:, :, :-1]
                gt_n   = gt_normals[:, :, 1:] - gt_normals[:, :, :-1]
                nfg = (fg_mask[:, :, 1:] & fg_mask[:, :, :-1]
                       & (gt_normals[:, :, 1:].abs().sum(dim=3, keepdim=True) > 0.01)
                       & (gt_normals[:, :, :-1].abs().sum(dim=3, keepdim=True) > 0.01))
                if nfg.any():
                    losses['normal_delta'] = (
                        F.l1_loss(pred_n[nfg], gt_n[nfg])
                        * self.delta_loss_weight
                    )

        # ---- Topology / canonical offset ----
        losses['topology'] = self.topology_loss(
            out['canonical_gaussians'], self.uv_valid_mask, self.uv_resolution
        )
        canon = out['canonical_gaussians']

        # v9: Body-part-weighted canonical offset loss.
        # Persistent-only offset: only the first N_gs_p part of the merged set
        N_persistent = int(self.uv_valid_mask.sum().item())
        mesh_pos = self.uv_xyz_lut[self.uv_valid_mask].unsqueeze(0)
        persistent_means = canon.means[:, :N_persistent, :]  # (B, N_persistent, 3)
        offset_sq = ((persistent_means - mesh_pos.to(persistent_means.device)) ** 2).mean(dim=-1)

        # Look up body-part weights for each persistent Gaussian
        if self.body_part_canonical_weight and hasattr(self, 'body_part_weight_map'):
            bp_weights = self.body_part_weight_map[self.uv_valid_mask].to(offset_sq.device)  # (N_p,)
            bp_weights = bp_weights.unsqueeze(0)  # (1, N_p)
            if canon.rigidity_score is not None and self.stage != 0:
                rig = canon.rigidity_score[:, :N_persistent].squeeze(-1)
                weighted_offset = (bp_weights * rig * offset_sq).mean() + 0.01 * rig.mean()
            else:
                weighted_offset = (bp_weights * offset_sq).mean()
            losses['canonical_offset'] = weighted_offset
        else:
            if canon.rigidity_score is not None and self.stage != 0:
                rig = canon.rigidity_score[:, :N_persistent].squeeze(-1)
                losses['canonical_offset'] = (rig * offset_sq).mean() + 0.01 * rig.mean()
            else:
                losses['canonical_offset'] = offset_sq.mean()

        # ---- v9: Non-rigid residual regularization ----
        if out.get('nonrigid_delta_mu') is not None and self.deform_on:
            nr_delta = out['nonrigid_delta_mu']  # (B, T, N_gs, 3)
            # L2 penalty on residual magnitude (mean over batch, time, Gaussians)
            losses['nonrigid_reg'] = nr_delta.norm(dim=-1).square().mean()

        # ---- Temporal losses ----
        if out.get('delta_mu') is not None and self.deform_on:
            temporal_losses = self.temporal_loss(delta_mu=out['delta_mu'])
            for k, v in temporal_losses.items():
                losses[k] = v

        # ---- Semantic losses (persistent Gaussians only) ----
        if (self.semantic_loss is not None
                and canon.semantic_logits is not None
                and canon.rigidity_score is not None):
            sem_persistent = canon.semantic_logits[:, :N_persistent, :]
            rig_persistent = canon.rigidity_score[:, :N_persistent]
            sem_losses = self.semantic_loss(
                sem_persistent, rig_persistent,
                self.uv_valid_mask, self.uv_resolution,
            )
            for k, v in sem_losses.items():
                losses[k] = v

        # ---- v7: Residual confidence sparsity ----
        if self.residual_on and 'residual_confidences' in out:
            conf = out['residual_confidences']  # (B, N_res, 1)
            losses['residual_sparsity'] = self.confidence_sparsity_weight * conf.mean()

        return losses

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_smplx_code(
        self,
        smplx_params: Dict[str, torch.Tensor],
        t: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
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
        code = torch.cat(parts, dim=-1)
        if code.shape[-1] < 76:
            code = F.pad(code, (0, 76 - code.shape[-1]))
        else:
            code = code[..., :76]
        return self.smplx_code_proj(code.float())

    def _build_identity_code(
        self,
        batch: Dict[str, Any],
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if self.identity_adapter is None:
            return None
        identity_idx = batch.get('identity_idx', None)
        if identity_idx is None:
            return None
        return self.identity_adapter.embedding(identity_idx.to(device))

    def freeze_motion(self):
        """Freeze motion-related modules for identity-adaptive finetune."""
        if hasattr(self, 'encoder'):
            for p in self.encoder.parameters():
                p.requires_grad = False
        if hasattr(self, 'temporal_module'):
            for p in self.temporal_module.parameters():
                p.requires_grad = False
        if hasattr(self, 'deformation'):
            for p in self.deformation.parameters():
                p.requires_grad = False
        if hasattr(self, 'smplx_code_proj'):
            for p in self.smplx_code_proj.parameters():
                p.requires_grad = False

    def unfreeze_motion(self):
        """Unfreeze motion-related modules."""
        for m in ['encoder', 'temporal_module', 'deformation', 'smplx_code_proj']:
            if hasattr(self, m):
                for p in getattr(self, m).parameters():
                    p.requires_grad = True

    @property
    def num_parameters_m(self) -> float:
        """Return parameter count in millions."""
        return sum(p.numel() for p in self.parameters()) / 1e6
