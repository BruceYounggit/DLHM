"""
Module 4: 4D dynamic deformation.

Deformation = rigid LBS + non-rigid residual:

  1. Rigid: SMPL-X LBS transforms canonical Gaussians to posed space → G_rigid_t.
     Skinning weights are bilinearly interpolated from SMPL-X vertex weights via UV.

  2. Non-rigid (DynamicDeformNet): 6-layer MLP predicts per-Gaussian residuals
     Δμ, Δq, Δs from [rigid_pos, θ_t, velocity, acceleration, ζ_t, uv_feature].
     Residuals are clamped to ±max_offset_cm and ±max_scale_delta.

Stage 0 (deformation.enabled=False): only LBS rigid deformation is applied.
"""

from __future__ import annotations
from typing import Optional, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from .gaussian_decoder import GaussianParams


class DeformationModule(nn.Module):
    """
    Args:
        cfg:                deformation sub-config (model.deformation section)
        feature_dim:        Gaussian UV feature dimension (used in DynamicDeformNet)
        smplx_pose_dim:     dimension of SMPL-X pose vector
        dynamic_latent_dim: dimension of ζ_t from temporal module
    """

    def __init__(
        self,
        cfg: DictConfig,
        feature_dim: int = 1024,
        smplx_pose_dim: int = 69,
        dynamic_latent_dim: int = 256,
    ):
        super().__init__()
        self.cfg = cfg
        self.enabled = getattr(cfg, 'enabled', False)
        self.use_velocity = getattr(cfg, 'use_velocity', True)
        self.use_acceleration = getattr(cfg, 'use_acceleration', True)
        self.max_offset = getattr(cfg, 'max_offset_cm', 2.0) / 100.0
        self.max_scale_delta = getattr(cfg, 'max_scale_delta', 0.2)

        if self.enabled:
            pose_feat_dim = smplx_pose_dim
            if self.use_velocity:
                pose_feat_dim += smplx_pose_dim
            if self.use_acceleration:
                pose_feat_dim += smplx_pose_dim
            in_dim = 3 + pose_feat_dim + dynamic_latent_dim + feature_dim
            self.deform_net = DynamicDeformNet(
                in_dim=in_dim,
                hidden_dim=getattr(cfg, 'hidden_dim', 256),
                num_layers=getattr(cfg, 'num_layers', 5),
                zeta_dim=dynamic_latent_dim,
                uv_dim=feature_dim,
            )

    # ------------------------------------------------------------------

    def forward(
        self,
        canonical: GaussianParams,
        smplx_params_t: Dict[str, torch.Tensor],
        lbs_weights: torch.Tensor,
        joint_transforms: torch.Tensor,
        smplx_params_t_minus1: Optional[Dict[str, torch.Tensor]] = None,
        smplx_params_t_minus2: Optional[Dict[str, torch.Tensor]] = None,
        dynamic_latent: Optional[torch.Tensor] = None,
        uv_features: Optional[torch.Tensor] = None,
        return_residuals: bool = False,
    ):
        """
        Args:
            canonical:           canonical GaussianParams (B, N_gs, ...)
            smplx_params_t:      dict with pose tensors for current frame t
            lbs_weights:         (B, N_gs, J) skinning weights per Gaussian
            joint_transforms:    (B, J, 4, 4) world-space joint transform matrices
            smplx_params_t_minus1: SMPL-X params for frame t-1 (or None)
            smplx_params_t_minus2: SMPL-X params for frame t-2 (or None)
            dynamic_latent:      (B, dynamic_latent_dim) per-frame ζ_t (or None)
            uv_features:         (B, N_gs, D) UV feature per Gaussian (or None)
            return_residuals:    if True, also return dict with delta_mu/q/s

        Returns:
            if return_residuals=False: deformed GaussianParams
            if return_residuals=True:  (deformed GaussianParams, residuals_dict)
               residuals_dict has keys: delta_mu (B,N_gs,3), delta_q (B,N_gs,4),
               delta_s (B,N_gs,3), or None if deformation is disabled.
        """
        # --- Step 1: rigid LBS deformation ---
        posed = self._apply_lbs(canonical, lbs_weights, joint_transforms)

        if not self.enabled:
            if return_residuals:
                return posed, None
            return posed

        # --- Step 2: non-rigid residuals from DynamicDeformNet ---
        return self._apply_nonrigid(
            posed, canonical,
            smplx_params_t, smplx_params_t_minus1, smplx_params_t_minus2,
            dynamic_latent, uv_features,
            return_residuals=return_residuals,
        )

    def _apply_lbs(
        self,
        canonical: GaussianParams,
        lbs_weights: torch.Tensor,
        joint_transforms: torch.Tensor,
    ) -> GaussianParams:
        """
        Linear blend skinning for Gaussian positions and rotations.

        joint_transforms: (B, J, 4, 4)  relative-to-rest world transforms
        lbs_weights:      (B, N_gs, J)
        canonical.means:  (B, N_gs, 3)
        canonical.rotations: (B, N_gs, 4) quaternions

        Chunked over N_gs to avoid (B, N_gs, J, 4, 4) intermediates that
        cause OOM with large Gaussian counts (~100K+).
        """
        B, N_gs, J = lbs_weights.shape
        device = canonical.means.device
        lbs_weights      = lbs_weights.to(device)
        joint_transforms = joint_transforms.to(device)

        CHUNK = 16384
        posed_means     = torch.empty(B, N_gs, 3, device=device, dtype=canonical.means.dtype)
        posed_rotations = torch.empty(B, N_gs, 4, device=device, dtype=canonical.rotations.dtype)

        for start in range(0, N_gs, CHUNK):
            end = min(start + CHUNK, N_gs)
            w_chunk   = lbs_weights[:, start:end, :]         # (B, chunk, J)
            means_chunk = canonical.means[:, start:end, :]   # (B, chunk, 3)
            rots_chunk  = canonical.rotations[:, start:end, :]  # (B, chunk, 4)

            # Blend: (B, chunk, J, 1, 1) × (B, 1, J, 4, 4) → sum over J → (B, chunk, 4, 4)
            T = (w_chunk.unsqueeze(-1).unsqueeze(-1) * joint_transforms.unsqueeze(1)).sum(dim=2)

            ones = torch.ones(B, end - start, 1, device=device)
            means_h = torch.cat([means_chunk, ones], dim=-1).unsqueeze(-1)
            posed_means[:, start:end, :] = (T @ means_h).squeeze(-1)[..., :3]

            R = T[..., :3, :3]
            posed_rotations[:, start:end, :] = _rotate_quaternion_by_matrix(rots_chunk, R)

        return GaussianParams(
            means=posed_means,
            scales=canonical.scales,
            rotations=posed_rotations,
            opacities=canonical.opacities,
            sh_coeffs=canonical.sh_coeffs,
            uv_positions=canonical.uv_positions,
        )

    def _apply_nonrigid(
        self,
        posed: GaussianParams,
        canonical: GaussianParams,
        theta_t, theta_tm1, theta_tm2,
        zeta_t, uv_feat,
        return_residuals: bool = False,
    ):
        """Apply DynamicDeformNet residuals on top of LBS result (chunked over N_gs).

        Returns:
            if return_residuals=False: GaussianParams (posed + residuals)
            if return_residuals=True:  (GaussianParams, dict with delta_mu/q/s)
        """
        B, N_gs = posed.means.shape[:2]
        device = posed.means.device
        dtype  = posed.means.dtype

        # Build pose vector (shared across all Gaussians)
        pose_vec = _flatten_smplx_params(theta_t)                  # (B, pose_dim)

        velocity = torch.zeros_like(pose_vec)
        accel    = torch.zeros_like(pose_vec)
        if theta_tm1 is not None and self.use_velocity:
            velocity = pose_vec - _flatten_smplx_params(theta_tm1)
        if theta_tm2 is not None and self.use_acceleration:
            prev_vel = _flatten_smplx_params(theta_tm1) - _flatten_smplx_params(theta_tm2)
            accel = velocity - prev_vel

        # Prepare per-Gaussian-independent inputs (compact, expanded via view at cat time)
        pose_b = pose_vec.unsqueeze(1)      # (B, 1, pose_dim)
        vel_b  = velocity.unsqueeze(1)
        acc_b  = accel.unsqueeze(1)

        # Padding for missing features — use (B, 1, D) expand to avoid materialising
        if zeta_t is not None:
            zeta_b = zeta_t.unsqueeze(1)    # (B, 1, zeta_dim)
        else:
            zeta_b = torch.zeros(B, 1, self.deform_net._zeta_dim, device=device, dtype=dtype)
        if uv_feat is not None:
            uv_b = uv_feat                  # (B, N_gs, uv_dim) — chunked below
            uv_dim = uv_feat.shape[-1]
            has_uv = True
        else:
            uv_b = torch.zeros(B, 1, self.deform_net._uv_dim, device=device, dtype=dtype)
            uv_dim = self.deform_net._uv_dim
            has_uv = False

        CHUNK = 16384
        delta_mu_chunks = []
        delta_q_chunks  = []
        delta_s_chunks  = []

        for start in range(0, N_gs, CHUNK):
            end = min(start + CHUNK, N_gs)
            c = end - start

            # Build parts for this chunk (expand shared tensors to chunk size)
            parts = [
                posed.means[:, start:end, :],                     # (B, c, 3)
                pose_b.expand(-1, c, -1),                         # (B, c, pose_dim)
                vel_b.expand(-1, c, -1),
                acc_b.expand(-1, c, -1),
                zeta_b.expand(-1, c, -1),                         # (B, c, zeta_dim)
            ]
            if has_uv:
                parts.append(uv_b[:, start:end, :])               # (B, c, uv_dim)
            else:
                parts.append(uv_b.expand(-1, c, -1))

            x = torch.cat(parts, dim=-1)                           # (B, c, in_dim)
            d_mu, d_q, d_s = self.deform_net(x)

            delta_mu_chunks.append(d_mu)
            delta_q_chunks.append(d_q)
            delta_s_chunks.append(d_s)

        delta_mu = torch.cat(delta_mu_chunks, dim=1)              # (B, N_gs, 3)
        delta_q  = torch.cat(delta_q_chunks,  dim=1)              # (B, N_gs, 4)
        delta_s  = torch.cat(delta_s_chunks,  dim=1)              # (B, N_gs, 3)

        delta_mu = delta_mu.clamp(-self.max_offset, self.max_offset)
        delta_s  = delta_s.clamp(-self.max_scale_delta, self.max_scale_delta)

        new_means = posed.means + delta_mu
        new_rotations = _quaternion_multiply(posed.rotations, delta_q)
        new_scales = posed.scales + delta_s

        result = GaussianParams(
            means=new_means,
            scales=new_scales,
            rotations=new_rotations,
            opacities=posed.opacities,
            sh_coeffs=posed.sh_coeffs,
            uv_positions=posed.uv_positions,
        )

        if return_residuals:
            residuals = {
                'delta_mu': delta_mu,       # (B, N_gs, 3)
                'delta_q':  delta_q,         # (B, N_gs, 4)
                'delta_s':  delta_s,         # (B, N_gs, 3)
            }
            return result, residuals
        return result


class DynamicDeformNet(nn.Module):
    """Configurable MLP for non-rigid per-Gaussian deformation residuals."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, num_layers: int = 5,
                 zeta_dim: int = 256, uv_dim: int = 1024):
        super().__init__()
        self._zeta_dim = zeta_dim
        self._uv_dim   = uv_dim
        layers = []
        cur_dim = in_dim
        for i in range(num_layers):
            # Gradual bottleneck: first half keeps hidden_dim, second half halves each step
            out_dim = hidden_dim
            if i >= num_layers // 2:
                out_dim = max(hidden_dim // (2 ** (i - num_layers // 2 + 1)), 32)
            layers += [nn.Linear(cur_dim, out_dim), nn.SiLU()]
            cur_dim = out_dim
        self.backbone = nn.Sequential(*layers)
        last_dim = cur_dim
        self.head_mu  = nn.Linear(last_dim, 3)
        self.head_q   = nn.Linear(last_dim, 4)
        self.head_s   = nn.Linear(last_dim, 3)

        # Zero-init output heads → identity deformation at step 0:
        #   delta_mu=0       (no displacement from LBS)
        #   delta_q=identity (no rotation change)
        #   delta_s=0        (no scale change)
        # Without this, random initial deformation severely distorts step-0 renders.
        for head in [self.head_mu, self.head_q, self.head_s]:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.constant_(self.head_q.bias[0], 1.0)  # w=1 → identity quaternion

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, N_gs, in_dim)
        Returns:
            delta_mu:       (B, N_gs, 3)
            delta_rotation: (B, N_gs, 4) unit quaternion increment
            delta_scale:    (B, N_gs, 3)
        """
        feat = self.backbone(x)

        delta_mu = self.head_mu(feat)
        delta_q  = self.head_q(feat)
        # Stable normalize: clamp norm to prevent NaN from near-zero quaternion
        q_norm = delta_q.norm(dim=-1, keepdim=True).clamp(min=1e-10)
        delta_q  = delta_q / q_norm
        delta_s  = self.head_s(feat)

        # Safety clamp: prevent NaN/Inf from propagating to rendering
        delta_mu = torch.nan_to_num(delta_mu, nan=0.0, posinf=0.0, neginf=0.0)
        delta_q  = torch.nan_to_num(delta_q, nan=0.0, posinf=0.0, neginf=0.0)
        delta_s  = torch.nan_to_num(delta_s, nan=0.0, posinf=0.0, neginf=0.0)
        # Restore identity quaternion for NaN'd entries
        nan_mask_q = delta_q.norm(dim=-1, keepdim=True) < 1e-8
        if nan_mask_q.any():
            delta_q = torch.where(nan_mask_q.expand_as(delta_q),
                                  torch.tensor([1.0, 0.0, 0.0, 0.0], device=delta_q.device, dtype=delta_q.dtype).view(1, 1, 4),
                                  delta_q)

        return delta_mu, delta_q, delta_s


# ---- Quaternion helpers -----------------------------------------------

def _quaternion_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product of two quaternion tensors (..., 4) in (w, x, y, z) format.

    Clamps inputs to prevent Inf/NaN propagation from upstream numerical issues.
    """
    q1 = torch.clamp(q1, min=-1e6, max=1e6)
    q2 = torch.clamp(q2, min=-1e6, max=1e6)
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dim=-1)


def _rotate_quaternion_by_matrix(q: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """Apply rotation matrix R (B, N, 3, 3) to quaternions (B, N, 4)."""
    B, N, _, _ = R.shape
    q_R = _matrix_to_quaternion(R.view(B * N, 3, 3)).view(B, N, 4)
    result = _quaternion_multiply(q_R, q)
    # Stable normalize: clamp norm to prevent NaN from near-zero quaternion
    q_norm = result.norm(dim=-1, keepdim=True).clamp(min=1e-10)
    return result / q_norm


def _matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrix (N, 3, 3) to quaternion (N, 4) [w,x,y,z].

    Robust 4-branch implementation that handles all rotation angles,
    including 180° rotations (trace ≈ -1) where the simple trace formula
    degenerates and produces Inf/NaN from division by near-zero.
    """
    N = R.shape[0]
    m = R
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = torch.zeros(N, 4, device=R.device, dtype=R.dtype)

    # Branch on which diagonal element is largest to avoid division by zero.
    # trace > 0: largest component is w
    # m[0,0] > m[1,1] and m[0,0] > m[2,2]: largest is x
    # m[1,1] >= m[0,0] and m[1,1] >= m[2,2]: largest is y (but use m[1,1] > m[2,2])
    # else: largest is z

    mask_w = trace > 0.0
    if mask_w.any():
        s = torch.sqrt(trace[mask_w] + 1.0).clamp(min=1e-10) * 2.0
        q[mask_w, 0] = 0.25 * s
        q[mask_w, 1] = (m[mask_w, 2, 1] - m[mask_w, 1, 2]) / s
        q[mask_w, 2] = (m[mask_w, 0, 2] - m[mask_w, 2, 0]) / s
        q[mask_w, 3] = (m[mask_w, 1, 0] - m[mask_w, 0, 1]) / s

    # x is largest diagonal element
    mask_x = ~mask_w & (m[:, 0, 0] > m[:, 1, 1]) & (m[:, 0, 0] > m[:, 2, 2])
    if mask_x.any():
        s = torch.sqrt(m[mask_x, 0, 0] - m[mask_x, 1, 1] - m[mask_x, 2, 2] + 1.0).clamp(min=1e-10) * 2.0
        q[mask_x, 0] = (m[mask_x, 2, 1] - m[mask_x, 1, 2]) / s
        q[mask_x, 1] = 0.25 * s
        q[mask_x, 2] = (m[mask_x, 0, 1] + m[mask_x, 1, 0]) / s
        q[mask_x, 3] = (m[mask_x, 0, 2] + m[mask_x, 2, 0]) / s

    # y is largest diagonal element
    mask_y = ~mask_w & ~mask_x & (m[:, 1, 1] > m[:, 2, 2])
    if mask_y.any():
        s = torch.sqrt(m[mask_y, 1, 1] - m[mask_y, 0, 0] - m[mask_y, 2, 2] + 1.0).clamp(min=1e-10) * 2.0
        q[mask_y, 0] = (m[mask_y, 0, 2] - m[mask_y, 2, 0]) / s
        q[mask_y, 1] = (m[mask_y, 0, 1] + m[mask_y, 1, 0]) / s
        q[mask_y, 2] = 0.25 * s
        q[mask_y, 3] = (m[mask_y, 1, 2] + m[mask_y, 2, 1]) / s

    # z is largest diagonal element
    mask_z = ~mask_w & ~mask_x & ~mask_y
    if mask_z.any():
        s = torch.sqrt(m[mask_z, 2, 2] - m[mask_z, 0, 0] - m[mask_z, 1, 1] + 1.0).clamp(min=1e-10) * 2.0
        q[mask_z, 0] = (m[mask_z, 1, 0] - m[mask_z, 0, 1]) / s
        q[mask_z, 1] = (m[mask_z, 0, 2] + m[mask_z, 2, 0]) / s
        q[mask_z, 2] = (m[mask_z, 1, 2] + m[mask_z, 2, 1]) / s
        q[mask_z, 3] = 0.25 * s

    # Normalize to unit quaternion; guard against zero-norm edge case
    q_norm = q.norm(dim=-1, keepdim=True).clamp(min=1e-10)
    return q / q_norm


def _flatten_smplx_params(params: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Concatenate SMPL-X pose params into a single vector."""
    keys = ['global_orient', 'body_pose', 'transl']
    parts = [params[k].view(params[k].shape[0], -1) for k in keys if k in params]
    return torch.cat(parts, dim=-1)
