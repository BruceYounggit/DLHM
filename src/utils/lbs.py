"""
SMPL-X Linear Blend Skinning utilities.

Provides:
  compute_lbs_transforms: joint transforms + per-Gaussian skinning weights
  apply_lbs: apply joint transforms to Gaussian positions and rotations
"""

from __future__ import annotations
from typing import Dict, Optional, Tuple, TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from .smplx_utils import SMPLXUtils


def compute_lbs_transforms(
    smplx_params: Dict[str, torch.Tensor],
    smplx_model,
    uv_valid_mask: torch.Tensor,
    uv_resolution: int,
    device: torch.device,
    smplx_utils: Optional['SMPLXUtils'] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute LBS joint transforms for current frame and per-Gaussian weights.

    Falls back to identity transforms if SMPL-X model is not loaded.

    Args:
        smplx_params:   dict – betas, body_pose, global_orient, transl, ...
        smplx_model:    loaded smplx model or None
        uv_valid_mask:  (H_uv, W_uv) valid UV pixels
        uv_resolution:  UV grid size
        device:         target device
        smplx_utils:    SMPLXUtils instance (for UV skinning weights)

    Returns:
        lbs_weights:      (B, N_gs, J)
        joint_transforms: (B, J, 4, 4)
    """
    # Get batch size
    B = 1
    for k, v in smplx_params.items():
        if isinstance(v, torch.Tensor) and v.dim() >= 1:
            B = v.shape[0]
            break

    N_gs = int(uv_valid_mask.sum().item())
    J    = 55  # SMPL-X joints

    if smplx_model is None:
        lbs_w = torch.ones(B, N_gs, J, device=device) / J
        T = torch.eye(4, device=device).unsqueeze(0).unsqueeze(0).expand(B, J, -1, -1).clone()
        return lbs_w, T

    try:
        lbs_w, T = _compute_lbs_from_smplx(
            smplx_params, smplx_model, uv_valid_mask, uv_resolution,
            device, B, N_gs, J, smplx_utils,
        )
        return lbs_w.to(device), T.to(device)
    except Exception as e:
        # Silently fall back to identity LBS (correct for T-pose Stage 0)
        lbs_w = torch.ones(B, N_gs, J, device=device) / J
        T = torch.eye(4, device=device).unsqueeze(0).unsqueeze(0).expand(B, J, -1, -1).clone()
        return lbs_w, T


def _compute_lbs_from_smplx(
    smplx_params, smplx_model, uv_valid_mask,
    uv_resolution, device, B, N_gs, J, smplx_utils,
):
    """Compute joint transforms directly from model params (no full SMPL-X forward)."""
    # Move model to target device once, keep it there for subsequent calls.
    # Check buffers too — smplx registers v_template, shapedirs, J_regressor, parents
    # as buffers that stay on CPU when only parameters() are checked.
    on_device = (
        next(smplx_model.parameters()).device.type == device.type
        and next(smplx_model.buffers()).device.type == device.type
    )
    if not on_device:
        smplx_model.to(device)
    model = smplx_model

    # Extract pose/shape params to device (only the ones needed for joint transforms)
    def _get_param(key, default_dim):
        if key in smplx_params:
            v = smplx_params[key].to(device)
            if v.dim() == 1:
                v = v.unsqueeze(0).expand(B, -1)
            elif v.shape[0] != B:
                v = v[:B]
            return v[..., :default_dim]
        return torch.zeros(B, default_dim, device=device)

    betas         = _get_param('betas', 10)
    body_pose     = _get_param('body_pose', 63)
    global_orient = _get_param('global_orient', 3)
    transl        = _get_param('transl', 3)

    # Build kwargs for _build_joint_transforms_from_smplx
    kwargs = {
        'betas': betas, 'body_pose': body_pose,
        'global_orient': global_orient, 'transl': transl,
    }

    # Compute joint transforms directly (bypasses expensive SMPL-X vertex forward)
    with torch.no_grad():
        joint_transforms = _build_joint_transforms_from_smplx(
            model, kwargs, out=None, device=device, B=B, J=J,
        )

    # Fall back to identity if joint transforms are degenerate (NaN/Inf).
    # Happens for a few identities with extreme SMPL-X params (e.g. 102729).
    if torch.isnan(joint_transforms).any() or torch.isinf(joint_transforms).any():
        import sys
        print(f"[LBS] WARNING: joint_transforms contain NaN/Inf — "
              f"falling back to identity transforms for this batch",
              file=sys.stderr, flush=True)
        joint_transforms = torch.eye(4, device=device).unsqueeze(0).unsqueeze(0).expand(B, J, 4, 4).clone()

    # Per-Gaussian skinning weights
    if smplx_utils is not None:
        # (N_gs, J)
        per_texel_w = smplx_utils.get_uv_skinning_weights(uv_valid_mask)
        lbs_weights = per_texel_w.unsqueeze(0).expand(B, -1, -1).to(device)
    else:
        lbs_weights = torch.ones(B, N_gs, J, device=device) / J

    return lbs_weights, joint_transforms


def _build_joint_transforms_from_smplx(
    model, kwargs, out, device, B, J
) -> torch.Tensor:
    """
    Build (B, J, 4, 4) joint transforms from SMPL-X model internals.
    These are the T-pose-relative transforms used for LBS.
    """
    try:
        # Use smplx model's internal forward to get A matrix
        # smplx body_models forward returns A in intermediate computation
        # We call the lower-level functions
        import torch
        betas = kwargs.get('betas', torch.zeros(B, 10, device=device))
        body_pose = kwargs.get('body_pose', torch.zeros(B, 63, device=device))
        global_orient = kwargs.get('global_orient', torch.zeros(B, 3, device=device))
        transl = kwargs.get('transl', torch.zeros(B, 3, device=device))

        # Get shaped joints in T-pose
        v_shaped = model.v_template + torch.einsum(
            'bl,mkl->bmk', betas[:, :model.num_betas],
            model.shapedirs[:, :, :model.num_betas]
        )  # (B, V, 3)

        J_regressor = model.J_regressor.to(device)      # (J, V)
        J_tpose = torch.einsum('jv,bvk->bjk', J_regressor, v_shaped)  # (B, J, 3)

        # Build pose rotations
        full_pose = torch.cat([global_orient, body_pose], dim=1)  # (B, 3+63=66)
        pose_mat = batch_rodrigues(full_pose.view(-1, 3)).view(B, -1, 3, 3)  # (B, 22, 3, 3)

        # Build kinematic tree transforms
        parents = model.parents.to(device)   # (J,)
        A = _lbs_joints_transform(J_tpose, pose_mat, parents, transl, B, J, device)
        return A  # (B, J, 4, 4)

    except Exception as e:
        print(f"[WARN] Joint transform computation failed: {e}")
        return torch.eye(4, device=device).unsqueeze(0).unsqueeze(0).expand(B, J, 4, 4).clone()


def _sanitize_4x4_(mat):
    """In-place: replace NaN/Inf 4x4 matrices with identity."""
    nan_mask = torch.isnan(mat) | torch.isinf(mat)
    if nan_mask.any():
        # Reshape to (N, 4, 4), compute per-matrix mask, replace bad matrices
        shape = mat.shape
        flat = mat.view(-1, 4, 4)
        bad_rows = nan_mask.view(-1, 4, 4).any(dim=-1).any(dim=-1)  # (N,)
        if bad_rows.any():
            eye = torch.eye(4, device=mat.device, dtype=mat.dtype).unsqueeze(0).expand(bad_rows.sum(), 4, 4)
            flat[bad_rows] = eye
            mat.copy_(flat.view(shape))


def _sanitize_4x4_at_(mat, j):
    """In-place: replace NaN/Inf at joint index j with identity."""
    slab = mat[:, j]  # (B, 4, 4)
    nan_mask = torch.isnan(slab) | torch.isinf(slab)
    if nan_mask.any():
        bad = nan_mask.view(slab.shape[0], -1).any(dim=-1)  # (B,)
        if bad.any():
            eye = torch.eye(4, device=mat.device, dtype=mat.dtype).unsqueeze(0).expand(bad.sum(), 4, 4)
            slab[bad] = eye
            mat[:, j] = slab


def _lbs_joints_transform(
    J_tpose: torch.Tensor,   # (B, J, 3)
    pose_mat: torch.Tensor,  # (B, K, 3, 3) K <= J
    parents: torch.Tensor,
    transl: torch.Tensor,    # (B, 3)
    B: int, J: int, device: torch.device,
) -> torch.Tensor:
    """
    Compute (B, J, 4, 4) LBS joint transforms from pose rotations and T-pose joints.
    """
    # Build local transforms
    K = pose_mat.shape[1]

    # Sanitize pose rotation matrices: NaN/Inf → identity
    eye3 = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, K, 3, 3)
    pose_bad = torch.isnan(pose_mat) | torch.isinf(pose_mat)
    if pose_bad.any():
        pose_mat = pose_mat.clone()
        pose_mat[pose_bad] = eye3[pose_bad]

    # 4x4 transforms
    T = torch.zeros(B, J, 4, 4, device=device)
    T[:, :, 3, 3] = 1.0

    # Set rotations (first K joints)
    T[:, :K, :3, :3] = pose_mat

    # Set translations: local joint offsets
    T[:, 0, :3, 3] = J_tpose[:, 0] + transl      # root: joints + global transl
    for j in range(1, J):
        par = parents[j].item()
        T[:, j, :3, 3] = J_tpose[:, j] - J_tpose[:, par]

    # Sanitize any NaN/Inf in local transforms (belt-and-suspenders)
    _sanitize_4x4_(T)

    # Chain transforms along kinematic tree
    A = torch.zeros_like(T)
    A[:, 0] = T[:, 0]
    for j in range(1, J):
        par = parents[j].item()
        A[:, j] = A[:, par] @ T[:, j]
        # Sanitize each step so NaN can't propagate to downstream joints
        _sanitize_4x4_at_(A, j)

    # Subtract T-pose contribution to get relative-to-rest transforms.
    # A_rest uses identity rotations AND the root translation WITHOUT transl
    # (transl is a world-space offset applied only to A, not A_rest).
    # This ensures A_rel[:, 0] ≈ [[R | transl], [0,0,0,1]] for the root,
    # giving v_posed = R @ v_tpose + transl (correct LBS formula).
    T_rest = T.clone()
    T_rest[:, :K, :3, :3] = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, K, 3, 3)
    # Root rest translation = T-pose joint position only (no global transl)
    T_rest[:, 0, :3, 3] = J_tpose[:, 0]
    A_rest = torch.zeros_like(T_rest)
    A_rest[:, 0] = T_rest[:, 0]
    for j in range(1, J):
        par = parents[j].item()
        A_rest[:, j] = A_rest[:, par] @ T_rest[:, j]
        _sanitize_4x4_at_(A_rest, j)

    # A_rel[j] = A[j] @ inv(A_rest[j])
    # Use linalg.solve for numerical stability: A_rel @ A_rest = A → A_rel = A @ A_rest^{-1}
    # Reshape for batch solve: (B*J, 4, 4)
    BJ = B * J
    A_flat    = A.view(BJ, 4, 4)
    Arest_flat = A_rest.view(BJ, 4, 4)
    # For each (B,J): A_rel = A @ A_rest^{-T}  (column-major solve)
    # Use lstsq / pinv to handle near-singular cases
    try:
        A_rel_flat = torch.linalg.solve(Arest_flat.transpose(-1, -2), A_flat.transpose(-1, -2)).transpose(-1, -2)
    except Exception:
        A_rel_flat = A_flat @ torch.linalg.pinv(Arest_flat)
    result = A_rel_flat.view(B, J, 4, 4)
    # Final sanitize: replace any NaN/Inf 4x4 transforms with identity
    _sanitize_4x4_(result)
    return result


def apply_lbs(
    means: torch.Tensor,
    rotations: torch.Tensor,
    lbs_weights: torch.Tensor,
    joint_transforms: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply LBS to Gaussian means and rotations.

    Args:
        means:            (B, N_gs, 3)
        rotations:        (B, N_gs, 4)  unit quaternions [w, x, y, z]
        lbs_weights:      (B, N_gs, J)
        joint_transforms: (B, J, 4, 4)

    Returns:
        posed_means:     (B, N_gs, 3)
        posed_rotations: (B, N_gs, 4)
    """
    B, N_gs, J = lbs_weights.shape
    device = means.device
    lbs_weights      = lbs_weights.to(device)
    joint_transforms = joint_transforms.to(device)

    # Blend transform matrices: (B, N_gs, 4, 4)
    # lbs_weights: (B, N_gs, J, 1, 1)  ×  joint_transforms: (B, 1, J, 4, 4)
    T = (
        lbs_weights.unsqueeze(-1).unsqueeze(-1)
        * joint_transforms.unsqueeze(1)
    ).sum(dim=2)

    # Transform positions
    ones = torch.ones(B, N_gs, 1, device=means.device)
    means_h = torch.cat([means, ones], dim=-1).unsqueeze(-1)
    posed_means = (T @ means_h).squeeze(-1)[..., :3]

    # Transform rotations via blended rotation matrices
    R = T[..., :3, :3]
    posed_rotations = _rotate_quats_by_rotation(rotations, R)

    return posed_means, posed_rotations


def batch_rodrigues(theta: torch.Tensor) -> torch.Tensor:
    """
    Convert axis-angle rotations to rotation matrices.

    Args:
        theta: (..., 3)
    Returns:
        (..., 3, 3)
    """
    shape = theta.shape[:-1]
    theta = theta.reshape(-1, 3)
    angle = torch.norm(theta, dim=-1, keepdim=True).clamp(min=1e-8)
    axis = theta / angle
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    one_minus_cos = 1.0 - cos_a

    x, y, z = axis[:, 0:1], axis[:, 1:2], axis[:, 2:3]

    R = torch.stack([
        cos_a + x*x*one_minus_cos,    x*y*one_minus_cos - z*sin_a, x*z*one_minus_cos + y*sin_a,
        y*x*one_minus_cos + z*sin_a,  cos_a + y*y*one_minus_cos,   y*z*one_minus_cos - x*sin_a,
        z*x*one_minus_cos - y*sin_a,  z*y*one_minus_cos + x*sin_a, cos_a + z*z*one_minus_cos,
    ], dim=-1).view(-1, 3, 3)

    return R.view(*shape, 3, 3)


def _rotate_quats_by_rotation(q: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    B, N, _, _ = R.shape
    R_q = _mat3_to_quat(R.view(B * N, 3, 3)).view(B, N, 4)
    result = _quat_mul(R_q, q)
    q_norm = result.norm(dim=-1, keepdim=True).clamp(min=1e-10)
    return result / q_norm


def _quat_mul(q1, q2):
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


def _mat3_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrix (N, 3, 3) to quaternion (N, 4) [w,x,y,z].

    Robust 4-branch implementation that handles all rotation angles,
    including 180° rotations (trace ≈ -1) where the simple trace formula
    degenerates and produces Inf/NaN from division by near-zero.
    """
    N = R.shape[0]
    m = R
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = torch.zeros(N, 4, device=R.device, dtype=R.dtype)

    mask_w = trace > 0.0
    if mask_w.any():
        s = torch.sqrt(trace[mask_w] + 1.0).clamp(min=1e-10) * 2.0
        q[mask_w, 0] = 0.25 * s
        q[mask_w, 1] = (m[mask_w, 2, 1] - m[mask_w, 1, 2]) / s
        q[mask_w, 2] = (m[mask_w, 0, 2] - m[mask_w, 2, 0]) / s
        q[mask_w, 3] = (m[mask_w, 1, 0] - m[mask_w, 0, 1]) / s

    mask_x = ~mask_w & (m[:, 0, 0] > m[:, 1, 1]) & (m[:, 0, 0] > m[:, 2, 2])
    if mask_x.any():
        s = torch.sqrt(m[mask_x, 0, 0] - m[mask_x, 1, 1] - m[mask_x, 2, 2] + 1.0).clamp(min=1e-10) * 2.0
        q[mask_x, 0] = (m[mask_x, 2, 1] - m[mask_x, 1, 2]) / s
        q[mask_x, 1] = 0.25 * s
        q[mask_x, 2] = (m[mask_x, 0, 1] + m[mask_x, 1, 0]) / s
        q[mask_x, 3] = (m[mask_x, 0, 2] + m[mask_x, 2, 0]) / s

    mask_y = ~mask_w & ~mask_x & (m[:, 1, 1] > m[:, 2, 2])
    if mask_y.any():
        s = torch.sqrt(m[mask_y, 1, 1] - m[mask_y, 0, 0] - m[mask_y, 2, 2] + 1.0).clamp(min=1e-10) * 2.0
        q[mask_y, 0] = (m[mask_y, 0, 2] - m[mask_y, 2, 0]) / s
        q[mask_y, 1] = (m[mask_y, 0, 1] + m[mask_y, 1, 0]) / s
        q[mask_y, 2] = 0.25 * s
        q[mask_y, 3] = (m[mask_y, 1, 2] + m[mask_y, 2, 1]) / s

    mask_z = ~mask_w & ~mask_x & ~mask_y
    if mask_z.any():
        s = torch.sqrt(m[mask_z, 2, 2] - m[mask_z, 0, 0] - m[mask_z, 1, 1] + 1.0).clamp(min=1e-10) * 2.0
        q[mask_z, 0] = (m[mask_z, 1, 0] - m[mask_z, 0, 1]) / s
        q[mask_z, 1] = (m[mask_z, 0, 2] + m[mask_z, 2, 0]) / s
        q[mask_z, 2] = (m[mask_z, 1, 2] + m[mask_z, 2, 1]) / s
        q[mask_z, 3] = 0.25 * s

    q_norm = q.norm(dim=-1, keepdim=True).clamp(min=1e-10)
    return q / q_norm
