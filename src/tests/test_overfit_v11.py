"""
Stage 0+ overfit v11: Learnable SMPL-X rigid alignment (transl + global_orient).

Key insight from v7-v10:
  - Per-Gaussian offsets (v7-v9): 6 parameters × N_gs = 270K extra DOF.
    Colour-position coupling destroyed convergence. Final: ~17.87 dB.
  - Higher UV resolution (v10): 191K Gaussians → gradient dilution. Final: ~18 dB.
  - Both approaches failed to beat v4's 21.00 dB.

Root cause: SMPL-X transl/global_orient from MultiHMR have ~3–4 cm / ~5° error,
causing the entire body silhouette to be misaligned with GT mask.
mask_loss stuck at 0.15 → 15% GT-fg pixels rendered white → 3–4 dB PSNR loss.

This approach (v11):
  Only 6 extra scalars: Δtransl (3) + Δglobal_orient (3, axis-angle delta).
  Entire SMPL-X body rigidly shifts to align with GT mask.
  Colour-position consistency is preserved (all Gaussians move together).
  No per-Gaussian disruption → colour optimization unaffected.

Training:
  All steps: full joint optimisation of model params + smplx_delta_transl + smplx_delta_orient.
  Separate (lower) lr for SMPL-X corrections to avoid over-shooting.

Results saved to: /mnt/d/yunfei/LHM/DLHM/results/v9/
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
from omegaconf import OmegaConf
from src.models.d_lhm import DLHM, _apply_lbs_positions, _slice_smplx_t
from src.models.gaussian_decoder import GaussianParams
from src.data.debug_dataset import DebugSingleSequenceDataset
from src.utils.render_utils import render_gaussians, c2w_to_w2c


CFG_PATH   = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT  = '/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09'
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
N_STEPS    = 3000
VIS_EVERY  = 100
VIS_DIR    = '/mnt/d/yunfei/LHM/DLHM/results/v9'
UV_RES     = 256   # same as v4 — resolution is not the bottleneck

SH_C0 = 0.28209479177387814
LR_MODEL   = 5e-4   # colour / opacity / scale / rotation
LR_SMPLX   = 1e-3   # transl + orient corrections  (higher: 6 params, need to move fast)
MAX_TRANSL  = 0.20   # metres — allow up to 20 cm rigid body shift
MAX_ORIENT  = 0.30   # radians — allow up to ~17° rigid body rotation


def collate_fn(batch):
    keys = batch[0].keys()
    result = {}
    for k in keys:
        if isinstance(batch[0][k], dict):
            result[k] = {kk: torch.stack([b[k][kk] for b in batch]) for kk in batch[0][k]}
        elif isinstance(batch[0][k], torch.Tensor):
            result[k] = torch.stack([b[k] for b in batch])
        else:
            result[k] = [b[k] for b in batch]
    return result


def move_batch(batch, device):
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        elif isinstance(v, dict):
            out[k] = {kk: vv.to(device) if isinstance(vv, torch.Tensor) else vv
                      for kk, vv in v.items()}
        else:
            out[k] = v
    return out


def initialize_colors(model, batch, device):
    """Warm-start DC SH from projected image colours at current SMPL-X positions."""
    images = batch['images']
    Ks     = batch['Ks']
    c2w    = batch['viewmats']
    B, _, _, _, H, W = images.shape

    smplx_0 = _slice_smplx_t(batch['smplx_params'], t=0)
    lbs_w, jt = model.smplx_utils.compute_lbs(smplx_0, model.uv_valid_mask, device)
    tpose = model.uv_xyz_lut[model.uv_valid_mask].unsqueeze(0).expand(B, -1, -1)
    posed = _apply_lbs_positions(tpose, lbs_w, jt, device)

    c2w_ogl = c2w[:, 0].clone()
    c2w_ogl[:, :3, 1:3] *= -1
    w2c = torch.inverse(c2w_ogl)
    K   = Ks[:, 0]
    img = images[:, 0, 0]

    N_gs = posed.shape[1]
    pts  = torch.cat([posed, torch.ones(B, N_gs, 1, device=device)], dim=-1)
    cam  = torch.bmm(pts, w2c.transpose(-1, -2))
    z    = cam[..., 2].clamp(min=0.01)

    px_n = ((K[:, 0, 0:1] * (cam[..., 0] / z) + K[:, 0, 2:3]) / (W - 1)) * 2 - 1
    py_n = ((K[:, 1, 1:2] * (cam[..., 1] / z) + K[:, 1, 2:3]) / (H - 1)) * 2 - 1
    grid = torch.stack([px_n, py_n], dim=-1).unsqueeze(1)

    sampled = F.grid_sample(img, grid, mode='bilinear', align_corners=True, padding_mode='border')
    colors  = sampled[:, :, 0, :].permute(0, 2, 1).mean(0)
    model.direct_sh.data[:, 0, :] = ((colors - 0.5) / SH_C0).clamp(-10.0, 10.0)
    print(f"  Colour init: mean_rgb={colors.mean(0).tolist()}")


def axis_angle_to_matrix(aa: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle (3,) to rotation matrix (3, 3) via Rodrigues."""
    angle = aa.norm(p=2)
    if angle < 1e-6:
        return torch.eye(3, device=aa.device, dtype=aa.dtype)
    axis = aa / angle
    c, s = torch.cos(angle), torch.sin(angle)
    x, y, z = axis[0], axis[1], axis[2]
    K = torch.stack([
        torch.stack([torch.zeros_like(x), -z,  y]),
        torch.stack([z,  torch.zeros_like(x), -x]),
        torch.stack([-y,  x,  torch.zeros_like(x)]),
    ])   # (3, 3) skew-symmetric
    return c * torch.eye(3, device=aa.device, dtype=aa.dtype) + s * K + (1 - c) * torch.outer(axis, axis)


def forward_with_rigid_correction(model, delta_transl, delta_orient, batch, device):
    """
    Custom forward: apply LBS with DETACHED SMPL-X params (avoids SMPL-X in-place
    autograd conflict), then apply rigid world-space correction in a differentiable step.

    Why: smplx library does in-place ops internally. If input params require_grad,
    autograd raises 'modified by an inplace operation' during backward.
    Solution: run SMPL-X with detached params → apply correction post-LBS.
    """
    images       = batch['images']
    masks        = batch['masks']
    Ks           = batch['Ks']
    c2w_mats     = batch['viewmats']
    smplx_params = batch['smplx_params']
    B, N_view, T, _, H, W = images.shape

    c2w_opencv = c2w_mats.clone()
    c2w_opencv[..., :3, 1:3] *= -1
    w2c_mats = c2w_to_w2c(c2w_opencv.view(B * N_view, 4, 4)).view(B, N_view, 4, 4)

    # Bounded rigid corrections (differentiable, but never passed into SMPL-X)
    dt = torch.tanh(delta_transl) * MAX_TRANSL   # (3,) world-space translation
    do = torch.tanh(delta_orient) * MAX_ORIENT   # (3,) axis-angle global rotation
    R_delta = axis_angle_to_matrix(do)            # (3, 3)

    # Canonical Gaussian params from model
    mesh_pos  = model.uv_xyz_lut[model.uv_valid_mask].to(device)   # (N_gs, 3)
    opacities = torch.sigmoid(model.direct_log_opacity).unsqueeze(0).expand(B, -1).unsqueeze(-1)
    scales    = (F.softplus(model.direct_log_scale) + 1e-6).unsqueeze(0).expand(B, -1, -1)
    rotations = F.normalize(model.direct_rotations, dim=-1).unsqueeze(0).expand(B, -1, -1)
    sh_coeffs = model.direct_sh.unsqueeze(0).expand(B, -1, -1, -1)

    rendered_frames, rendered_masks = [], []
    for t in range(T):
        # Run SMPL-X with DETACHED params to avoid in-place autograd issues
        smplx_t = _slice_smplx_t(smplx_params, t)
        smplx_t_det = {k: v.detach() for k, v in smplx_t.items()}
        with torch.no_grad():
            lbs_weights, joint_transforms = model.smplx_utils.compute_lbs(
                smplx_t_det, model.uv_valid_mask, device
            )

        tpose_xyz = mesh_pos.unsqueeze(0).expand(B, -1, -1)
        posed_base = _apply_lbs_positions(tpose_xyz, lbs_weights, joint_transforms, device)  # (B, N_gs, 3)

        # Apply differentiable rigid correction in world space:
        #   first rotate around body centre, then translate
        centre = posed_base.mean(dim=1, keepdim=True)          # (B, 1, 3)
        posed_centred = posed_base - centre                     # (B, N_gs, 3)
        posed_rot = posed_centred @ R_delta.T                   # (B, N_gs, 3)
        posed_xyz = posed_rot + centre + dt.view(1, 1, 3)       # (B, N_gs, 3)

        cg = GaussianParams(
            means=posed_xyz, scales=scales, rotations=rotations,
            opacities=opacities, sh_coeffs=sh_coeffs,
        )

        frame_rgbs, frame_alphas = [], []
        for v in range(N_view):
            rgb, alpha = render_gaussians(
                gaussians=cg, viewmat=w2c_mats[:, v], K=Ks[:, v],
                height=H, width=W, sh_degree=model.sh_degree, batch_idx=0,
            )
            frame_rgbs.append(rgb.unsqueeze(0))
            frame_alphas.append(alpha.unsqueeze(0))

        rendered_frames.append(torch.stack(frame_rgbs,  dim=1))
        rendered_masks.append(torch.stack(frame_alphas, dim=1))

    rendered   = torch.stack(rendered_frames, dim=2)
    rendered_m = torch.stack(rendered_masks,  dim=2)
    if B > 1:
        rendered   = rendered.expand(B, -1, -1, -1, -1, -1)
        rendered_m = rendered_m.expand(B, -1, -1, -1, -1, -1)
    return {'rendered': rendered, 'rendered_mask': rendered_m}


def compute_loss(out, batch):
    rendered   = out['rendered']
    rendered_m = out['rendered_mask']
    gt_images  = batch['images']
    gt_masks   = batch['masks']

    pred_comp = (rendered + (1.0 - rendered_m)).clamp(0, 1)
    gt_comp   = (gt_images * gt_masks + (1.0 - gt_masks)).clamp(0, 1)
    loss_rgb  = F.l1_loss(pred_comp, gt_comp)
    loss_mask = F.l1_loss(rendered_m, gt_masks.float())
    return loss_rgb + 0.1 * loss_mask, {'rgb': loss_rgb, 'mask': loss_mask}


def compute_fg_psnr(out, batch):
    pred = (out['rendered'] + (1.0 - out['rendered_mask'])).clamp(0, 1)
    gt   = (batch['images'] * batch['masks'] + (1.0 - batch['masks'])).clamp(0, 1)
    fg   = (batch['masks'] > 0.5).expand_as(gt)
    if not fg.any():
        return torch.tensor(0.0)
    mse = F.mse_loss(pred[fg], gt[fg])
    return -10.0 * torch.log10(mse + 1e-8)


def save_grid(out, batch, path):
    gt   = (batch['images'] * batch['masks'] + (1.0 - batch['masks'])).clamp(0, 1)
    pred = (out['rendered'] + (1.0 - out['rendered_mask'])).clamp(0, 1)
    grid = torch.stack([
        gt[0, 0, 0],
        pred[0, 0, 0],
        batch['masks'][0, 0, 0].expand(3, -1, -1).clamp(0, 1),
        out['rendered_mask'][0, 0, 0].expand(3, -1, -1),
    ])
    vutils.save_image(grid, path, nrow=4, padding=4, pad_value=0.5)


def main():
    cfg = OmegaConf.load(CFG_PATH)
    cfg.debug.image_size      = 256
    cfg.debug.num_frames      = 1
    cfg.debug.num_views       = 1
    cfg.model.uv_resolution   = UV_RES
    cfg.training.learning_rate = LR_MODEL

    ds    = DebugSingleSequenceDataset(data_root=DATA_ROOT, num_frames=1, num_views=1, image_size=256)
    batch = collate_fn([ds[0]])
    batch = move_batch(batch, DEVICE)

    model = DLHM(cfg).to(DEVICE)
    N_gs  = int(model.uv_valid_mask.sum().item())
    print(f"N_gs = {N_gs:,}  (UV_RES={UV_RES})")

    # SMPL-X rigid correction parameters (6 total)
    delta_transl = nn.Parameter(torch.zeros(3, device=DEVICE))
    delta_orient = nn.Parameter(torch.zeros(3, device=DEVICE))
    print(f"Base transl: {batch['smplx_params']['transl'][0, 0].tolist()}")
    print(f"Base orient: {batch['smplx_params']['global_orient'][0, 0].tolist()}")

    model.direct_log_opacity.data.fill_(-1.0)
    model.direct_log_scale.data.fill_(-2.5)

    print("Initialising DC SH from projected image colours...")
    with torch.no_grad():
        initialize_colors(model, batch, DEVICE)

    # Separate param groups: model gets LR_MODEL, SMPL-X corrections get LR_SMPLX
    optimizer = torch.optim.Adam([
        {'params': model.parameters(),     'lr': LR_MODEL},
        {'params': [delta_transl, delta_orient], 'lr': LR_SMPLX},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_STEPS)

    fg_ratio = batch['masks'].float().mean().item()
    print(f"Foreground pixel ratio: {fg_ratio*100:.1f}%")
    print(f"\nLR_MODEL={LR_MODEL}  LR_SMPLX={LR_SMPLX}")
    print(f"MAX_TRANSL={MAX_TRANSL}m  MAX_ORIENT={MAX_ORIENT}rad")
    print(f"Starting {N_STEPS}-step overfit with learnable SMPL-X rigid alignment...")
    print(f"Results → {VIS_DIR}/\n")
    os.makedirs(VIS_DIR, exist_ok=True)
    t0 = time.time()

    for step in range(N_STEPS + 1):
        optimizer.zero_grad()

        # Forward: SMPL-X runs with detached params; rigid correction applied post-LBS
        out = forward_with_rigid_correction(model, delta_transl, delta_orient, batch, DEVICE)
        loss, loss_dict = compute_loss(out, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + [delta_transl, delta_orient], 1.0
        )
        optimizer.step()
        scheduler.step()

        if step % VIS_EVERY == 0:
            with torch.no_grad():
                fg_psnr   = compute_fg_psnr(out, batch)
                alpha_max = out['rendered_mask'].max().item()
                dt_geo = (torch.tanh(delta_transl) * MAX_TRANSL).norm().item()
                do_geo = (torch.tanh(delta_orient) * MAX_ORIENT).norm().item()

            save_grid(out, batch, os.path.join(VIS_DIR, f'step_{step:04d}.png'))
            elapsed  = time.time() - t0
            loss_str = " ".join(f"{k}={v.item():.4f}" for k, v in loss_dict.items())
            print(f"  Step {step:4d} | loss={loss.item():.4f} | fg_psnr={fg_psnr.item():.2f}dB"
                  f" | α_max={alpha_max:.3f} | Δt={dt_geo*100:.2f}cm Δr={do_geo*180/3.14159:.2f}°"
                  f" | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.0f}s")
            print(f"    {loss_str}")

    with torch.no_grad():
        out     = forward_with_rigid_correction(model, delta_transl, delta_orient, batch, device)
        fg_psnr = compute_fg_psnr(out, batch)
        save_grid(out, batch, os.path.join(VIS_DIR, 'final_comparison.png'))

        dt = (torch.tanh(delta_transl) * MAX_TRANSL)
        do = (torch.tanh(delta_orient) * MAX_ORIENT)
        print(f"\nFinal SMPL-X correction:")
        print(f"  Δtransl = {dt.tolist()}  (|Δt|={dt.norm()*100:.2f} cm)")
        print(f"  Δorient = {do.tolist()}  (|Δr|={do.norm()*180/3.14159:.2f}°)")
        print(f"Final fg-PSNR after {N_STEPS} steps: {fg_psnr.item():.2f} dB")

    if fg_psnr.item() >= 25.0:
        print("✓ fg-PSNR ≥ 25 dB")
    elif fg_psnr.item() >= 21.0:
        print(f"~ Improved over fixed-SMPL-X baseline (21.00 dB)")
    else:
        print("✗ Below v4 baseline — SMPL-X alignment correction insufficient")


if __name__ == '__main__':
    main()
