"""
Stage 0+ overfit: Gaussian 位置微调（Position Fine-tuning）

改进点（在 v6 基础上）:
  - 增加每个 Gaussian 的可优化位置偏移 direct_offsets (N_gs, 3)
  - 偏移量用 tanh 限幅: means = mesh_pos + tanh(offsets) * max_offset
  - 正则化损失防止 Gaussian 漂离 SMPL-X 表面: lambda_reg * ||offsets||^2
  - 其余与 v6 相同: 全图白背景 L1 + mask×0.1, fg 白背景 PSNR

目标: fg-PSNR > 25 dB（通过位置对齐修复 mask loss 卡在 0.15 的问题）

Results saved to: /mnt/d/yunfei/LHM/DLHM/results/v5/

Usage:
    cd /mnt/d/yunfei/LHM
    conda run -n diffuman4d python DLHM/src/tests/test_overfit_v7.py
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
from omegaconf import OmegaConf
from src.models.d_lhm import DLHM, _compute_psnr, _apply_lbs_positions, _slice_smplx_t
from src.models.gaussian_decoder import GaussianParams
from src.data.debug_dataset import DebugSingleSequenceDataset
from src.utils.render_utils import render_gaussians, c2w_to_w2c


CFG_PATH   = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT  = '/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09'
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
N_STEPS    = 3000
VIS_EVERY  = 100
VIS_DIR    = '/mnt/d/yunfei/LHM/DLHM/results/v5'
UV_RES     = 256

SH_C0      = 0.28209479177387814
MAX_OFFSET = 0.05   # meters — Gaussians can drift at most 5 cm from SMPL-X surface
LAMBDA_REG = 1.0    # offset regularisation weight


# ---- Batch utilities ----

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


# ---- Color initialization ----

def initialize_gaussians_from_image(model, direct_offsets, batch, device):
    """Warm-start DC SH by projecting SMPL-X UV positions to image and sampling colors."""
    smplx_params = batch['smplx_params']
    images = batch['images']
    Ks     = batch['Ks']
    c2w    = batch['viewmats']

    B, N_view, T, _, H, W = images.shape

    smplx_0 = _slice_smplx_t(smplx_params, t=0)
    lbs_weights, joint_transforms = model.smplx_utils.compute_lbs(
        smplx_0, model.uv_valid_mask, device
    )
    tpose_xyz  = model.uv_xyz_lut[model.uv_valid_mask].unsqueeze(0).expand(B, -1, -1)
    posed_xyz  = _apply_lbs_positions(tpose_xyz, lbs_weights, joint_transforms, device)
    # Apply current offsets (zero at init)
    posed_xyz  = posed_xyz + torch.tanh(direct_offsets).unsqueeze(0) * MAX_OFFSET

    c2w_ogl = c2w[:, 0].clone()
    c2w_ogl[:, :3, 1:3] *= -1
    w2c_v0 = torch.inverse(c2w_ogl)
    K_v0   = Ks[:, 0]
    img_v0 = images[:, 0, 0]

    N_gs = posed_xyz.shape[1]
    ones  = torch.ones(B, N_gs, 1, device=device, dtype=posed_xyz.dtype)
    pts_h = torch.cat([posed_xyz, ones], dim=-1)
    pts_cam = torch.bmm(pts_h, w2c_v0.transpose(-1, -2))
    z = pts_cam[..., 2].clamp(min=0.01)

    fx = K_v0[:, 0, 0:1]; fy = K_v0[:, 1, 1:2]
    cx = K_v0[:, 0, 2:3]; cy = K_v0[:, 1, 2:3]
    px = fx * (pts_cam[..., 0] / z) + cx
    py = fy * (pts_cam[..., 1] / z) + cy
    px_n = (px / (W - 1)) * 2.0 - 1.0
    py_n = (py / (H - 1)) * 2.0 - 1.0
    grid = torch.stack([px_n, py_n], dim=-1).unsqueeze(1)

    sampled = F.grid_sample(img_v0, grid, mode='bilinear', align_corners=True, padding_mode='border')
    colors  = sampled[:, :, 0, :].permute(0, 2, 1).mean(dim=0)

    model.direct_sh.data[:, 0, :] = ((colors - 0.5) / SH_C0).clamp(-10.0, 10.0)
    print(f"  Color init: mean_rgb={colors.mean(0).tolist()}")


# ---- Forward with position offsets ----

def forward_with_offsets(model, direct_offsets, batch, device):
    """
    Custom forward: same as DLHM stage-0 forward but applies direct_offsets to Gaussian means.
    """
    images      = batch['images']
    masks       = batch['masks']
    Ks          = batch['Ks']
    c2w_mats    = batch['viewmats']
    smplx_params = batch['smplx_params']

    B, N_view, T, _, H, W = images.shape

    c2w_opencv = c2w_mats.clone()
    c2w_opencv[..., :3, 1:3] *= -1
    w2c_mats = c2w_to_w2c(c2w_opencv.view(B * N_view, 4, 4)).view(B, N_view, 4, 4)

    # Canonical Gaussians — positions = SMPL-X mesh + bounded offsets
    mesh_pos  = model.uv_xyz_lut[model.uv_valid_mask].to(device)   # (N_gs, 3)
    offsets   = torch.tanh(direct_offsets) * MAX_OFFSET              # bounded (N_gs, 3)
    means_adj = (mesh_pos + offsets).unsqueeze(0).expand(B, -1, -1)  # (B, N_gs, 3)

    opacities = torch.sigmoid(model.direct_log_opacity).unsqueeze(0).expand(B, -1).unsqueeze(-1)
    scales    = (F.softplus(model.direct_log_scale) + 1e-6).unsqueeze(0).expand(B, -1, -1)
    rotations = F.normalize(model.direct_rotations, dim=-1).unsqueeze(0).expand(B, -1, -1)
    sh_coeffs = model.direct_sh.unsqueeze(0).expand(B, -1, -1, -1)

    canonical_gaussians = GaussianParams(
        means     = means_adj,
        scales    = scales,
        rotations = rotations,
        opacities = opacities,
        sh_coeffs = sh_coeffs,
    )

    rendered_frames, rendered_masks = [], []
    for t in range(T):
        smplx_t = _slice_smplx_t(smplx_params, t)
        lbs_weights, joint_transforms = model.smplx_utils.compute_lbs(
            smplx_t, model.uv_valid_mask, device
        )
        posed = model.deformation(canonical_gaussians, smplx_t, lbs_weights, joint_transforms)

        frame_rgbs, frame_alphas = [], []
        for v in range(N_view):
            rgb, alpha = render_gaussians(
                gaussians=posed,
                viewmat=w2c_mats[:, v],
                K=Ks[:, v],
                height=H, width=W,
                sh_degree=model.sh_degree,
                batch_idx=0,
            )
            frame_rgbs.append(rgb.unsqueeze(0))
            frame_alphas.append(alpha.unsqueeze(0))

        rendered_frames.append(torch.stack(frame_rgbs,   dim=1))
        rendered_masks.append(torch.stack(frame_alphas, dim=1))

    rendered   = torch.stack(rendered_frames, dim=2)
    rendered_m = torch.stack(rendered_masks,  dim=2)
    if B > 1:
        rendered   = rendered.expand(B, -1, -1, -1, -1, -1)
        rendered_m = rendered_m.expand(B, -1, -1, -1, -1, -1)

    return {'rendered': rendered, 'rendered_mask': rendered_m,
            'canonical_gaussians': canonical_gaussians}


# ---- Loss ----

def compute_loss(out, batch, direct_offsets):
    rendered   = out['rendered']
    rendered_m = out['rendered_mask']
    gt_images  = batch['images']
    gt_masks   = batch['masks']

    pred_comp = (rendered + (1.0 - rendered_m)).clamp(0, 1)
    gt_comp   = (gt_images * gt_masks + (1.0 - gt_masks)).clamp(0, 1)
    loss_rgb  = F.l1_loss(pred_comp, gt_comp)
    loss_mask = F.l1_loss(rendered_m, gt_masks.float())

    # Offset regularisation: keep Gaussians close to SMPL-X surface
    loss_offset = direct_offsets.pow(2).mean()

    total = loss_rgb + 0.1 * loss_mask + LAMBDA_REG * loss_offset
    return total, {'rgb': loss_rgb, 'mask': loss_mask, 'offset_reg': loss_offset}


# ---- PSNR (foreground white-bg) ----

def compute_fg_psnr(out, batch):
    pred_comp = (out['rendered'] + (1.0 - out['rendered_mask'])).clamp(0, 1)
    gt_images = batch['images']
    gt_masks  = batch['masks']
    gt_comp   = (gt_images * gt_masks + (1.0 - gt_masks)).clamp(0, 1)
    fg = (gt_masks > 0.5).expand_as(gt_comp)
    if not fg.any():
        return torch.tensor(0.0)
    mse = F.mse_loss(pred_comp[fg], gt_comp[fg])
    return -10.0 * torch.log10(mse + 1e-8)


def main():
    cfg = OmegaConf.load(CFG_PATH)
    cfg.debug.image_size     = 256
    cfg.debug.num_frames     = 1
    cfg.debug.num_views      = 1
    cfg.model.uv_resolution  = UV_RES
    cfg.training.learning_rate = 5e-4

    ds = DebugSingleSequenceDataset(
        data_root=DATA_ROOT, num_frames=1, num_views=1, image_size=256,
    )
    item  = ds[0]
    batch = collate_fn([item])
    batch = move_batch(batch, DEVICE)

    model = DLHM(cfg).to(DEVICE)
    N_gs  = int(model.uv_valid_mask.sum().item())
    print(f"N_gs = {N_gs:,}  (UV_RES={UV_RES})")

    # ---- Position offset parameter (separate from model) ----
    direct_offsets = nn.Parameter(torch.zeros(N_gs, 3, device=DEVICE))

    # ---- Init opacity / scale ----
    model.direct_log_opacity.data.fill_(-1.0)
    model.direct_log_scale.data.fill_(-2.5)

    # ---- Warm-start colors ----
    print("Initialising DC SH from projected image colors...")
    with torch.no_grad():
        initialize_gaussians_from_image(model, direct_offsets, batch, DEVICE)

    # ---- Optimizer: model params + offset param ----
    optimizer = torch.optim.Adam(
        list(model.parameters()) + [direct_offsets],
        lr=cfg.training.learning_rate,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_STEPS)

    fg_ratio = batch['masks'].float().mean().item()
    print(f"Foreground pixel ratio: {fg_ratio*100:.1f}%")
    print(f"\nStarting {N_STEPS}-step overfit with position fine-tuning...")
    print(f"  MAX_OFFSET = {MAX_OFFSET} m,  LAMBDA_REG = {LAMBDA_REG}")
    print(f"  Results → {VIS_DIR}/\n")

    os.makedirs(VIS_DIR, exist_ok=True)
    t0 = time.time()

    for step in range(N_STEPS + 1):
        optimizer.zero_grad()
        out  = forward_with_offsets(model, direct_offsets, batch, DEVICE)
        loss, loss_dict = compute_loss(out, batch, direct_offsets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [direct_offsets], 1.0)
        optimizer.step()
        scheduler.step()

        if step % VIS_EVERY == 0:
            with torch.no_grad():
                fg_psnr  = compute_fg_psnr(out, batch)
                alpha_max = out['rendered_mask'].max().item()
                offset_max = direct_offsets.abs().max().item()

                gt_masks  = batch['masks']
                gt_images = batch['images']
                gt_comp   = (gt_images * gt_masks + (1.0 - gt_masks)).clamp(0, 1)
                pred_comp = (out['rendered'] + (1.0 - out['rendered_mask'])).clamp(0, 1)
                # 4-panel grid: GT | render_img | GT_mask | rendered_alpha
                # GT_mask vs alpha side-by-side reveals SMPL-X alignment quality
                gt_img    = gt_comp[0, 0, 0]                                 # white-bg GT
                pred_img  = pred_comp[0, 0, 0]                               # white-bg render
                gt_mask_v = gt_masks[0, 0, 0].expand(3, -1, -1).clamp(0, 1) # GT silhouette
                alpha     = out['rendered_mask'][0, 0, 0].expand(3, -1, -1)  # rendered alpha
                grid = torch.stack([gt_img, pred_img, gt_mask_v, alpha])     # (4, 3, H, W)
                vutils.save_image(
                    grid,
                    os.path.join(VIS_DIR, f'step_{step:04d}.png'),
                    nrow=4, padding=4, pad_value=0.5,
                )

            elapsed  = time.time() - t0
            loss_str = " ".join(f"{k}={v.item():.4f}" for k, v in loss_dict.items())
            print(f"  Step {step:4d} | loss={loss.item():.4f} | fg_psnr={fg_psnr.item():.2f}dB"
                  f" | α_max={alpha_max:.3f} | offset_max={offset_max:.4f}m"
                  f" | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.0f}s")
            print(f"    {loss_str}")

    # ---- Final ----
    with torch.no_grad():
        out = forward_with_offsets(model, direct_offsets, batch, DEVICE)
        fg_psnr = compute_fg_psnr(out, batch)

        gt_masks  = batch['masks']
        gt_images = batch['images']
        gt_comp   = (gt_images * gt_masks + (1.0 - gt_masks)).clamp(0, 1)
        pred_comp = (out['rendered'] + (1.0 - out['rendered_mask'])).clamp(0, 1)
        comparison = torch.stack([
            gt_comp[0, 0, 0],
            pred_comp[0, 0, 0],
            gt_masks[0, 0, 0].expand(3, -1, -1).clamp(0, 1),
            out['rendered_mask'][0, 0, 0].expand(3, -1, -1),
        ])
        vutils.save_image(comparison, os.path.join(VIS_DIR, 'final_comparison.png'), nrow=4)
        print(f"\nSaved final comparison → {VIS_DIR}/final_comparison.png")

    offset_stats = direct_offsets.abs()
    print(f"\nOffset stats: mean={offset_stats.mean():.4f}m  max={offset_stats.max():.4f}m")
    print(f"Final fg-PSNR after {N_STEPS} steps: {fg_psnr.item():.2f} dB  (foreground pixels only)")

    if fg_psnr.item() >= 25.0:
        print("✓ fg-PSNR ≥ 25 dB — position fine-tuning successful")
    elif fg_psnr.item() >= 21.0:
        print(f"~ fg-PSNR = {fg_psnr.item():.2f} dB — improved over fixed-position baseline (21.00 dB)")
    else:
        print("✗ fg-PSNR < 21 dB — regressed, check offset regularisation weight")


if __name__ == '__main__':
    main()
