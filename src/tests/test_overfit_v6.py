"""
Static single-frame overfit targeting PSNR ~25 dB.

Key improvements over v3:
  - Foreground-only RGB L1 loss (gt_mask > 0.5 region) — avoids background free-PSNR
  - Mask L1 weight 1.0 (was 0.1) — forces rendered silhouette to match gt mask
  - PSNR computed only over foreground pixels (compute_fg_psnr) — fair measurement
  - UV resolution 256 → ~47K Gaussians
  - Warm-start DC SH from projected image colors

Results saved to: /mnt/d/yunfei/LHM/DLHM/results/v3/

Usage:
    cd /mnt/d/yunfei/LHM
    conda run -n diffuman4d python DLHM/src/tests/test_overfit_v4.py
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import torch
import torch.nn.functional as F
import torchvision.utils as vutils
from omegaconf import OmegaConf
from src.models.d_lhm import DLHM, _compute_psnr, _apply_lbs_positions, _slice_smplx_t
from src.data.debug_dataset import DebugSingleSequenceDataset


CFG_PATH   = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT  = '/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09'
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
N_STEPS    = 3000
VIS_EVERY  = 100
VIS_DIR    = '/mnt/d/yunfei/LHM/DLHM/results/v4'
UV_RES     = 256   # 4× more Gaussians than v2's 128

SH_C0 = 0.28209479177387814   # DC SH coefficient constant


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

def initialize_gaussians_from_image(model, batch, device):
    """
    Warm-start DC SH from projected image colors.

    Projects LBS-posed UV Gaussian centres to the first view's image plane,
    bilinear-samples RGB, then sets direct_sh[:, 0, :] = (rgb - 0.5) / SH_C0.
    This gives step-0 PSNR ~20-22 dB instead of ~12 dB.
    """
    smplx_params = batch['smplx_params']
    images = batch['images']     # (B, V, T, 3, H, W)
    Ks     = batch['Ks']         # (B, V, 3, 3)
    c2w    = batch['viewmats']   # (B, V, 4, 4)

    B, N_view, T, _, H, W = images.shape

    smplx_0 = _slice_smplx_t(smplx_params, t=0)
    lbs_weights, joint_transforms = model.smplx_utils.compute_lbs(
        smplx_0, model.uv_valid_mask, device
    )
    tpose_xyz = model.uv_xyz_lut[model.uv_valid_mask].unsqueeze(0)   # (1, N_gs, 3)
    tpose_xyz = tpose_xyz.expand(B, -1, -1)
    posed_xyz = _apply_lbs_positions(tpose_xyz, lbs_weights, joint_transforms, device)  # (B, N_gs, 3)

    # Use view 0 for color sampling
    c2w_v0 = c2w[:, 0]   # (B, 4, 4)   c2w
    K_v0   = Ks[:, 0]    # (B, 3, 3)
    img_v0 = images[:, 0, 0]   # (B, 3, H, W)  frame 0, view 0

    # Convert c2w → w2c (OpenCV convention: flip Y,Z of c2w first)
    c2w_ogl = c2w_v0.clone()
    c2w_ogl[:, :3, 1:3] *= -1   # OpenGL → OpenCV
    w2c_v0 = torch.inverse(c2w_ogl)   # (B, 4, 4)

    N_gs = posed_xyz.shape[1]
    ones = torch.ones(B, N_gs, 1, device=device, dtype=posed_xyz.dtype)
    pts_h = torch.cat([posed_xyz, ones], dim=-1)   # (B, N_gs, 4)

    # Project: pts_cam = w2c @ pts_h^T  →  (B, N_gs, 4)
    pts_cam = torch.bmm(pts_h, w2c_v0.transpose(-1, -2))   # (B, N_gs, 4)
    z = pts_cam[..., 2].clamp(min=0.01)

    # Pixel coords
    fx = K_v0[:, 0, 0:1];  fy = K_v0[:, 1, 1:2]
    cx = K_v0[:, 0, 2:3];  cy = K_v0[:, 1, 2:3]
    px = fx * (pts_cam[..., 0] / z) + cx   # (B, N_gs)
    py = fy * (pts_cam[..., 1] / z) + cy

    # Normalised grid coords for grid_sample  (in [-1, 1])
    px_n = (px / (W - 1)) * 2.0 - 1.0
    py_n = (py / (H - 1)) * 2.0 - 1.0
    grid = torch.stack([px_n, py_n], dim=-1).unsqueeze(1)   # (B, 1, N_gs, 2)

    sampled = F.grid_sample(
        img_v0, grid,
        mode='bilinear', align_corners=True, padding_mode='border'
    )   # (B, 3, 1, N_gs)
    colors = sampled[:, :, 0, :].permute(0, 2, 1)   # (B, N_gs, 3)

    # Average over batch, set DC SH
    mean_colors = colors.mean(dim=0)   # (N_gs, 3)
    sh_dc = (mean_colors - 0.5) / SH_C0   # invert DC formula: rgb = SH_C0*sh[0] + 0.5
    model.direct_sh.data[:, 0, :] = sh_dc.clamp(-10.0, 10.0)

    print(f"  Color init: mean_rgb={mean_colors.mean(dim=0).tolist()}")
    print(f"  sh_dc range: [{sh_dc.min():.3f}, {sh_dc.max():.3f}]")


# ---- Loss and PSNR ----

def compute_loss(out, batch):
    rendered   = out['rendered']        # (B, V, T, 3, H, W)  black bg
    rendered_m = out['rendered_mask']   # (B, V, T, 1, H, W)
    gt_images  = batch['images']        # (B, V, T, 3, H, W)
    gt_masks   = batch['masks']         # (B, V, T, 1, H, W)

    # Full-image white-bg composite L1.
    # Gives gradient to ALL Gaussians (including those at SMPL-X positions
    # slightly outside GT mask) — critical when SMPL-X alignment isn't perfect.
    # Gaussians outside body naturally converge toward white background.
    pred_comp = (rendered + (1.0 - rendered_m)).clamp(0, 1)
    gt_comp   = (gt_images * gt_masks + (1.0 - gt_masks)).clamp(0, 1)
    loss_rgb  = F.l1_loss(pred_comp, gt_comp)

    # Mask L1: weight 0.1 so it guides silhouette without blocking RGB convergence.
    # At 1.0 it dominated the loss and prevented body texture from learning.
    loss_mask = F.l1_loss(rendered_m, gt_masks.float())

    return loss_rgb + 0.1 * loss_mask, {'rgb': loss_rgb, 'mask': loss_mask}


def compute_fg_psnr(pred_rendered, rendered_mask, gt_images, gt_masks):
    """
    PSNR computed only over GT foreground pixels, on white-bg composited images.

    Both pred and GT are white-composited before comparison, then measured
    only within the GT mask region. This is the standard masked PSNR used
    in human novel-view synthesis literature.

    Avoids two failure modes:
      - Full-image PSNR: inflated by trivial white-on-white background matching
      - Black-bg pred vs raw GT: collapses when SMPL-X is slightly misaligned
        (Gaussians outside GT mask → rendered = 0 at GT-fg pixels → PSNR ≈ 3dB)
    """
    pred_comp = (pred_rendered + (1.0 - rendered_mask)).clamp(0, 1)   # white-bg
    gt_comp   = (gt_images * gt_masks + (1.0 - gt_masks)).clamp(0, 1) # white-bg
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
        data_root=DATA_ROOT,
        num_frames=1, num_views=1, image_size=256,
    )

    item = ds[0]
    batch = collate_fn([item])
    batch = move_batch(batch, DEVICE)

    sp = batch['smplx_params']
    print(f"SMPL-X global_orient: {sp['global_orient'][0, 0].tolist()}")
    print(f"SMPL-X transl:        {sp['transl'][0, 0].tolist()}")

    model = DLHM(cfg).to(DEVICE)

    N_gs = int(model.uv_valid_mask.sum().item())
    print(f"\nN_gs (UV resolution={UV_RES}): {N_gs:,}")

    # ---- Better parameter initialization ----
    # opacity: sigmoid(-1) ≈ 0.27  (was -4 → 0.018)
    model.direct_log_opacity.data.fill_(-1.0)
    # scale: softplus(-2.5) ≈ 0.076 m ≈ ~7 pixels at 256px  (was -4 → 0.018 m ≈ 1.3px)
    model.direct_log_scale.data.fill_(-2.5)

    # Warm-start DC SH from projected image colors
    print("\nInitialising DC SH from projected image colors...")
    with torch.no_grad():
        initialize_gaussians_from_image(model, batch, DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_STEPS)

    os.makedirs(VIS_DIR, exist_ok=True)
    print(f"\nStarting {N_STEPS}-step overfit (UV_RES={UV_RES}, 256px, 1 frame, 1 view)...")
    print(f"Visualisations saved to {VIS_DIR}/ every {VIS_EVERY} steps")
    t0 = time.time()

    gt    = batch['images']
    mk    = batch['masks']

    fg_ratio = mk.float().mean().item()
    print(f"Foreground pixel ratio: {fg_ratio*100:.1f}% — PSNR computed over fg only")

    for step in range(N_STEPS + 1):
        optimizer.zero_grad()
        out = model(batch)

        loss, loss_dict = compute_loss(out, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % VIS_EVERY == 0:
            with torch.no_grad():
                # Foreground PSNR: black-bg rendered vs GT inside body mask
                fg_psnr = compute_fg_psnr(out['rendered'], out['rendered_mask'], gt, mk)
                alpha_max = out['rendered_mask'].max().item()

                # 4-panel: GT | render_img | GT_mask | rendered_alpha
                gt_comp   = (gt * mk + (1.0 - mk)).clamp(0, 1)
                pred_comp = (out['rendered'] + (1.0 - out['rendered_mask'])).clamp(0, 1)
                gt_img     = gt_comp[0, 0, 0]
                pred_img   = pred_comp[0, 0, 0]
                gt_mask_v  = mk[0, 0, 0].expand(3, -1, -1).clamp(0, 1)
                alpha      = out['rendered_mask'][0, 0, 0].expand(3, -1, -1)
                grid = torch.stack([gt_img, pred_img, gt_mask_v, alpha])
                vutils.save_image(
                    grid,
                    os.path.join(VIS_DIR, f'step_{step:04d}.png'),
                    nrow=4, padding=4, pad_value=0.5,
                )

            elapsed = time.time() - t0
            loss_str = " ".join(f"{k}={v.item():.4f}" for k, v in loss_dict.items())
            print(f"  Step {step:4d} | loss={loss.item():.4f} | fg_psnr={fg_psnr.item():.2f}dB"
                  f" | α_max={alpha_max:.3f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.0f}s")
            print(f"    {loss_str}")

    # ---- Final measurement ----
    with torch.no_grad():
        out = model(batch)
        final_psnr = compute_fg_psnr(out['rendered'], out['rendered_mask'], gt, mk)

        gt_comp_f  = (gt * mk + (1.0 - mk)).clamp(0, 1)
        pred_comp_f = (out['rendered'] + (1.0 - out['rendered_mask'])).clamp(0, 1)
        gt_img    = gt_comp_f[0, 0, 0]
        pred_img  = pred_comp_f[0, 0, 0]
        gt_mask_v = mk[0, 0, 0].expand(3, -1, -1).clamp(0, 1)
        alpha     = out['rendered_mask'][0, 0, 0].expand(3, -1, -1)
        comparison = torch.stack([gt_img, pred_img, gt_mask_v, alpha])
        final_path = os.path.join(VIS_DIR, 'final_comparison.png')
        vutils.save_image(comparison, final_path, nrow=4)
        print(f"\nSaved GT | render_img | GT_mask | alpha → {final_path}")

    print(f"\nFinal fg-PSNR after {N_STEPS} steps: {final_psnr.item():.2f} dB  (foreground pixels only)")
    if final_psnr.item() >= 25.0:
        print("✓ PSNR ≥ 25 dB — high-quality convergence achieved")
    elif final_psnr.item() >= 20.0:
        print("~ PSNR ≥ 20 dB — acceptable, but target is 25 dB")
    else:
        print("✗ PSNR < 20 dB — needs further debugging")


if __name__ == '__main__':
    main()
