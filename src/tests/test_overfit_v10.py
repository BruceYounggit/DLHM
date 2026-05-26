"""
Stage 0 overfit v10: Higher UV resolution (512×512 → ~180K Gaussians).

Key change: UV_RES 256 → 512, giving 4× more Gaussians for finer body coverage.
Everything else is identical to v4 (the best stable baseline at 21.00 dB):
  - Full-image white-bg L1 + mask×0.1
  - fg white-bg PSNR metric
  - DC SH warm-start from projected image colours
  - No position offsets (avoids colour-position coupling problems seen in v7-v9)

Motivation:
  v4 (UV=256, ~47K Gaussians) → 21.00 dB fg-PSNR
  Position fine-tuning (v7-v9) did NOT improve beyond v4; the coupling of
  colour and position optimization hurt convergence.
  UV resolution is the cleaner lever: more Gaussians → denser coverage →
  less white-background leakage into GT-fg regions → lower effective mask_loss.

Expected: fg-PSNR > 22 dB; target 25 dB.

Results saved to: /mnt/d/yunfei/LHM/DLHM/results/v8/
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import torch
import torch.nn.functional as F
import torchvision.utils as vutils
from omegaconf import OmegaConf
from src.models.d_lhm import DLHM, _apply_lbs_positions, _slice_smplx_t
from src.data.debug_dataset import DebugSingleSequenceDataset


CFG_PATH   = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT  = '/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09'
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
N_STEPS    = 3000
VIS_EVERY  = 100
VIS_DIR    = '/mnt/d/yunfei/LHM/DLHM/results/v8'
UV_RES     = 512   # 4× more Gaussians than v4 (256² → 512²)

SH_C0 = 0.28209479177387814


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
    """Project LBS-posed Gaussians onto image, bilinear-sample RGB, set DC SH."""
    images = batch['images']
    Ks     = batch['Ks']
    c2w    = batch['viewmats']
    B, _, _, _, H, W = images.shape

    smplx_0 = _slice_smplx_t(batch['smplx_params'], t=0)
    lbs_w, jt = model.smplx_utils.compute_lbs(smplx_0, model.uv_valid_mask, device)
    tpose = model.uv_xyz_lut[model.uv_valid_mask].unsqueeze(0).expand(B, -1, -1)
    posed = _apply_lbs_positions(tpose, lbs_w, jt, device)   # (B, N_gs, 3)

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
    colors  = sampled[:, :, 0, :].permute(0, 2, 1).mean(0)   # (N_gs, 3)
    model.direct_sh.data[:, 0, :] = ((colors - 0.5) / SH_C0).clamp(-10.0, 10.0)
    print(f"  Colour init: mean_rgb={colors.mean(0).tolist()}")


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
    cfg.training.learning_rate = 5e-4

    ds    = DebugSingleSequenceDataset(data_root=DATA_ROOT, num_frames=1, num_views=1, image_size=256)
    batch = collate_fn([ds[0]])
    batch = move_batch(batch, DEVICE)

    model = DLHM(cfg).to(DEVICE)
    N_gs  = int(model.uv_valid_mask.sum().item())
    print(f"\nN_gs = {N_gs:,}  (UV_RES={UV_RES}, {UV_RES**2//1000}K total UV points)")

    model.direct_log_opacity.data.fill_(-1.0)
    model.direct_log_scale.data.fill_(-2.5)

    print("Initialising DC SH from projected image colours...")
    with torch.no_grad():
        initialize_colors(model, batch, DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_STEPS)

    fg_ratio = batch['masks'].float().mean().item()
    print(f"Foreground pixel ratio: {fg_ratio*100:.1f}%")
    print(f"\nStarting {N_STEPS}-step overfit (UV_RES={UV_RES}, ~{N_gs//1000}K Gaussians)...")
    print(f"Results → {VIS_DIR}/\n")
    os.makedirs(VIS_DIR, exist_ok=True)
    t0 = time.time()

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
                fg_psnr   = compute_fg_psnr(out, batch)
                alpha_max = out['rendered_mask'].max().item()

            save_grid(out, batch, os.path.join(VIS_DIR, f'step_{step:04d}.png'))
            elapsed  = time.time() - t0
            loss_str = " ".join(f"{k}={v.item():.4f}" for k, v in loss_dict.items())
            print(f"  Step {step:4d} | loss={loss.item():.4f} | fg_psnr={fg_psnr.item():.2f}dB"
                  f" | α_max={alpha_max:.3f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.0f}s")
            print(f"    {loss_str}")

    with torch.no_grad():
        out     = model(batch)
        fg_psnr = compute_fg_psnr(out, batch)
        save_grid(out, batch, os.path.join(VIS_DIR, 'final_comparison.png'))
        print(f"\nFinal fg-PSNR after {N_STEPS} steps: {fg_psnr.item():.2f} dB")

    if fg_psnr.item() >= 25.0:
        print("✓ fg-PSNR ≥ 25 dB")
    elif fg_psnr.item() >= 21.0:
        print(f"~ fg-PSNR improved over 256-UV baseline (21.00 dB)")
    else:
        print("✗ fg-PSNR below 256-UV baseline — check memory / scale issues")


if __name__ == '__main__':
    main()
