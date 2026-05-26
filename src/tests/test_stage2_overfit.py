"""
Stage 2 full-sequence sliding-window overfit test.

Loads ALL 150 frames of 0012_09. Pre-computes encoder features once, then
randomly samples T-frame windows for training. Temporal fusion (avg-pool
by default) aggregates T frames → single canonical Gaussian → per-frame
LBS → per-frame rendering → per-frame loss.

Loss: L_rgb + w_ssim * L_ssim + 0.1 * L_mask

Usage (from LHM repo root):
    conda run -n diffuman4d python DLHM/src/tests/test_stage2_overfit.py \
        [--steps 3000] [--lr 5e-4] [--uv 256] [--feat 256] [--base_ch 32] \
        [--num_frames 4] [--total_frames 150] [--temporal_type avg_pool] \
        [--ssim_weight 0.1] [--vis_every 300] [--out DLHM/results/stage2/v5]
"""

import argparse
import csv
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import lpips
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

DEVICE   = 'cuda' if torch.cuda.is_available() else 'cpu'
CFG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT = '/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09'

# Lazy-initialized LPIPS model (AlexNet backbone, lightweight)
_lpips_fn = None


def _get_lpips():
    global _lpips_fn
    if _lpips_fn is None:
        _lpips_fn = lpips.LPIPS(net='alex').to(DEVICE)
    return _lpips_fn


# ---------------------------------------------------------------------------
# SSIM (pure PyTorch, matches Wang et al. 2004)
# ---------------------------------------------------------------------------

def _gaussian_k(size: int, sigma: float) -> torch.Tensor:
    """1D Gaussian kernel."""
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    return g


def _ssim_1ch(pred: torch.Tensor, gt: torch.Tensor,
              k_1d: torch.Tensor) -> torch.Tensor:
    """SSIM for single-channel (H,W) tensors. Returns scalar in [0,1]."""
    K1, K2 = 0.01, 0.03
    L = 1.0
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    k = k_1d.unsqueeze(-1) * k_1d.unsqueeze(-2)
    k = k.unsqueeze(0).unsqueeze(0).to(pred.device)
    pad = k.shape[-1] // 2

    pred = pred.unsqueeze(0).unsqueeze(0)
    gt   = gt.unsqueeze(0).unsqueeze(0)

    mu1 = F.conv2d(pred, k, padding=pad)
    mu2 = F.conv2d(gt,   k, padding=pad)

    mu1_sq, mu2_sq = mu1 ** 2, mu2 ** 2
    mu12 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, k, padding=pad) - mu1_sq
    sigma2_sq = F.conv2d(gt * gt, k, padding=pad) - mu2_sq
    sigma12   = F.conv2d(pred * gt, k, padding=pad) - mu12

    sigma1_sq = sigma1_sq.clamp(min=0)
    sigma2_sq = sigma2_sq.clamp(min=0)

    num = (2 * mu12 + C1) * (2 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = num / (den + 1e-8)

    return ssim_map.squeeze().mean()


def fg_ssim(pred_rgb: torch.Tensor, gt_rgb: torch.Tensor,
            gt_mask: torch.Tensor, k: torch.Tensor) -> float:
    """Foreground-masked SSIM on white-bg composite.
    pred_rgb, gt_rgb: (3, H, W), gt_mask: (1, H, W)"""
    mask = (gt_mask > 0.5).squeeze(0)
    gt_wb = gt_rgb * gt_mask + (1 - gt_mask)
    pred_masked = pred_rgb * mask + (1 - mask.float())
    gt_masked   = gt_wb * mask + (1 - mask.float())
    vals = [_ssim_1ch(pred_masked[c], gt_masked[c], k) for c in range(3)]
    return sum(vals) / 3.0


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def fg_psnr(pred_rgb, gt_rgb, gt_mask):
    """fg-PSNR for a single view."""
    mask  = (gt_mask > 0.5).squeeze(1)
    gt_wb = gt_rgb * gt_mask + (1 - gt_mask)
    mse = ((pred_rgb - gt_wb) ** 2)[mask.expand_as(pred_rgb)].mean()
    if mse < 1e-10:
        return 100.0
    return -10.0 * math.log10(mse.item())


def fg_lpips(pred_rgb, gt_rgb, gt_mask):
    """fg-LPIPS for a single view. Lower is better. Both inputs white-bg composited."""
    gt_wb = gt_rgb * gt_mask + (1 - gt_mask)
    lpips_fn = _get_lpips()
    dev = next(lpips_fn.parameters()).device
    return lpips_fn(pred_rgb.unsqueeze(0).to(dev),
                    gt_wb.unsqueeze(0).to(dev),
                    normalize=True).item()


def compute_all_metrics(pred_rgbs, gt_rgbs, gt_masks, ssim_k):
    """Compute fg-PSNR, fg-SSIM, and fg-LPIPS for all views x frames.
    Returns (mean_psnr, mean_ssim, per_frame_psnr, per_frame_ssim,
             mean_lpips, per_frame_lpips)"""
    pr = pred_rgbs.squeeze(0)
    gt = gt_rgbs.squeeze(0)
    gm = gt_masks.squeeze(0)
    V, T_ = pr.shape[0], pr.shape[1]

    all_psnr, all_ssim, all_lpips = [], [], []
    per_frame_psnr, per_frame_ssim, per_frame_lpips = [], [], []

    for t in range(T_):
        t_psnr, t_ssim, t_lpips = [], [], []
        for v in range(V):
            t_psnr.append(fg_psnr(pr[v:v+1, t], gt[v:v+1, t], gm[v:v+1, t]))
            t_ssim.append(fg_ssim(pr[v, t], gt[v, t], gm[v, t], ssim_k))
            t_lpips.append(fg_lpips(pr[v:v+1, t], gt[v:v+1, t], gm[v:v+1, t]))
        all_psnr.extend(t_psnr)
        all_ssim.extend(t_ssim)
        all_lpips.extend(t_lpips)
        per_frame_psnr.append(sum(t_psnr) / len(t_psnr))
        per_frame_ssim.append(sum(t_ssim) / len(t_ssim))
        per_frame_lpips.append(sum(t_lpips) / len(t_lpips))

    mean_psnr = sum(all_psnr) / len(all_psnr)
    mean_ssim = sum(all_ssim) / len(all_ssim)
    mean_lpips = sum(all_lpips) / len(all_lpips)
    return mean_psnr, mean_ssim, per_frame_psnr, per_frame_ssim, mean_lpips, per_frame_lpips


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------

def load_full_batch_cpu(ds):
    """Load entire sequence (all total_frames) as a single CPU batch."""
    item = ds[0]
    return {
        'images':    item['images'].unsqueeze(0),          # (1, V, total_T, 3, H, W)
        'masks':     item['masks'].unsqueeze(0),           # (1, V, total_T, 1, H, W)
        'Ks':        item['Ks'].unsqueeze(0),               # (1, V, 3, 3)
        'viewmats':  item['viewmats'].unsqueeze(0),         # (1, V, 4, 4)
        'smplx_params': {k: v.unsqueeze(0)                  # (1, total_T, D)
                         for k, v in item['smplx_params'].items()},
    }


def slice_window(batch_full_cpu, F_uv_cache_cpu, smplx_params_full,
                 start_idx, T, device):
    """Build a training batch for T-frame window starting at global start_idx.
    Returns dict with precomputed_F_uv_frames and all tensors on device."""
    return {
        'precomputed_F_uv_frames': [
            F_uv_cache_cpu[start_idx + t].to(device) for t in range(T)
        ],
        'images':    batch_full_cpu['images'][:, :, start_idx:start_idx+T].to(device),
        'masks':     batch_full_cpu['masks'][:, :, start_idx:start_idx+T].to(device),
        'Ks':        batch_full_cpu['Ks'].to(device),
        'viewmats':  batch_full_cpu['viewmats'].to(device),
        'smplx_params': {
            k: v[start_idx:start_idx+T].unsqueeze(0).to(device)
            for k, v in smplx_params_full.items()
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps',         type=int,   default=3000)
    parser.add_argument('--lr',            type=float, default=5e-4)
    parser.add_argument('--uv',            type=int,   default=256)
    parser.add_argument('--feat',          type=int,   default=256)
    parser.add_argument('--base_ch',       type=int,   default=32)
    parser.add_argument('--num_frames',    type=int,   default=4,
                        help='Window size T for temporal fusion')
    parser.add_argument('--total_frames',  type=int,   default=150,
                        help='Full sequence length to load from disk')
    parser.add_argument('--temporal_type', type=str,   default='avg_pool',
                        choices=['avg_pool', 'spatiotemporal_attention', 'temporal_conv3d'])
    parser.add_argument('--vis_frame',     type=str,   default='middle',
                        choices=['first', 'middle', 'last'],
                        help='Which frame in the window to visualize')
    parser.add_argument('--vis_every',     type=int,   default=300)
    parser.add_argument('--out',           type=str,   default='DLHM/results/stage2/v5')
    parser.add_argument('--fg_weight',     type=float, default=10.0)
    parser.add_argument('--ssim_weight',   type=float, default=0.1,
                        help='SSIM loss weight (0 = disable)')
    parser.add_argument('--seed',          type=int,   default=42,
                        help='Random seed for window sampling reproducibility')
    parser.add_argument('--multi_gpu',     action='store_true',
                        help='Wrap model in DataParallel across all visible GPUs')
    parser.add_argument('--bf16',          action='store_true', default=True,
                        help='Use bf16 autocast for forward pass (default: on)')

    args = parser.parse_args()
    assert args.total_frames >= args.num_frames, \
        f"total_frames ({args.total_frames}) must be >= num_frames ({args.num_frames})"

    random.seed(args.seed)
    os.makedirs(f'{args.out}/vis', exist_ok=True)

    from src.utils.vis_utils import save_vis_grid, save_loss_curve

    # ── SSIM kernel (shared across all SSIM computations) ─────────────────
    ssim_k = _gaussian_k(11, 1.5)

    # ── Config ────────────────────────────────────────────────────────────
    cfg = OmegaConf.load(CFG_PATH)
    cfg.training.stage              = 1
    cfg.model.uv_resolution         = args.uv
    cfg.model.feature_dim           = args.feat
    cfg.model.decoder.base_channels = args.base_ch
    cfg.model.temporal.enabled      = True
    cfg.model.temporal.type         = args.temporal_type
    cfg.debug.image_size            = 256
    cfg.debug.num_frames            = args.num_frames
    cfg.debug.num_views             = 4

    # ── Dataset (full sequence) ───────────────────────────────────────────
    from src.data.debug_dataset import DebugSingleSequenceDataset
    ds_full = DebugSingleSequenceDataset(
        data_root=DATA_ROOT, num_frames=args.total_frames,
        num_views=4, image_size=256,
    )

    # ── Load full batch on CPU ────────────────────────────────────────────
    print(f"[Data] Loading all {args.total_frames} frames to CPU...")
    batch_full_cpu = load_full_batch_cpu(ds_full)
    total_T = batch_full_cpu['images'].shape[2]
    img_mb = batch_full_cpu['images'].numel() * batch_full_cpu['images'].element_size() / 1024**2
    print(f"[Data] Full batch on CPU: {total_T} frames, {img_mb:.0f} MB images")

    # ── Model ─────────────────────────────────────────────────────────────
    from src.models.d_lhm import DLHM
    model    = DLHM(cfg).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")

    # ── Speed optimizations ───────────────────────────────────────────────
    torch.backends.cudnn.benchmark = True
    if args.multi_gpu and torch.cuda.device_count() > 1:
        gpu_ids = list(range(min(4, torch.cuda.device_count())))
        model = torch.nn.DataParallel(model, device_ids=gpu_ids)
        print(f"[INFO] DataParallel on GPUs: {gpu_ids}")

    T = args.num_frames
    V = 4
    H = W = 256
    print(f"UV={args.uv}, feat={args.feat}, base_ch={args.base_ch}, "
          f"V={V}, T_window={T}, total_frames={total_T}, temporal={args.temporal_type}, "
          f"ssim_weight={args.ssim_weight}")
    print(f"Starting {args.steps}-step Stage 2 sliding-window overfit -> {args.out}")

    # ── Pre-compute UV features for ALL frames (encoder-only pass) ────────
    print(f"[Cache] Pre-computing UV features for ALL {total_T} frames "
          f"(_encoder_only, no rendering)...")
    batch_gpu = {k: v.to(DEVICE) for k, v in batch_full_cpu.items()
                 if k not in ('smplx_params',)}
    batch_gpu['smplx_params'] = {k: v.to(DEVICE) for k, v
                                 in batch_full_cpu['smplx_params'].items()}
    batch_gpu['_encoder_only'] = True

    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
            out_enc = model(batch_gpu)
    t1.record()
    torch.cuda.synchronize()
    cache_ms = t0.elapsed_time(t1)

    # Store per-frame features on CPU
    F_uv_cache_cpu = [
        out_enc['F_uv_frames'][:, t].detach().clone().cpu()
        for t in range(total_T)
    ]
    total_mb = sum(p.numel() * p.element_size() for p in F_uv_cache_cpu) / 1024**2
    del batch_gpu, out_enc
    torch.cuda.empty_cache()
    print(f"[Cache] Cached {total_T} per-frame UV features in {cache_ms:.0f}ms "
          f"({total_mb:.1f} MB CPU)")

    # Store smplx_params on CPU for window slicing (strip batch dim)
    smplx_params_full = {k: v[0].cpu() for k, v
                         in batch_full_cpu['smplx_params'].items()}

    # ── Optimizer ─────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps,
    )

    # ── CSV logging ───────────────────────────────────────────────────────
    csv_path = f'{args.out}/psnr_curve.csv'
    csv_fields = (['step', 'window_start']
                  + ['fg_psnr', 'fg_ssim', 'fg_lpips']
                  + [f'psnr_t{t}' for t in range(T)]
                  + [f'ssim_t{t}' for t in range(T)]
                  + [f'lpips_t{t}' for t in range(T)]
                  + ['rgb_loss', 'ssim_loss', 'mask_loss', 'loss'])
    csv_file   = open(csv_path, 'w', newline='')
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()

    log_rows = []
    max_start = total_T - T  # 146 for T=4, total=150

    # Determine which local frame index to visualize
    if args.vis_frame == 'first':
        vis_t_local = 0
    elif args.vis_frame == 'last':
        vis_t_local = T - 1
    else:
        vis_t_local = T // 2

    for step in range(args.steps + 1):
        # ── Random window sampling ────────────────────────────────────────
        start_idx = random.randint(0, max_start)
        batch = slice_window(batch_full_cpu, F_uv_cache_cpu, smplx_params_full,
                             start_idx, T, DEVICE)
        global_frame = start_idx + vis_t_local

        optimizer.zero_grad()

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
            out = model(batch)
        pred_rgbs  = out['rendered']       # (1, V, T, 3, H, W)
        pred_masks = out['rendered_mask']  # (1, V, T, 1, H, W)
        gt_rgbs    = batch['images']
        gt_masks   = batch['masks']

        # ---- RGB loss (weighted L1, fg-weighted) ----
        gt_wb  = gt_rgbs * gt_masks + (1 - gt_masks)
        weight = torch.where(gt_masks > 0.5,
                             torch.full_like(gt_masks, args.fg_weight),
                             torch.ones_like(gt_masks))
        rgb_loss = (pred_rgbs - gt_wb).abs().mul(weight.expand_as(pred_rgbs)).mean()

        # ---- SSIM loss (foreground-masked, white-bg) ----
        if args.ssim_weight > 0:
            ssim_vals = []
            for t in range(T):
                for v in range(V):
                    ssim_vals.append(fg_ssim(
                        pred_rgbs[0, v, t], gt_rgbs[0, v, t],
                        gt_masks[0, v, t], ssim_k))
            ssim_mean = sum(ssim_vals) / len(ssim_vals)
            ssim_loss = 1.0 - ssim_mean
        else:
            ssim_loss = torch.tensor(0.0, device=DEVICE)

        # ---- Mask loss ----
        mask_loss = F.l1_loss(pred_masks, gt_masks.float())

        loss = rgb_loss + args.ssim_weight * ssim_loss + 0.1 * mask_loss

        if step > 0:
            if step == 1:
                print(f"[DEBUG] pred_rgbs requires_grad={pred_rgbs.requires_grad}, "
                      f"grad_fn={pred_rgbs.grad_fn}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        # ── Logging ───────────────────────────────────────────────────────
        if step % 100 == 0 or (step > 0 and step % args.vis_every == 0):
            with torch.no_grad():
                psnr_mean, ssim_mean, per_t_psnr, per_t_ssim, lpips_mean, per_t_lpips = \
                    compute_all_metrics(pred_rgbs, gt_rgbs, gt_masks, ssim_k)
            lr_now = scheduler.get_last_lr()[0] if step > 0 else args.lr
            pf_str = ' '.join(f't{t}={per_t_psnr[t]:.1f}' for t in range(T))
            sf_str = ' '.join(f't{t}={per_t_ssim[t]:.3f}' for t in range(T))
            lf_str = ' '.join(f't{t}={per_t_lpips[t]:.4f}' for t in range(T))
            print(f"  Step {step:4d} | win=[{start_idx}:{start_idx+T}] "
                  f"gf={global_frame:03d} | loss={loss.item():.4f} | "
                  f"PSNR={psnr_mean:.2f}dB [{pf_str}]"
                  f" | SSIM={ssim_mean:.4f} [{sf_str}]"
                  f" | LPIPS={lpips_mean:.4f} [{lf_str}]"
                  f" | rgb={rgb_loss.item():.4f} ssim={ssim_loss.item():.4f}"
                  f" mask={mask_loss.item():.4f} | lr={lr_now:.2e}")

            ssim_mean_f = ssim_mean.item() if isinstance(ssim_mean, torch.Tensor) else ssim_mean
            ssim_loss_f = ssim_loss.item() if isinstance(ssim_loss, torch.Tensor) else ssim_loss
            row = {'step': step, 'window_start': start_idx,
                   'fg_psnr': psnr_mean, 'fg_ssim': ssim_mean_f,
                   'fg_lpips': lpips_mean,
                   **{f'psnr_t{t}': per_t_psnr[t] for t in range(T)},
                   **{f'ssim_t{t}': per_t_ssim[t].item() if isinstance(per_t_ssim[t], torch.Tensor) else per_t_ssim[t]
                      for t in range(T)},
                   **{f'lpips_t{t}': per_t_lpips[t] for t in range(T)},
                   'rgb_loss': rgb_loss.item(),
                   'ssim_loss': ssim_loss_f,
                   'mask_loss': mask_loss.item(),
                   'loss': loss.item()}
            if not log_rows or log_rows[-1]['step'] != step:
                log_rows.append(row)
                csv_writer.writerow(row)
                csv_file.flush()

        # ── Vis checkpoint (single current frame, tagged by global index) ─
        if step % args.vis_every == 0:
            with torch.no_grad():
                save_vis_grid(step, args.out,
                              pred_rgbs[:, :, vis_t_local].detach(),
                              pred_masks[:, :, vis_t_local].detach(),
                              gt_rgbs[:, :, vis_t_local],
                              gt_masks[:, :, vis_t_local], stage=2,
                              tag=f'_gframe{global_frame:03d}',
                              Ks=batch['Ks'][0],
                              viewmats=batch['viewmats'][0])
                save_loss_curve(log_rows, args.out,
                                title=f'Stage 2 sliding-window '
                                      f'({args.temporal_type}, T={T}, '
                                      f'total={total_T}, '
                                      f'ssim_w={args.ssim_weight}) — {args.out}')

    csv_file.close()

    # ── Final evaluation (average over 10 random windows) ─────────────────
    print("\n[Final] Evaluating on 10 random windows...")
    all_final_psnr, all_final_ssim, all_final_lpips = [], [], []
    final_start = 0
    with torch.no_grad():
        for _ in range(10):
            si = random.randint(0, max_start)
            b = slice_window(batch_full_cpu, F_uv_cache_cpu,
                             smplx_params_full, si, T, DEVICE)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
                out_f = model(b)
            p, s, _, _, l, _ = compute_all_metrics(
                out_f['rendered'], b['images'], b['masks'], ssim_k)
            all_final_psnr.append(p)
            all_final_ssim.append(s)
            all_final_lpips.append(l)
            final_start = si

    final_psnr = sum(all_final_psnr) / len(all_final_psnr)
    final_ssim = sum(all_final_ssim) / len(all_final_ssim)
    final_lpips = sum(all_final_lpips) / len(all_final_lpips)

    # Save one final vis from the last evaluated window
    gf = final_start + vis_t_local
    save_vis_grid(args.steps, args.out,
                  out_f['rendered'][:, :, vis_t_local],
                  out_f['rendered_mask'][:, :, vis_t_local],
                  b['images'][:, :, vis_t_local],
                  b['masks'][:, :, vis_t_local], stage=2,
                  tag=f'_gframe{gf:03d}',
                  Ks=b['Ks'][0],
                  viewmats=b['viewmats'][0])
    save_loss_curve(log_rows, args.out,
                    title=f'Stage 2 sliding-window '
                          f'({args.temporal_type}, T={T}, '
                          f'total={total_T}, '
                          f'ssim_w={args.ssim_weight}) — {args.out}')

    print(f"\n{'='*60}")
    print(f"Stage 2 sliding-window result (avg over 10 windows):")
    print(f"  Mean fg-PSNR:  {final_psnr:.2f} dB")
    print(f"  Mean fg-SSIM:  {final_ssim:.4f}")
    print(f"  Mean fg-LPIPS: {final_lpips:.4f}")
    print(f"Config: T_window={T}, total_frames={total_T}, "
          f"temporal={args.temporal_type}, ssim_weight={args.ssim_weight}")
    print(f"{'='*60}")
    print(f"Saved to {args.out}/vis/")


if __name__ == '__main__':
    main()
