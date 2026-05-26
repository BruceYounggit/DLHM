"""
Stage 2 single-identity multi-frame dynamic avatar overfit on MVHumanNet++.

Loads ALL frames of one MVHumanNet++ sequence. Pre-computes encoder features once,
then randomly samples T-frame windows for training with temporal fusion + dynamic
deformation + rigidity-weighted regularization + temporal losses.

Usage (from LHM repo root):
    conda run -n diffuman4d python DLHM/src/tests/test_stage2_mvhpp.py \
        [--steps 3000] [--lr 5e-4] [--uv 256] [--feat 256] [--base_ch 32] \
        [--num_frames 8] [--temporal_type avg_pool] \
        [--vis_every 300] [--out DLHM/results/stage2/v1]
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

CFG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT = '/mnt/d/Datasets/MVHumanNet++/mvhumannet++_10demo/main'


# ---------------------------------------------------------------------------
# SSIM helpers
# ---------------------------------------------------------------------------

def _gaussian_k(size: int, sigma: float) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    return g


def _ssim_map(pred: torch.Tensor, gt: torch.Tensor,
              k_1d: torch.Tensor) -> torch.Tensor:
    """Per-pixel SSIM map (1, 1, H, W)."""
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
    return num / (den + 1e-8)  # (1, 1, H, W)


def fg_ssim(pred_rgb: torch.Tensor, gt_rgb: torch.Tensor,
            gt_mask: torch.Tensor, k: torch.Tensor) -> float:
    """Foreground-only SSIM: average SSIM map over foreground pixels only."""
    mask = (gt_mask > 0.5).squeeze(0)  # (H, W) bool
    gt_wb   = gt_rgb * gt_mask + (1 - gt_mask)
    pred_wb = pred_rgb * gt_mask + (1 - gt_mask)
    vals = []
    for c in range(3):
        smap = _ssim_map(pred_wb[c], gt_wb[c], k).squeeze()  # (H, W)
        vals.append(smap[mask].mean())
    return (sum(vals) / 3.0).item()


# ---------------------------------------------------------------------------
# LPIPS helpers
# ---------------------------------------------------------------------------

_lpips_fn = None
_lpips_net = None
_lpips_device = None


def _get_lpips(net='alex', device='cuda'):
    global _lpips_fn, _lpips_net, _lpips_device
    if _lpips_fn is None or _lpips_net != net or _lpips_device != device:
        _lpips_fn = lpips.LPIPS(net=net).to(device)
        _lpips_net = net
        _lpips_device = device
    return _lpips_fn


def fg_lpips_allviews(pred_rgbs, gt_rgbs, gt_masks, net='alex', device='cuda'):
    """Foreground LPIPS averaged over all views and frames. Both inputs white-bg."""
    B, V, T = pred_rgbs.shape[:3]
    lpips_fn = _get_lpips(net, device)
    dev = next(lpips_fn.parameters()).device
    vals = []
    for t in range(T):
        for v in range(V):
            pred = pred_rgbs[0, v, t]       # (3, H, W) white-bg rendered
            gt   = gt_rgbs[0, v, t]
            mask = gt_masks[0, v, t]
            gt_wb = gt * mask + (1 - mask)
            vals.append(lpips_fn(pred.unsqueeze(0).to(dev),
                                 gt_wb.unsqueeze(0).to(dev),
                                 normalize=True).item())
    return sum(vals) / len(vals), vals


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def fg_psnr(pred_rgb, gt_rgb, gt_mask):
    mask  = (gt_mask > 0.5).squeeze(1)
    gt_wb = gt_rgb * gt_mask + (1 - gt_mask)
    mse = ((pred_rgb - gt_wb) ** 2)[mask.expand_as(pred_rgb)].mean()
    if mse < 1e-10:
        return 100.0
    return -10.0 * math.log10(mse.item())


def compute_all_metrics(pred_rgbs, gt_rgbs, gt_masks, ssim_k):
    """Compute fg-PSNR and fg-SSIM for all views x frames."""
    pr = pred_rgbs.squeeze(0)
    gt = gt_rgbs.squeeze(0)
    gm = gt_masks.squeeze(0)
    V, T_ = pr.shape[0], pr.shape[1]

    all_psnr, all_ssim = [], []
    per_frame_psnr, per_frame_ssim = [], []

    for t in range(T_):
        t_psnr, t_ssim = [], []
        for v in range(V):
            t_psnr.append(fg_psnr(pr[v:v+1, t], gt[v:v+1, t], gm[v:v+1, t]))
            t_ssim.append(fg_ssim(pr[v, t], gt[v, t], gm[v, t], ssim_k))
        all_psnr.extend(t_psnr)
        all_ssim.extend(t_ssim)
        per_frame_psnr.append(sum(t_psnr) / len(t_psnr))
        per_frame_ssim.append(sum(t_ssim) / len(t_ssim))

    mean_psnr = sum(all_psnr) / len(all_psnr)
    mean_ssim = sum(all_ssim) / len(all_ssim)
    return mean_psnr, mean_ssim, per_frame_psnr, per_frame_ssim


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------

def load_full_batch_cpu(ds, seq_idx=0):
    """Load entire sequence as a single CPU batch."""
    item = ds[seq_idx]
    return {
        'images':    item['images'].unsqueeze(0),          # (1, V, total_T, 3, H, W)
        'masks':     item['masks'].unsqueeze(0),
        'Ks':        item['Ks'].unsqueeze(0),
        'viewmats':  item['viewmats'].unsqueeze(0),
        'smplx_params': {k: v.unsqueeze(0)
                         for k, v in item['smplx_params'].items()},
    }


def slice_window(batch_full_cpu, F_uv_cache_cpu, smplx_params_full,
                 start_idx, T, device):
    """Build a training batch for T-frame window starting at start_idx."""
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
    parser.add_argument('--num_frames',    type=int,   default=8,
                        help='Window size T for temporal fusion')
    parser.add_argument('--num_views',     type=int,   default=4)
    parser.add_argument('--temporal_type', type=str,   default='avg_pool',
                        choices=['avg_pool', 'spatiotemporal_attention', 'temporal_conv3d'])
    parser.add_argument('--vis_frame',     type=str,   default='middle',
                        choices=['first', 'middle', 'last'])
    parser.add_argument('--vis_every',     type=int,   default=300)
    parser.add_argument('--out',           type=str,   default='DLHM/results/stage2/v1_mvhpp')
    parser.add_argument('--fg_weight',     type=float, default=10.0)
    parser.add_argument('--ssim_weight',   type=float, default=0.1)
    parser.add_argument('--seed',          type=int,   default=42)
    parser.add_argument('--bf16',          action=argparse.BooleanOptionalAction, default=True,
                        help='Use bf16 autocast (default: on). Use --no-bf16 for fp32.')
    parser.add_argument('--seq',           type=str,   default='100831',
                        help='MVHumanNet++ sequence ID for overfit')
    parser.add_argument('--gpu',           type=int,   default=1,
                        help='GPU device ID (default: 1 to avoid contention)')
    parser.add_argument('--cache_chunk',   type=int,   default=8,
                        help='Frames per chunk during encoder pre-computation (avoids OOM)')

    # ── Progressive iteration args ──
    parser.add_argument('--load_ckpt',     type=str,   default=None,
                        help='Load checkpoint to continue training')
    parser.add_argument('--deform_hidden', type=int,   default=256,
                        help='DynamicDeformNet hidden dim')
    parser.add_argument('--deform_layers', type=int,   default=5,
                        help='DynamicDeformNet num layers')
    parser.add_argument('--max_offset_cm', type=float, default=2.0,
                        help='Max deformation offset in cm')
    parser.add_argument('--vel_weight',    type=float, default=0.05,
                        help='Velocity smoothness loss weight')
    parser.add_argument('--accel_weight',  type=float, default=0.02,
                        help='Acceleration smoothness loss weight')
    parser.add_argument('--rigidity_entropy_weight', type=float, default=0.0,
                        help='Rigidity entropy regularization (pushes toward 0/1)')
    parser.add_argument('--lpips_weight',   type=float, default=0.0,
                        help='LPIPS perceptual loss weight (0=disabled)')
    parser.add_argument('--lpips_net',      type=str,   default='alex',
                        choices=['alex', 'vgg'],
                        help='LPIPS backbone network')

    # ── v9 multi-phase args ──
    parser.add_argument('--phase',         type=str,   default='single',
                        choices=['single', 'pretrain', 'finetune'],
                        help='Training phase: single (one seq), pretrain (multi-seq), '
                             'finetune (one seq from checkpoint)')
    parser.add_argument('--seqs',          type=str,   nargs='+', default=None,
                        help='Multi-sequence training: space-separated sequence IDs '
                             '(e.g. --seqs 100831 100832 100833). Default: all 7 train seqs')
    parser.add_argument('--val_seqs',      type=str,   nargs='+', default=None,
                        help='Validation sequences (default: 100838 100839 100840)')
    parser.add_argument('--val_every',     type=int,   default=500,
                        help='Validate every N steps in pretrain mode (0=disabled)')

    args = parser.parse_args()

    DEVICE = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    random.seed(args.seed)
    os.makedirs(f'{args.out}/vis', exist_ok=True)

    from src.utils.vis_utils import save_vis_grid, save_loss_curve

    ssim_k = _gaussian_k(11, 1.5)

    # ── Config ────────────────────────────────────────────────────────────
    cfg = OmegaConf.load(CFG_PATH)
    cfg.training.stage              = 1
    cfg.model.uv_resolution         = args.uv
    cfg.model.feature_dim           = args.feat
    cfg.model.decoder.base_channels = args.base_ch
    cfg.model.temporal.enabled      = True
    cfg.model.temporal.type         = args.temporal_type
    cfg.model.deformation.enabled   = True
    cfg.model.deformation.max_offset_cm = args.max_offset_cm
    cfg.model.deformation.hidden_dim    = args.deform_hidden
    cfg.model.deformation.num_layers    = args.deform_layers
    cfg.debug.image_size            = 256
    cfg.debug.num_frames            = args.num_frames
    cfg.debug.num_views             = args.num_views

    # ── Phase-dependent data setup ────────────────────────────────────────
    from src.data.mvhumannetpp import MVHumanNetppDataset

    T = args.num_frames
    V = args.num_views

    # Determine sequence lists per phase
    if args.phase == 'pretrain':
        train_seqs = args.seqs if args.seqs else [
            '100831', '100832', '100833', '100834', '100835', '100836', '100837']
        val_seqs = args.val_seqs if args.val_seqs else ['100838', '100839', '100840']
    elif args.phase in ('single', 'finetune'):
        train_seqs = [args.seq]
        val_seqs = []
    else:
        raise ValueError(f"Unknown phase: {args.phase}")

    # ── Create training dataset (for metadata + on-the-fly loading in pretrain) ──
    ds_train = MVHumanNetppDataset(
        data_root=DATA_ROOT, num_frames=T,
        num_views=V, image_size=256,
        sequence_ids=train_seqs, split='train',
    )

    # Per-sequence metadata
    seq_meta = {}
    for sid in train_seqs:
        n_frames = ds_train._seq_n_frames[sid]
        seq_meta[sid] = {
            'n_frames': n_frames,
            'max_start': n_frames - T,
        }

    if args.phase == 'pretrain':
        total_windows = sum(m['max_start'] + 1 for m in seq_meta.values())
        print(f"[Data] Pretrain: {len(train_seqs)} train seqs, "
              f"~{total_windows} total windows")
        # Create val dataset for periodic evaluation
        if val_seqs:
            ds_val = MVHumanNetppDataset(
                data_root=DATA_ROOT, num_frames=T,
                num_views=V, image_size=256,
                sequence_ids=val_seqs, split='val',
            )
            seq_meta_val = {}
            for sid in val_seqs:
                seq_meta_val[sid] = {
                    'n_frames': ds_val._seq_n_frames.get(sid, 0),
                    'max_start': ds_val._seq_n_frames.get(sid, 0) - T,
                }
        else:
            ds_val = None
            seq_meta_val = {}
        batch_full_cpu = None
        F_uv_cache_cpu = None
        smplx_params_full = None
        max_start = None
        total_frames_avail = None

    else:  # single or finetune
        sid = args.seq
        total_frames_avail = seq_meta[sid]['n_frames']
        max_start = seq_meta[sid]['max_start']
        total_T = max_start + 1
        print(f"[Data] seq={sid}: {total_frames_avail} frames, "
              f"{total_T} valid start positions")

        # Load full batch: use num_frames=total_frames_avail to get ALL frames
        ds_full = MVHumanNetppDataset(
            data_root=DATA_ROOT, num_frames=total_frames_avail,
            num_views=V, image_size=256,
            sequence_ids=[sid], split='train',
        )
        batch_full_cpu = load_full_batch_cpu(ds_full, seq_idx=0)
        img_mb = (batch_full_cpu['images'].numel()
                  * batch_full_cpu['images'].element_size() / 1024**2)
        print(f"[Data] Full batch on CPU: {total_frames_avail} frames, "
              f"{img_mb:.0f} MB images")

    # ── Model ─────────────────────────────────────────────────────────────
    from src.models.d_lhm import DLHM
    model    = DLHM(cfg).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")

    # ── Load checkpoint if provided ──────────────────────────────────────
    if args.load_ckpt and os.path.exists(args.load_ckpt):
        ckpt = torch.load(args.load_ckpt, map_location=DEVICE, weights_only=True)
        # Filter out UV-resolution-dependent keys (regenerated per resolution)
        model_shapes = {k: v.shape for k, v in model.state_dict().items()}
        filtered_ckpt = {}
        skipped = []
        for k, v in ckpt.items():
            if k in model_shapes and v.shape != model_shapes[k]:
                skipped.append(k)
            else:
                filtered_ckpt[k] = v
        if skipped:
            print(f"[Load] Skipped {len(skipped)} shape-mismatched keys (UV LUT etc): {skipped}")
        missing, unexpected = model.load_state_dict(filtered_ckpt, strict=False)
        if missing:
            print(f"[Load] Missing keys: {len(missing)} (e.g. {missing[:3]})")
        if unexpected:
            print(f"[Load] Unexpected keys: {len(unexpected)} (e.g. {unexpected[:3]})")
        print(f"[Load] Checkpoint loaded from {args.load_ckpt}")
    elif args.load_ckpt:
        print(f"[WARN] Checkpoint not found: {args.load_ckpt}, starting fresh")

    torch.backends.cudnn.benchmark = True

    H = W = 256
    total_frames_str = str(total_frames_avail) if total_frames_avail else 'on-the-fly'
    print(f"Phase={args.phase}, UV={args.uv}, feat={args.feat}, base_ch={args.base_ch}, "
          f"V={V}, T_window={T}, total_frames={total_frames_str}, "
          f"temporal={args.temporal_type}, deform=on, "
          f"deform_layers={args.deform_layers}, deform_hidden={args.deform_hidden}, "
          f"max_offset={args.max_offset_cm}cm, "
          f"vel_w={args.vel_weight}, accel_w={args.accel_weight}")
    print(f"Starting {args.steps}-step Stage 2 -> {args.out}")

    # ── Pre-compute UV feature cache (single/finetune only) ──────────────
    if args.phase in ('single', 'finetune'):
        print(f"[Cache] Pre-computing UV features for {total_frames_avail} frames "
              f"in chunks of {args.cache_chunk}...")
        F_uv_cache_cpu = []
        dev = torch.device(DEVICE)
        t_start = torch.cuda.Event(enable_timing=True)
        t_end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(dev):
            t_start.record()

        for chunk_start in range(0, total_frames_avail, args.cache_chunk):
            chunk_end = min(chunk_start + args.cache_chunk, total_frames_avail)
            chunk_batch = {
                'images':    batch_full_cpu['images'][:, :, chunk_start:chunk_end].to(DEVICE),
                'masks':     batch_full_cpu['masks'][:, :, chunk_start:chunk_end].to(DEVICE),
                'Ks':        batch_full_cpu['Ks'].to(DEVICE),
                'viewmats':  batch_full_cpu['viewmats'].to(DEVICE),
                'smplx_params': {
                    k: v[:, chunk_start:chunk_end].to(DEVICE)
                    for k, v in batch_full_cpu['smplx_params'].items()
                },
                '_encoder_only': True,
            }
            with torch.no_grad():
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
                    out_chunk = model(chunk_batch)
            chunk_T = chunk_end - chunk_start
            for t in range(chunk_T):
                F_uv_cache_cpu.append(
                    out_chunk['F_uv_frames'][:, t].detach().clone().cpu())
            del chunk_batch, out_chunk
            with torch.cuda.device(dev):
                torch.cuda.empty_cache()

        with torch.cuda.device(dev):
            t_end.record()
            t_end.synchronize()
        cache_ms = t_start.elapsed_time(t_end)
        total_mb = sum(p.numel() * p.element_size() for p in F_uv_cache_cpu) / 1024**2
        print(f"[Cache] Cached {len(F_uv_cache_cpu)} per-frame UV features "
              f"in {cache_ms:.0f}ms ({total_mb:.1f} MB CPU)")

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
                  + ['fg_psnr', 'fg_ssim']
                  + [f'psnr_t{t}' for t in range(T)]
                  + [f'ssim_t{t}' for t in range(T)]
                  + ['rgb_loss', 'ssim_loss', 'mask_loss',
                     'vel_loss', 'accel_loss', 'offset_loss',
                     'lpips_loss', 'rigidity_entropy', 'loss'])
    csv_file   = open(csv_path, 'w', newline='')
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()

    log_rows = []
    best_psnr = -float('inf')
    latest_path = f'{args.out}/model_latest.pt'
    best_path   = f'{args.out}/model_best.pt'

    if args.vis_frame == 'first':
        vis_t_local = 0
    elif args.vis_frame == 'last':
        vis_t_local = T - 1
    else:
        vis_t_local = T // 2

    for step in range(args.steps + 1):
        if args.phase == 'pretrain':
            # Pick random sequence + window, load on-the-fly, encode inline
            sid = random.choice(train_seqs)
            meta = seq_meta[sid]
            start_idx = random.randint(0, meta['max_start'])
            # Random cameras for each step (data augmentation)
            cam_idx = random.sample(range(16), V)
            cam_ids = [f'cam_{i:02d}' for i in cam_idx]
            window = ds_train.get_specific_window(sid, start_idx, T, cam_ids)
            batch = {
                'images':       window['images'].unsqueeze(0).to(DEVICE),
                'masks':        window['masks'].unsqueeze(0).to(DEVICE),
                'Ks':           window['Ks'].unsqueeze(0).to(DEVICE),
                'viewmats':     window['viewmats'].unsqueeze(0).to(DEVICE),
                'smplx_params': {k: v.unsqueeze(0).to(DEVICE)
                                 for k, v in window['smplx_params'].items()},
            }
            # No precomputed_F_uv_frames → model runs encoder forward pass inline
            global_frame = start_idx + vis_t_local
            global_seq = sid
        else:
            # single / finetune: pre-cached encoder features
            start_idx = random.randint(0, max_start)
            batch = slice_window(batch_full_cpu, F_uv_cache_cpu,
                                 smplx_params_full, start_idx, T, DEVICE)
            global_frame = start_idx + vis_t_local
            global_seq = args.seq

        optimizer.zero_grad()

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
            out = model(batch)
        pred_rgbs  = out['rendered']
        pred_masks = out['rendered_mask']
        gt_rgbs    = batch['images']
        gt_masks   = batch['masks']

        # ---- RGB loss (fg-weighted L1) ----
        gt_wb  = gt_rgbs * gt_masks + (1 - gt_masks)
        weight = torch.where(gt_masks > 0.5,
                             torch.full_like(gt_masks, args.fg_weight),
                             torch.ones_like(gt_masks))
        rgb_loss = (pred_rgbs - gt_wb).abs().mul(weight.expand_as(pred_rgbs)).mean()

        # ---- SSIM loss ----
        if args.ssim_weight > 0:
            ssim_vals = []
            for t in range(T):
                for v in range(V):
                    ssim_vals.append(fg_ssim(
                        pred_rgbs[0, v, t], gt_rgbs[0, v, t],
                        gt_masks[0, v, t], ssim_k))
            ssim_mean = sum(ssim_vals) / len(ssim_vals)
            ssim_loss = torch.tensor(1.0 - ssim_mean, device=DEVICE)
        else:
            ssim_loss = torch.tensor(0.0, device=DEVICE)

        # ---- Mask loss ----
        mask_loss = F.l1_loss(pred_masks, gt_masks.float())

        # ---- Temporal velocity/accel losses (from model's internal computation) ----
        vel_loss = torch.tensor(0.0, device=DEVICE)
        accel_loss = torch.tensor(0.0, device=DEVICE)
        if out.get('delta_mu') is not None:
            delta_mu = out['delta_mu']  # (B, T-1, N_gs, 3)
            if delta_mu.shape[1] >= 1:
                vel_loss = (delta_mu ** 2).mean()
            if delta_mu.shape[1] >= 2:
                v = delta_mu[:, 1:] - delta_mu[:, :-1]
                accel_loss = (v ** 2).mean()

        # ---- Canonical gaussians (used by rigidity losses) ----
        canon = out['canonical_gaussians']
        mesh_pos = model.uv_xyz_lut[model.uv_valid_mask].unsqueeze(0).to(DEVICE)

        # ---- Rigidity entropy regularization (push toward 0/1 extremes) ----
        rigidity_entropy_loss = torch.tensor(0.0, device=DEVICE)
        if canon.rigidity_score is not None and args.rigidity_entropy_weight > 0:
            r = canon.rigidity_score.squeeze(-1).clamp(1e-6, 1 - 1e-6)  # (B, N_gs)
            H = -(r * torch.log(r) + (1 - r) * torch.log(1 - r))
            rigidity_entropy_loss = H.mean()

        # ---- Rigidity-weighted canonical offset ----
        offset_sq = ((canon.means - mesh_pos) ** 2).mean()
        if canon.rigidity_score is not None:
            rig = canon.rigidity_score.squeeze(-1)
            offset_loss = (rig * ((canon.means - mesh_pos) ** 2).mean(dim=-1)).mean() + 0.01 * rig.mean()
        else:
            offset_loss = offset_sq

        loss = (rgb_loss + args.ssim_weight * ssim_loss + 0.1 * mask_loss
                + args.vel_weight * vel_loss + args.accel_weight * accel_loss
                + 0.001 * offset_loss
                + args.rigidity_entropy_weight * rigidity_entropy_loss)

        # ---- LPIPS perceptual loss ----
        lpips_loss = torch.tensor(0.0, device=DEVICE)
        if args.lpips_weight > 0:
            lpips_mean, _ = fg_lpips_allviews(
                pred_rgbs, gt_rgbs, gt_masks,
                net=args.lpips_net, device=DEVICE,
            )
            lpips_loss = torch.tensor(lpips_mean, device=DEVICE)
            loss = loss + args.lpips_weight * lpips_loss
            lpips_loss_val = lpips_mean
        else:
            lpips_loss_val = 0.0

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"  [WARN] Step {step}: loss is NaN/inf, skipping backward")
            optimizer.zero_grad()
            # Reload clean state from latest checkpoint if available, else skip
            if os.path.exists(latest_path):
                ckpt = torch.load(latest_path, map_location=DEVICE, weights_only=True)
                model.load_state_dict(ckpt)
                print(f"  [WARN] Restored model from {latest_path}")
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        # Capture loss values before freeing the graph
        loss_val = loss.item()
        rgb_val = rgb_loss.item()
        ssim_val = ssim_loss.item() if isinstance(ssim_loss, torch.Tensor) else ssim_loss
        mask_val = mask_loss.item()
        vel_val = vel_loss.item()
        accel_val = accel_loss.item()
        off_val = offset_loss.item()
        re_val = rigidity_entropy_loss.item()
        lpips_val = lpips_loss_val.item() if isinstance(lpips_loss_val, torch.Tensor) else lpips_loss_val
        del loss, rgb_loss, ssim_loss, mask_loss, vel_loss, accel_loss
        del offset_loss, rigidity_entropy_loss, offset_sq, lpips_loss

        # ── Logging ───────────────────────────────────────────────────────
        if step % 100 == 0 or (step > 0 and step % args.vis_every == 0):
            with torch.no_grad():
                psnr_mean, ssim_mean, per_t_psnr, per_t_ssim = \
                    compute_all_metrics(pred_rgbs, gt_rgbs, gt_masks, ssim_k)
            lr_now = scheduler.get_last_lr()[0] if step > 0 else args.lr
            pf_str = ' '.join(f't{t}={per_t_psnr[t]:.1f}' for t in range(T))
            sf_str = ' '.join(f't{t}={per_t_ssim[t]:.3f}' for t in range(T))
            seq_str = f" seq={global_seq}" if args.phase == 'pretrain' else ""
            print(f"  Step {step:4d} | win=[{start_idx}:{start_idx+T}] "
                  f"gf={global_frame:03d}{seq_str} | loss={loss_val:.4f} | "
                  f"PSNR={psnr_mean:.2f}dB [{pf_str}]"
                  f" | SSIM={ssim_mean:.4f} [{sf_str}]"
                  f" | rgb={rgb_val:.4f} ssim={ssim_val:.4f}"
                  f" mask={mask_val:.4f}"
                  f" vel={vel_val:.4f} accel={accel_val:.4f}"
                  f" off={off_val:.4f}"
                  f" lpips={lpips_val:.4f}"
                  f" re={re_val:.4f}"
                  f" | lr={lr_now:.2e}")

            row = {'step': step, 'window_start': start_idx,
                   'fg_psnr': psnr_mean, 'fg_ssim': ssim_mean,
                   **{f'psnr_t{t}': per_t_psnr[t] for t in range(T)},
                   **{f'ssim_t{t}': per_t_ssim[t] for t in range(T)},
                   'rgb_loss': rgb_val,
                   'ssim_loss': ssim_val,
                   'mask_loss': mask_val,
                   'vel_loss': vel_val,
                   'accel_loss': accel_val,
                   'offset_loss': off_val,
                   'lpips_loss': lpips_val,
                   'rigidity_entropy': re_val,
                   'loss': loss_val}
            if not log_rows or log_rows[-1]['step'] != step:
                log_rows.append(row)
                csv_writer.writerow(row)
                csv_file.flush()

        # ── Vis checkpoint ─────────────────────────────────────────────────
        if step % args.vis_every == 0:
            with torch.no_grad():
                if step > 0:
                    # Always save latest, overwriting previous
                    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, latest_path)
                    # Track best PSNR and save best (per_t_psnr set by logging block above)
                    cur_psnr = sum(per_t_psnr) / len(per_t_psnr)
                    if cur_psnr > best_psnr:
                        best_psnr = cur_psnr
                        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, best_path)
                save_vis_grid(step, args.out,
                              pred_rgbs[:, :, vis_t_local].detach(),
                              pred_masks[:, :, vis_t_local].detach(),
                              gt_rgbs[:, :, vis_t_local],
                              gt_masks[:, :, vis_t_local], stage=2,
                              tag=f'_gframe{global_frame:03d}',
                              Ks=batch['Ks'][0],
                              viewmats=batch['viewmats'][0])
                save_loss_curve(log_rows, args.out,
                                title=f'Stage 2 MVHumanNet++ '
                                      f'({args.temporal_type}, T={T}, '
                                      f'ssim_w={args.ssim_weight}) — {args.out}')

        # ── Validation during pretrain ────────────────────────────────────────
        if args.phase == 'pretrain' and args.val_every > 0 and step > 0 and step % args.val_every == 0:
            with torch.no_grad():
                val_psnr_vals, val_ssim_vals = [], []
                for _ in range(min(5, len(val_seqs))):
                    vsid = random.choice(val_seqs)
                    if vsid not in ds_val._seq_n_frames:
                        continue
                    vs_meta = seq_meta_val.get(vsid, {})
                    vs_max = vs_meta.get('max_start', ds_val._seq_n_frames[vsid] - T)
                    if vs_max < 0:
                        continue
                    vsi = random.randint(0, vs_max)
                    vcam_idx = random.sample(range(16), V)
                    vcam_ids = [f'cam_{i:02d}' for i in vcam_idx]
                    vw = ds_val.get_specific_window(vsid, vsi, T, vcam_ids)
                    vb = {
                        'images':       vw['images'].unsqueeze(0).to(DEVICE),
                        'masks':        vw['masks'].unsqueeze(0).to(DEVICE),
                        'Ks':           vw['Ks'].unsqueeze(0).to(DEVICE),
                        'viewmats':     vw['viewmats'].unsqueeze(0).to(DEVICE),
                        'smplx_params': {k: v.unsqueeze(0).to(DEVICE)
                                         for k, v in vw['smplx_params'].items()},
                    }
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
                        vo = model(vb)
                    vp, vs, _, _ = compute_all_metrics(
                        vo['rendered'], vb['images'], vb['masks'], ssim_k)
                    val_psnr_vals.append(vp)
                    val_ssim_vals.append(vs)
                if val_psnr_vals:
                    val_p = sum(val_psnr_vals) / len(val_psnr_vals)
                    val_s = sum(val_ssim_vals) / len(val_ssim_vals)
                    print(f"  [VAL] Step {step}: PSNR={val_p:.2f}dB SSIM={val_s:.4f} "
                          f"(on {len(val_psnr_vals)} val seqs)")
                    with open(f'{args.out}/val_curve.csv', 'a') as vf:
                        if step == args.val_every:
                            vf.write('step,val_psnr,val_ssim\n')
                        vf.write(f'{step},{val_p:.4f},{val_s:.4f}\n')

        # ── GPU cleanup after each step ──────────────────────────────────────
        del out, pred_rgbs, pred_masks, canon
        if step == 0:
            torch.cuda.empty_cache()

    csv_file.close()

    # ── Final evaluation (average over 10 random windows) ─────────────────
    print("\n[Final] Evaluating on 10 random windows...")
    all_final_psnr, all_final_ssim = [], []
    final_start, final_seq = 0, ''
    with torch.no_grad():
        for _ in range(10):
            if args.phase == 'pretrain':
                sid = random.choice(train_seqs)
                meta = seq_meta[sid]
                si = random.randint(0, meta['max_start'])
                cam_idx = random.sample(range(16), V)
                cam_ids = [f'cam_{i:02d}' for i in cam_idx]
                window = ds_train.get_specific_window(sid, si, T, cam_ids)
                b = {
                    'images':       window['images'].unsqueeze(0).to(DEVICE),
                    'masks':        window['masks'].unsqueeze(0).to(DEVICE),
                    'Ks':           window['Ks'].unsqueeze(0).to(DEVICE),
                    'viewmats':     window['viewmats'].unsqueeze(0).to(DEVICE),
                    'smplx_params': {k: v.unsqueeze(0).to(DEVICE)
                                     for k, v in window['smplx_params'].items()},
                }
            else:
                si = random.randint(0, max_start)
                b = slice_window(batch_full_cpu, F_uv_cache_cpu,
                                 smplx_params_full, si, T, DEVICE)
                sid = args.seq
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
                out_f = model(b)
            p, s, _, _ = compute_all_metrics(
                out_f['rendered'], b['images'], b['masks'], ssim_k)
            all_final_psnr.append(p)
            all_final_ssim.append(s)
            final_start = si
            final_seq = sid

    final_psnr = sum(all_final_psnr) / len(all_final_psnr)
    final_ssim = sum(all_final_ssim) / len(all_final_ssim)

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
                    title=f'Stage 2 MVHumanNet++ '
                          f'({args.temporal_type}, T={T}, '
                          f'ssim_w={args.ssim_weight}) — {args.out}')

    # ── Save final model checkpoint ─────────────────────────────────────
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, latest_path)
    print(f"[Checkpoint] Final model saved to {latest_path}")

    seq_str = f" seq={final_seq}" if args.phase == 'pretrain' else f" seq={args.seq}"
    print(f"\n{'='*60}")
    print(f"Stage 2 result (avg over 10 windows):")
    print(f"  Phase: {args.phase}{seq_str}")
    print(f"  Mean fg-PSNR:  {final_psnr:.2f} dB")
    print(f"  Mean fg-SSIM:  {final_ssim:.4f}")
    print(f"  Config: T_window={T}, "
          f"temporal={args.temporal_type}, deform=on, ssim_weight={args.ssim_weight}")
    print(f"{'='*60}")
    print(f"Saved to {args.out}/vis/")


if __name__ == '__main__':
    main()
