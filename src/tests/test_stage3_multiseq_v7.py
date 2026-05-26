"""
Stage 3 v7: Persistent + Adaptive Residual Gaussian pretrain.

Same coarse-fine pipeline as v6, but uses DLHMv7 which adds:
  - ResidualGaussianHead: N_res learned queries → additional Gaussians
  - Residual Gaussians are NOT UV-bound: predicted UV coords sampled from LUTs
  - Residual LBS weights via bilinear interpolation of full skinning weight map
  - Confidence sparsity regularizer

Usage:
  # Smoke test (5 steps)
  python DLHM/src/tests/test_stage3_multiseq_v7.py --steps 5

  # 100-step convergence check
  python DLHM/src/tests/test_stage3_multiseq_v7.py --steps 100

  # Full pretrain
  python DLHM/src/tests/test_stage3_multiseq_v7.py --steps 3000
"""

import argparse
import csv
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import lpips
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

CFG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT = '/mnt/d/Datasets/MVHumanNet++/mvhumannet++_10demo/main'

_SEQ_ID_TO_INDEX = {
    '100831': 0, '100832': 1, '100833': 2, '100834': 3,
    '100835': 4, '100836': 5, '100837': 6,
}


# ---------------------------------------------------------------------------
# SSIM helpers (same as v6)
# ---------------------------------------------------------------------------

def _gaussian_k(size: int, sigma: float) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    return g


def _ssim_map(pred: torch.Tensor, gt: torch.Tensor,
              k_1d: torch.Tensor) -> torch.Tensor:
    """SSIM map for (C, H, W) channels-first input, returns per-channel map."""
    K1, K2 = 0.01, 0.03
    L = 1.0
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2
    C = pred.shape[0]

    # 1D gaussian → 2D separable kernel: (K,) ⊗ (K,) → (K, K)
    k_2d = k_1d.unsqueeze(-1) * k_1d.unsqueeze(-2)  # (K, K)
    kernel = k_2d.unsqueeze(0).unsqueeze(0)          # (1, 1, K, K)
    kernel = kernel / kernel.sum()
    kernel = kernel.expand(C, 1, -1, -1)              # (C, 1, K, K) for grouped conv
    pad = kernel.shape[-1] // 2

    # (C, H, W) → (1, C, H, W) for conv2d with groups=C
    pred_in = pred.unsqueeze(0)
    gt_in   = gt.unsqueeze(0)

    mu_p = F.conv2d(pred_in, kernel, padding=pad, groups=C)
    mu_g = F.conv2d(gt_in,   kernel, padding=pad, groups=C)
    mu_pp = mu_p ** 2; mu_gg = mu_g ** 2; mu_pg = mu_p * mu_g
    sigma_p2 = F.conv2d(pred_in ** 2, kernel, padding=pad, groups=C) - mu_pp
    sigma_g2 = F.conv2d(gt_in ** 2,   kernel, padding=pad, groups=C) - mu_gg
    sigma_pg = F.conv2d(pred_in * gt_in, kernel, padding=pad, groups=C) - mu_pg
    return ((2 * mu_pg + C1) * (2 * sigma_pg + C2)) / \
           ((mu_pp + mu_gg + C1) * (sigma_p2 + sigma_g2 + C2))


def fg_ssim(pred_rgb: torch.Tensor, gt_rgb: torch.Tensor,
            gt_mask: torch.Tensor, k_1d: torch.Tensor) -> float:
    m = gt_mask[0] > 0.5                          # (H, W) — "C"HW data
    if m.sum() < 100:
        return 0.0
    # pred_rgb is already (3, H, W) channels-first; _ssim_map expects (C, H, W)
    s_map = _ssim_map(pred_rgb, gt_rgb, k_1d.to(pred_rgb.device))  # (1, 3, H, W)
    # Mean over channels → (H, W), then mask
    return float(s_map.squeeze(0).mean(dim=0)[m].mean().item())


# ---------------------------------------------------------------------------
# LPIPS helpers
# ---------------------------------------------------------------------------

def _get_lpips(net='vgg', device='cuda'):
    return lpips.LPIPS(net=net).to(device)


def fg_lpips_allviews(pred_rgbs, gt_rgbs, gt_masks, net='vgg', device='cuda'):
    lpips_fn = _get_lpips(net, device)
    vals = []
    B, V, T = pred_rgbs.shape[:3]
    for t in range(T):
        for v in range(V):
            p = pred_rgbs[0, v, t] * 2 - 1
            g = gt_rgbs[0, v, t] * 2 - 1
            m = gt_masks[0, v, t, 0] > 0.5
            if m.sum() < 100:
                continue
            vals.append(float(lpips_fn(p.unsqueeze(0), g.unsqueeze(0)).item()))
    return (sum(vals) / len(vals)) if vals else 1.0, vals


# ---------------------------------------------------------------------------
# PSNR helpers
# ---------------------------------------------------------------------------

def fg_psnr(pred_rgb, gt_rgb, gt_mask):
    fg = gt_mask[0] > 0.5                           # (H, W) — "C"HW data
    if fg.sum() < 100:
        return 0.0
    mse = F.mse_loss(pred_rgb[:, fg], gt_rgb[:, fg])
    max_val = gt_rgb.max()
    return float(10.0 * torch.log10(max_val ** 2 / (mse + 1e-8)))


def compute_all_metrics(pred_rgbs, gt_rgbs, gt_masks, ssim_k):
    B, V, T = pred_rgbs.shape[:3]
    per_t_psnr, per_t_ssim = [], []
    for t in range(T):
        t_psnrs, t_ssims = [], []
        for v in range(V):
            t_psnrs.append(fg_psnr(pred_rgbs[0, v, t], gt_rgbs[0, v, t], gt_masks[0, v, t]))
            t_ssims.append(fg_ssim(pred_rgbs[0, v, t], gt_rgbs[0, v, t], gt_masks[0, v, t], ssim_k))
        per_t_psnr.append(sum(t_psnrs) / len(t_psnrs))
        per_t_ssim.append(sum(t_ssims) / len(t_ssims))
    return sum(per_t_psnr) / len(per_t_psnr), sum(per_t_ssim) / len(per_t_ssim), per_t_psnr, per_t_ssim


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_full_batch_cpu(ds, seq_idx=0):
    imgs, masks, Ks, viewmats = [], [], [], []
    depths_list, normals_list = [], []
    smplx = {}
    has_depths, has_normals = None, None
    for i in range(len(ds)):
        item = ds[i]
        if item['sequence_id'] != ds.sequence_ids[seq_idx]:
            continue
        imgs.append(item['images'].unsqueeze(0))
        masks.append(item['masks'].unsqueeze(0))
        Ks.append(item['Ks'].unsqueeze(0))
        viewmats.append(item['viewmats'].unsqueeze(0))
        if has_depths is None:
            has_depths = 'depths' in item
            has_normals = 'normals' in item
        if has_depths:
            depths_list.append(item.get('depths', torch.zeros(1, ds.num_views, 1,
                                     ds.image_size, ds.image_size)).unsqueeze(0))
        if has_normals:
            normals_list.append(item.get('normals', torch.zeros(1, ds.num_views, 3,
                                      ds.image_size, ds.image_size)).unsqueeze(0))
        for k, v in item.get('smplx_params', {}).items():
            smplx.setdefault(k, []).append(v.unsqueeze(0))
    batch = {
        'images': torch.cat(imgs, dim=0).unsqueeze(0),
        'masks': torch.cat(masks, dim=0).unsqueeze(0),
        'Ks': Ks[0],
        'viewmats': viewmats[0],
        'smplx_params': {k: torch.cat(v, dim=0).unsqueeze(0) for k, v in smplx.items()},
    }
    if has_depths:
        batch['depths'] = torch.cat(depths_list, dim=0).unsqueeze(0)
    if has_normals:
        batch['normals'] = torch.cat(normals_list, dim=0).unsqueeze(0)
    return batch


def slice_window(batch_full_cpu, F_uv_cache_cpu, smplx_params_full,
                 start, T, device):
    batch = {}
    for k in ['images', 'masks', 'Ks', 'viewmats']:
        batch[k] = batch_full_cpu[k].to(device)
    for k in ['depths', 'normals']:
        if k in batch_full_cpu and batch_full_cpu[k] is not None:
            batch[k] = batch_full_cpu[k].to(device)
    batch['smplx_params'] = {}
    for k, v in smplx_params_full.items():
        batch['smplx_params'][k] = v[start:start+T].unsqueeze(0).to(device)
    batch['images'] = batch['images'][:, :, start:start+T]
    batch['masks'] = batch['masks'][:, :, start:start+T]
    if 'depths' in batch:
        batch['depths'] = batch['depths'][:, :, start:start+T]
    if 'normals' in batch:
        batch['normals'] = batch['normals'][:, :, start:start+T]
    batch['precomputed_F_uv_frames'] = F_uv_cache_cpu[start:start+T]
    return batch


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps',         type=int,   default=3000)
    parser.add_argument('--lr',            type=float, default=5e-4)
    parser.add_argument('--uv',            type=int,   default=512)
    parser.add_argument('--feat',          type=int,   default=256)
    parser.add_argument('--base_ch',       type=int,   default=64)
    parser.add_argument('--image_size',    type=int,   default=256)
    parser.add_argument('--num_frames',    type=int,   default=8)
    parser.add_argument('--num_views',     type=int,   default=4)
    parser.add_argument('--temporal_type', type=str,   default='temporal_conv3d')
    parser.add_argument('--vis_frame',     type=str,   default='middle')
    parser.add_argument('--vis_every',     type=int,   default=500)
    parser.add_argument('--out',           type=str,   default='DLHM/results/stage3/v7')
    parser.add_argument('--fg_weight',     type=float, default=10.0)
    parser.add_argument('--ssim_weight',   type=float, default=0.1)
    parser.add_argument('--seed',          type=int,   default=42)
    parser.add_argument('--bf16',          action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--seq',           type=str,   default='100831')
    parser.add_argument('--gpu',           type=int,   default=1)
    parser.add_argument('--cache_chunk',   type=int,   default=8)
    parser.add_argument('--load_ckpt',     type=str,   default=None)
    parser.add_argument('--deform_hidden', type=int,   default=256)
    parser.add_argument('--deform_layers', type=int,   default=7)
    parser.add_argument('--max_offset_cm', type=float, default=5.0)
    parser.add_argument('--vel_weight',    type=float, default=0.1)
    parser.add_argument('--accel_weight',  type=float, default=0.04)
    parser.add_argument('--rigidity_entropy_weight', type=float, default=0.01)
    parser.add_argument('--lpips_weight',   type=float, default=0.0)
    parser.add_argument('--lpips_net',      type=str,   default='vgg',
                        choices=['alex', 'vgg'])
    # v6/v7: depth + normal loss weights
    parser.add_argument('--depth_weight',  type=float, default=0.1)
    parser.add_argument('--normal_weight', type=float, default=0.05)

    # Stage 3 specifics
    parser.add_argument('--phase',         type=str,   default='pretrain',
                        choices=['pretrain', 'finetune', 'eval'],
                        help='Training phase')
    parser.add_argument('--seqs',          type=str,   nargs='+', default=None)
    parser.add_argument('--val_seqs',      type=str,   nargs='+', default=None)
    parser.add_argument('--val_every',     type=int,   default=500)
    parser.add_argument('--semantic_entropy_weight', type=float, default=0.01)
    parser.add_argument('--semantic_smoothness_weight', type=float, default=0.001)
    parser.add_argument('--body_rigidity_prior_weight', type=float, default=0.01)

    # Coarse-to-fine training
    parser.add_argument('--coarse_steps',  type=int,   default=1000)
    parser.add_argument('--coarse_seqs',   type=int,   default=4)
    parser.add_argument('--peak_lr',       type=float, default=1e-3)
    parser.add_argument('--mid_lr',        type=float, default=5e-4)
    parser.add_argument('--min_lr',        type=float, default=1e-5)

    # v7: Residual Gaussian head
    parser.add_argument('--num_residual',          type=int,   default=2048)
    parser.add_argument('--residual_num_layers',   type=int,   default=4)
    parser.add_argument('--residual_num_heads',    type=int,   default=4)
    parser.add_argument('--residual_spatial_ds',   type=int,   default=4)
    parser.add_argument('--residual_sparsity_weight', type=float, default=0.0)
    parser.add_argument('--no_residual',           action='store_true',
                        help='Disable residual head (fall back to v6 behaviour)')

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
    cfg.debug.image_size            = args.image_size
    cfg.debug.num_frames            = args.num_frames
    cfg.debug.num_views             = args.num_views

    # v7: Residual head config
    if args.no_residual:
        cfg.model.residual.enabled = False
    else:
        if not hasattr(cfg.model, 'residual'):
            from omegaconf import open_dict
            with open_dict(cfg):
                cfg.model.residual = {}
        cfg.model.residual.enabled = True
        cfg.model.residual.num_residual = args.num_residual
        cfg.model.residual.num_layers = args.residual_num_layers
        cfg.model.residual.num_heads = args.residual_num_heads
        cfg.model.residual.spatial_downsample = args.residual_spatial_ds
        cfg.model.residual.confidence_sparsity_weight = args.residual_sparsity_weight

    T = args.num_frames
    V = args.num_views

    # ── Determine sequences per phase ──────────────────────────────────────
    if args.phase == 'pretrain':
        train_seqs = args.seqs if args.seqs else [
            '100831', '100832', '100833', '100834', '100835', '100836', '100837']
        val_seqs = args.val_seqs if args.val_seqs else ['100838', '100839', '100840']
    elif args.phase in ('finetune', 'eval'):
        train_seqs = [args.seq]
        val_seqs = []
    else:
        raise ValueError(f"Unknown phase: {args.phase}")

    all_train_seqs_for_idx = args.seqs if args.seqs else [
        '100831', '100832', '100833', '100834', '100835', '100836', '100837']
    seq_to_id_idx = {sid: i for i, sid in enumerate(all_train_seqs_for_idx)}

    # ── Data ───────────────────────────────────────────────────────────────
    from src.data.mvhumannetpp import MVHumanNetppDataset

    ds_train = MVHumanNetppDataset(
        data_root=DATA_ROOT, num_frames=T,
        num_views=V, image_size=args.image_size,
        sequence_ids=train_seqs, split='train',
    )

    seq_meta = {}
    for sid in train_seqs:
        n_frames = ds_train._seq_n_frames[sid]
        seq_meta[sid] = {'n_frames': n_frames, 'max_start': n_frames - T}

    if args.phase == 'pretrain':
        total_windows = sum(m['max_start'] + 1 for m in seq_meta.values())
        print(f"[Data] Pretrain: {len(train_seqs)} train seqs, "
              f"~{total_windows} total windows")
        if val_seqs:
            ds_val = MVHumanNetppDataset(
                data_root=DATA_ROOT, num_frames=T,
                num_views=V, image_size=args.image_size,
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
    else:
        sid = args.seq
        total_frames_avail = seq_meta[sid]['n_frames']
        max_start = seq_meta[sid]['max_start']
        print(f"[Data] seq={sid}: {total_frames_avail} frames, "
              f"{max_start + 1} valid start positions")

        ds_full = MVHumanNetppDataset(
            data_root=DATA_ROOT, num_frames=total_frames_avail,
            num_views=V, image_size=args.image_size,
            sequence_ids=[sid], split='train',
        )
        batch_full_cpu = load_full_batch_cpu(ds_full, seq_idx=0)
        mb = (batch_full_cpu['images'].numel()
              * batch_full_cpu['images'].element_size() / 1024**2)
        has_depth = 'depths' in batch_full_cpu
        has_norm = 'normals' in batch_full_cpu
        print(f"[Data] Full batch on CPU: {total_frames_avail} frames, "
              f"{mb:.0f} MB images, depth={has_depth}, normal={has_norm}")

    # ── Model ─────────────────────────────────────────────────────────────
    from src.models.d_lhm_v7 import DLHMv7
    model = DLHMv7(cfg).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")

    # ── Load checkpoint if provided ──────────────────────────────────────
    if args.load_ckpt and os.path.exists(args.load_ckpt):
        ckpt_path = args.load_ckpt
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        model_shapes = {k: v.shape for k, v in model.state_dict().items()}
        filtered_ckpt = {}
        skipped = []
        for k, v in ckpt.items():
            if k in model_shapes and v.shape != model_shapes[k]:
                skipped.append(k)
            else:
                filtered_ckpt[k] = v
        if skipped:
            print(f"[Load] Skipped {len(skipped)} shape-mismatched keys")
        missing, unexpected = model.load_state_dict(filtered_ckpt, strict=False)
        if missing:
            print(f"[Load] Missing keys: {len(missing)} (e.g. {missing[:3]})")
        if unexpected:
            print(f"[Load] Unexpected keys: {len(unexpected)} (e.g. {unexpected[:3]})")
        print(f"[Load] Checkpoint loaded from {ckpt_path}")

    # ── Freeze motion for finetune phase ─────────────────────────────────
    if args.phase == 'finetune':
        model.freeze_motion()
        trainable_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable params after freeze: {trainable_after:,}")

    torch.backends.cudnn.benchmark = True

    H = W = args.image_size
    total_frames_str = str(total_frames_avail) if total_frames_avail else 'on-the-fly'
    print(f"Phase={args.phase}, UV={args.uv}, feat={args.feat}, base_ch={args.base_ch}, "
          f"V={V}, T_window={T}, total_frames={total_frames_str}, "
          f"temporal={args.temporal_type}, deform=on, "
          f"lpips={args.lpips_net}, lpips_w={args.lpips_weight}")
    print(f"v7 losses: depth_w={args.depth_weight}, normal_w={args.normal_weight}, "
          f"residual_on={args.no_residual == False}, "
          f"num_residual={args.num_residual if args.no_residual == False else 0}, "
          f"spatial_ds={args.residual_spatial_ds if args.no_residual == False else 0}, "
          f"residual_sparsity_w={args.residual_sparsity_weight}")
    print(f"Semantic losses: entropy={args.semantic_entropy_weight}, "
          f"smoothness={args.semantic_smoothness_weight}, "
          f"rigidity_prior={args.body_rigidity_prior_weight}")
    if args.phase == 'pretrain':
        _cseqs = train_seqs[:args.coarse_seqs]
        print(f"Coarse->Fine: coarse_steps={args.coarse_steps}, "
              f"coarse_seqs={len(_cseqs)} ({','.join(_cseqs)}), "
              f"fine_seqs={len(train_seqs)}, "
              f"LR schedule: {args.peak_lr:.0e}->{args.mid_lr:.0e}->{args.min_lr:.0e}")
    print(f"Starting Stage 3 v7 {args.phase} -> {args.out}")

    # ── Pre-compute UV feature cache (finetune/eval only) ──────────────────
    if args.phase in ('finetune', 'eval'):
        print(f"[Cache] Pre-computing UV features for {total_frames_avail} frames...")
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
        ms = t_start.elapsed_time(t_end)
        mb = sum(p.numel() * p.element_size() for p in F_uv_cache_cpu) / 1024**2
        print(f"[Cache] {len(F_uv_cache_cpu)} frames in {ms:.0f}ms ({mb:.1f} MB CPU)")

        smplx_params_full = {k: v[0].cpu() for k, v
                             in batch_full_cpu['smplx_params'].items()}

    # ── Coarse-to-fine LR schedule ─────────────────────────────────────────

    def get_lr(step):
        if step < args.coarse_steps:
            progress = step / max(args.coarse_steps - 1, 1)
            lr = args.mid_lr + (args.peak_lr - args.mid_lr) * (1 + math.cos(math.pi * progress)) / 2
        else:
            fine_steps = max(args.steps - args.coarse_steps, 1)
            progress = (step - args.coarse_steps) / max(fine_steps - 1, 1)
            lr = args.min_lr + (args.mid_lr - args.min_lr) * (1 + math.cos(math.pi * progress)) / 2
        return lr

    # ── Optimizer ─────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.peak_lr, weight_decay=1e-4,
    )

    # ── CSV logging ───────────────────────────────────────────────────────
    csv_path = f'{args.out}/psnr_curve.csv'
    csv_fields = (['step', 'window_start', 'seq_id']
                  + ['fg_psnr', 'fg_ssim']
                  + [f'psnr_t{t}' for t in range(T)]
                  + [f'ssim_t{t}' for t in range(T)]
                  + ['rgb_loss', 'ssim_loss', 'mask_loss',
                     'depth_loss', 'normal_loss',
                     'vel_loss', 'accel_loss', 'offset_loss',
                     'lpips_loss', 'rigidity_entropy',
                     'sem_entropy', 'sem_smoothness', 'body_rig_prior',
                     'residual_sparsity',
                     'loss'])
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

    # ── Coarse/fine sequence sets ──────────────────────────────────────────
    coarse_train_seqs = train_seqs[:args.coarse_seqs]
    fine_train_seqs = train_seqs

    # ── Training loop ──────────────────────────────────────────────────────
    t_start = time.time()
    for step in range(args.steps + 1):
        for pg in optimizer.param_groups:
            pg['lr'] = get_lr(step)

        if step < args.coarse_steps:
            active_seqs = coarse_train_seqs
            phase_tag = 'C'
        else:
            if step == args.coarse_steps:
                print(f"\n  [Phase] Coarse→Fine transition at step {step}: "
                      f"enabling temporal losses, expanding to {len(fine_train_seqs)} seqs, "
                      f"LR={get_lr(step):.2e}\n")
            active_seqs = fine_train_seqs
            phase_tag = 'F'

        if args.phase == 'pretrain':
            sid = random.choice(active_seqs)
            meta = seq_meta[sid]
            start_idx = random.randint(0, meta['max_start'])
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
            if 'depths' in window:
                batch['depths'] = window['depths'].unsqueeze(0).to(DEVICE)
            if 'normals' in window:
                batch['normals'] = window['normals'].unsqueeze(0).to(DEVICE)
            global_frame = start_idx + vis_t_local
            global_seq = sid
        elif args.phase == 'eval':
            sid = args.seq
            start_idx = random.randint(0, max_start)
            batch = slice_window(batch_full_cpu, F_uv_cache_cpu,
                                 smplx_params_full, start_idx, T, DEVICE)
            global_frame = start_idx + vis_t_local
            global_seq = sid
            with torch.no_grad():
                batch['identity_idx'] = torch.tensor(
                    [seq_to_id_idx.get(sid, 0)], dtype=torch.long)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
                    out = model(batch)
                psnr_mean, ssim_mean, per_t_psnr, per_t_ssim = \
                    compute_all_metrics(out['rendered'], batch['images'], batch['masks'], ssim_k)
                print(f"  [Eval] step={step} seq={sid} "
                      f"PSNR={psnr_mean:.3f}dB SSIM={ssim_mean:.3f}")
            continue
        else:
            start_idx = random.randint(0, max_start)
            batch = slice_window(batch_full_cpu, F_uv_cache_cpu,
                                 smplx_params_full, start_idx, T, DEVICE)
            global_frame = start_idx + vis_t_local
            global_seq = args.seq

        identity_idx = seq_to_id_idx.get(global_seq, 0)
        batch['identity_idx'] = torch.tensor([identity_idx], dtype=torch.long)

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

        # ---- Depth loss (masked L1 on Euclidean depth) ----
        depth_loss = torch.tensor(0.0, device=DEVICE)
        gt_depths = batch.get('depths')
        if gt_depths is not None and args.depth_weight > 0:
            pred_depth = out['rendered_depth']
            fg_mask = (gt_masks > 0.5)
            depth_fg = fg_mask & (gt_depths > 0)
            if depth_fg.any():
                depth_loss = F.l1_loss(pred_depth[depth_fg], gt_depths[depth_fg])

        # ---- Normal loss (masked L1) ----
        normal_loss = torch.tensor(0.0, device=DEVICE)
        gt_normals = batch.get('normals')
        if gt_normals is not None and args.normal_weight > 0:
            pred_norm = out['rendered_normal']
            fg_mask = gt_masks > 0.5
            norm_fg = fg_mask.expand_as(pred_norm) & (gt_normals.abs().sum(dim=2, keepdim=True) > 0.01)
            if norm_fg.any():
                normal_loss = F.l1_loss(pred_norm[norm_fg], gt_normals[norm_fg])

        # ---- Temporal velocity/accel losses (fine phase only) ----
        vel_loss = torch.tensor(0.0, device=DEVICE)
        accel_loss = torch.tensor(0.0, device=DEVICE)
        if step >= args.coarse_steps and out.get('delta_mu') is not None:
            delta_mu = out['delta_mu']
            if delta_mu.shape[1] >= 1:
                vel_loss = (delta_mu ** 2).mean()
            if delta_mu.shape[1] >= 2:
                v = delta_mu[:, 1:] - delta_mu[:, :-1]
                accel_loss = (v ** 2).mean()

        # ---- Canonical offset + rigidity ----
        canon = out['canonical_gaussians']
        mesh_pos = model.uv_xyz_lut[model.uv_valid_mask].unsqueeze(0).to(DEVICE)

        rigidity_entropy_loss = torch.tensor(0.0, device=DEVICE)
        if canon.rigidity_score is not None and args.rigidity_entropy_weight > 0:
            r = canon.rigidity_score.squeeze(-1).clamp(1e-6, 1 - 1e-6)
            H = -(r * torch.log(r) + (1 - r) * torch.log(1 - r))
            rigidity_entropy_loss = H.mean()

        # Persistent-only offset (residuals don't have mesh correspondence)
        N_persistent = int(model.uv_valid_mask.sum().item())
        persistent_means = canon.means[:, :N_persistent, :]
        offset_sq_p = ((persistent_means - mesh_pos) ** 2).mean()
        if canon.rigidity_score is not None:
            rig = canon.rigidity_score[:, :N_persistent].squeeze(-1)
            offset_loss = (rig * ((persistent_means - mesh_pos) ** 2).mean(dim=-1)).mean() + 0.01 * rig.mean()
        else:
            offset_loss = offset_sq_p

        # ---- Semantic losses ----
        sem_entropy = torch.tensor(0.0, device=DEVICE)
        sem_smoothness = torch.tensor(0.0, device=DEVICE)
        body_rig_prior = torch.tensor(0.0, device=DEVICE)
        if (canon.semantic_logits is not None and canon.rigidity_score is not None
                and model.semantic_loss is not None):
            sem_persistent = canon.semantic_logits[:, :N_persistent, :]
            rig_persistent = canon.rigidity_score[:, :N_persistent]
            sem_losses = model.semantic_loss(
                sem_persistent, rig_persistent,
                model.uv_valid_mask, model.uv_resolution,
            )
            sem_entropy = sem_losses['semantic_entropy']
            sem_smoothness = sem_losses['semantic_smoothness']
            body_rig_prior = sem_losses['body_rigidity_prior']

        # ---- v7: Residual confidence sparsity ----
        residual_sparsity_loss = torch.tensor(0.0, device=DEVICE)
        if 'residual_confidences' in out:
            residual_sparsity_loss = out['residual_confidences'].mean()

        loss = (rgb_loss + args.ssim_weight * ssim_loss + 0.1 * mask_loss
                + args.depth_weight * depth_loss
                + args.normal_weight * normal_loss
                + args.vel_weight * vel_loss + args.accel_weight * accel_loss
                + 0.001 * offset_loss
                + args.rigidity_entropy_weight * rigidity_entropy_loss
                + args.semantic_entropy_weight * sem_entropy
                + args.semantic_smoothness_weight * sem_smoothness
                + args.body_rigidity_prior_weight * body_rig_prior
                + args.residual_sparsity_weight * residual_sparsity_loss)

        # ---- LPIPS perceptual loss ----
        lpips_loss_val = 0.0
        if args.lpips_weight > 0:
            lpips_mean, _ = fg_lpips_allviews(
                pred_rgbs, gt_rgbs, gt_masks,
                net=args.lpips_net, device=DEVICE,
            )
            lpips_loss = torch.tensor(lpips_mean, device=DEVICE)
            loss = loss + args.lpips_weight * lpips_loss
            lpips_loss_val = lpips_mean

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"  [WARN] Step {step}: loss is NaN/inf, skipping backward")
            optimizer.zero_grad()
            if os.path.exists(latest_path):
                ckpt = torch.load(latest_path, map_location=DEVICE, weights_only=True)
                model.load_state_dict(ckpt)
                print(f"  [WARN] Restored model from {latest_path}")
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Capture loss values
        loss_val = loss.item()
        rgb_val = rgb_loss.item()
        ssim_val = ssim_loss.item() if isinstance(ssim_loss, torch.Tensor) else ssim_loss
        mask_val = mask_loss.item()
        depth_val = depth_loss.item()
        normal_val = normal_loss.item()
        vel_val = vel_loss.item()
        accel_val = accel_loss.item()
        off_val = offset_loss.item()
        re_val = rigidity_entropy_loss.item()
        lpips_val = lpips_loss_val.item() if isinstance(lpips_loss_val, torch.Tensor) else lpips_loss_val
        se_val = sem_entropy.item()
        ss_val = sem_smoothness.item()
        br_val = body_rig_prior.item()
        res_val = residual_sparsity_loss.item()
        del loss, rgb_loss, ssim_loss, mask_loss, depth_loss, normal_loss
        del vel_loss, accel_loss, offset_loss, rigidity_entropy_loss, offset_sq_p
        del sem_entropy, sem_smoothness, body_rig_prior
        del residual_sparsity_loss

        # ── Logging ───────────────────────────────────────────────────────
        if step % 100 == 0 or (step > 0 and step % args.vis_every == 0):
            with torch.no_grad():
                psnr_mean, ssim_mean, per_t_psnr, per_t_ssim = \
                    compute_all_metrics(pred_rgbs, gt_rgbs, gt_masks, ssim_k)
            lr_now = optimizer.param_groups[0]['lr']
            pf_str = ' '.join(f't{t}={per_t_psnr[t]:.1f}' for t in range(T))
            sf_str = ' '.join(f't{t}={per_t_ssim[t]:.3f}' for t in range(T))
            seq_str = f" seq={global_seq}" if args.phase == 'pretrain' else ""
            phase_str = f" [{phase_tag}]" if args.phase == 'pretrain' else ""
            print(f"  Step {step:4d}{phase_str} | win=[{start_idx}:{start_idx+T}] "
                  f"gf={global_frame:03d}{seq_str} | loss={loss_val:.6f} | "
                  f"PSNR={psnr_mean:.3f}dB [{pf_str}]"
                  f" | SSIM={ssim_mean:.3f} [{sf_str}]"
                  f" | rgb={rgb_val:.6f} ssim={ssim_val:.6f}"
                  f" mask={mask_val:.6f}"
                  f" depth={depth_val:.6f} normal={normal_val:.6f}"
                  f" vel={vel_val:.6f} accel={accel_val:.6f}"
                  f" off={off_val:.6f}"
                  f" lpips={lpips_val:.6f}"
                  f" re={re_val:.6f}"
                  f" se={se_val:.6f} ss={ss_val:.6f}"
                  f" br={br_val:.6f}"
                  f" res={res_val:.6f}"
                  f" | lr={lr_now:.2e}"
                  f" | {time.time() - t_start:.0f}s")

            row = {'step': step, 'window_start': start_idx, 'seq_id': global_seq,
                   'fg_psnr': round(psnr_mean, 3), 'fg_ssim': round(ssim_mean, 3),
                   **{f'psnr_t{t}': round(per_t_psnr[t], 3) for t in range(T)},
                   **{f'ssim_t{t}': round(per_t_ssim[t], 3) for t in range(T)},
                   'rgb_loss': round(rgb_val, 6),
                   'ssim_loss': round(ssim_val, 6),
                   'mask_loss': round(mask_val, 6),
                   'depth_loss': round(depth_val, 6),
                   'normal_loss': round(normal_val, 6),
                   'vel_loss': round(vel_val, 6),
                   'accel_loss': round(accel_val, 6),
                   'offset_loss': round(off_val, 6),
                   'lpips_loss': round(lpips_val, 6),
                   'rigidity_entropy': round(re_val, 6),
                   'sem_entropy': round(se_val, 6),
                   'sem_smoothness': round(ss_val, 6),
                   'body_rig_prior': round(br_val, 6),
                   'residual_sparsity': round(res_val, 6),
                   'loss': round(loss_val, 6)}
            if not log_rows or log_rows[-1]['step'] != step:
                log_rows.append(row)
                csv_writer.writerow(row)
                csv_file.flush()

        # ── Vis checkpoint ─────────────────────────────────────────────────
        if step % args.vis_every == 0:
            with torch.no_grad():
                if step > 0:
                    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, latest_path)
                    cur_psnr = sum(per_t_psnr) / len(per_t_psnr)
                    if cur_psnr > best_psnr:
                        best_psnr = cur_psnr
                        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, best_path)
                save_vis_grid(step, args.out,
                              pred_rgbs[:, :, vis_t_local].detach(),
                              pred_masks[:, :, vis_t_local].detach(),
                              gt_rgbs[:, :, vis_t_local],
                              gt_masks[:, :, vis_t_local], stage=3,
                              tag=f'_gframe{global_frame:03d}',
                              Ks=batch['Ks'][0],
                              viewmats=batch['viewmats'][0])
                save_loss_curve(log_rows, args.out,
                                title=f'Stage 3 v7 Multi-Identity '
                                      f'({args.temporal_type}, T={T}) — {args.out}')

        # ── Validation during pretrain ──────────────────────────────────────
        if args.phase == 'pretrain' and args.val_every > 0 and step > 0 and step % args.val_every == 0:
            with torch.no_grad():
                val_psnr_vals, val_ssim_vals, val_lpips_vals = [], [], []
                for _ in range(min(5, len(val_seqs))):
                    vsid = random.choice(val_seqs)
                    if vsid not in ds_val._seq_n_frames:
                        continue
                    vs_max = seq_meta_val.get(vsid, {}).get('max_start',
                                ds_val._seq_n_frames[vsid] - T)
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
                        'identity_idx': torch.tensor(
                            [seq_to_id_idx.get(vsid, 0)], dtype=torch.long),
                    }
                    if 'depths' in vw:
                        vb['depths'] = vw['depths'].unsqueeze(0).to(DEVICE)
                    if 'normals' in vw:
                        vb['normals'] = vw['normals'].unsqueeze(0).to(DEVICE)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
                        vo = model(vb)
                    vp, vs, _, _ = compute_all_metrics(
                        vo['rendered'], vb['images'], vb['masks'], ssim_k)
                    vl, _ = fg_lpips_allviews(
                        vo['rendered'], vb['images'], vb['masks'],
                        net=args.lpips_net, device=DEVICE)
                    val_psnr_vals.append(vp)
                    val_ssim_vals.append(vs)
                    val_lpips_vals.append(vl)
                if val_psnr_vals:
                    val_p = sum(val_psnr_vals) / len(val_psnr_vals)
                    val_s = sum(val_ssim_vals) / len(val_ssim_vals)
                    val_l = sum(val_lpips_vals) / len(val_lpips_vals)
                    print(f"  [VAL] Step {step}: PSNR={val_p:.3f}dB "
                          f"SSIM={val_s:.3f} LPIPS={val_l:.6f} "
                          f"(on {len(val_psnr_vals)} val seqs)")
                    with open(f'{args.out}/val_curve.csv', 'a') as vf:
                        if step == args.val_every:
                            vf.write('step,val_psnr,val_ssim,val_lpips\n')
                        vf.write(f'{step},{val_p:.3f},{val_s:.3f},{val_l:.6f}\n')

        # ── GPU cleanup ──────────────────────────────────────────────────────
        del out, pred_rgbs, pred_masks, canon
        if step == 0:
            torch.cuda.empty_cache()

    csv_file.close()

    # ── Final evaluation ──────────────────────────────────────────────────
    print("\n[Final] Evaluating on 10 random windows...")
    all_final_psnr, all_final_ssim, all_final_lpips = [], [], []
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
                    'identity_idx': torch.tensor([seq_to_id_idx.get(sid, 0)], dtype=torch.long),
                }
                if 'depths' in window:
                    b['depths'] = window['depths'].unsqueeze(0).to(DEVICE)
                if 'normals' in window:
                    b['normals'] = window['normals'].unsqueeze(0).to(DEVICE)
            else:
                si = random.randint(0, max_start)
                b = slice_window(batch_full_cpu, F_uv_cache_cpu,
                                 smplx_params_full, si, T, DEVICE)
                sid = args.seq
                b['identity_idx'] = torch.tensor([seq_to_id_idx.get(sid, 0)], dtype=torch.long)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
                o = model(b)
            p, s, _, _ = compute_all_metrics(o['rendered'], b['images'], b['masks'], ssim_k)
            l, _ = fg_lpips_allviews(o['rendered'], b['images'], b['masks'],
                                     net=args.lpips_net, device=DEVICE)
            all_final_psnr.append(p); all_final_ssim.append(s); all_final_lpips.append(l)

    if all_final_psnr:
        mp = sum(all_final_psnr) / len(all_final_psnr)
        ms = sum(all_final_ssim) / len(all_final_ssim)
        ml = sum(all_final_lpips) / len(all_final_lpips)
        print(f"  Mean fg-PSNR: {mp:.3f} dB")
        print(f"  Mean fg-SSIM: {ms:.3f}")
        print(f"  Mean fg-LPIPS: {ml:.6f}")
        # GPU info
        print(f"  v7: depth_w={args.depth_weight}, normal_w={args.normal_weight}, "
              f"residual_on={args.no_residual == False}, "
              f"num_residual={args.num_residual if args.no_residual == False else 0}")
        props = torch.cuda.get_device_properties(torch.device(DEVICE))
        print(f"  GPU: {props.name} ({props.total_memory/1024**3:.0f} GB)")
        print(f"  Config: T_window={T}, temporal={args.temporal_type}, deform=on")

    print(f"\n{'='*60}")
    print(f"Saved to {args.out}/vis/")
    print(f"Model checkpoints: {latest_path}, {best_path}")
    print(f"CSV: {csv_path}")


if __name__ == '__main__':
    main()
