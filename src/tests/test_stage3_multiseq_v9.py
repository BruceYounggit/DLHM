"""
Stage 3 v9: Non-Rigid Regularization + Body-Part-Aware Canonical Constraints.

Extends v8 with mechanisms that address the deformation bottleneck identified
by the comprehensive diagnostic (diagnose_deformation.py):

  V9.1 — Non-Rigid Residual Regularization:
         Penalises large |d_mu| from DynamicDeformNet, forcing better canonical positions.

  V9.2 — Body-Part-Weighted Canonical Offset:
         Precomputes per-body-part weight map (Legs=3x, Torso=2x, Arms=1.5x, Head=1x).

  V9.3 — Strengthened Canonical Offset:
         canonical_offset weight: 0.001 -> 0.05 (50x).

Inherits all v8 mechanisms (P0 UV Dropout, P1 Temporal Gate, P2 Delta-Loss).

Usage:
  # Smoke test (5 steps)
  python DLHM/src/tests/test_stage3_multiseq_v9.py --steps 5

  # 100-step convergence check
  python DLHM/src/tests/test_stage3_multiseq_v9.py --steps 100

  # Full pretrain
  python DLHM/src/tests/test_stage3_multiseq_v9.py --steps 3000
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

# Default data roots — override via CLI
TRAIN_DATA_ROOT = '/mnt/d/Datasets/MVHumanNet++/train'
VAL_DATA_ROOT   = '/mnt/d/Datasets/MVHumanNet++/test'
DEMO_DATA_ROOT  = '/mnt/d/Datasets/MVHumanNet++/mvhumannet++_10demo/main'


def _discover_identity_dirs(data_root: str):
    """Return sorted list of identity directory names under *data_root*."""
    if not os.path.isdir(data_root):
        return []
    return sorted(
        name for name in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, name))
        and os.path.isdir(os.path.join(data_root, name, 'images'))
    )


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

_lpips_cache = None

def _get_lpips(net='vgg', device='cuda'):
    global _lpips_cache
    if _lpips_cache is None:
        _lpips_cache = lpips.LPIPS(net=net).to(device).eval()
        for p in _lpips_cache.parameters():
            p.requires_grad_(False)
    return _lpips_cache


def fg_lpips_allviews(pred_rgbs, gt_rgbs, gt_masks, net='vgg', device='cuda'):
    lpips_fn = _get_lpips(net, device)
    vals = []
    B, V, T = pred_rgbs.shape[:3]
    with torch.amp.autocast('cuda', enabled=False):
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
    parser.add_argument('--steps',         type=int,   default=115000)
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
    parser.add_argument('--out',           type=str,   default='DLHM/results/stage3/v9')
    parser.add_argument('--fg_weight',     type=float, default=10.0)
    parser.add_argument('--ssim_weight',   type=float, default=0.1)
    parser.add_argument('--seed',          type=int,   default=42)
    parser.add_argument('--bf16',          action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--seq',           type=str,   default='100831')
    parser.add_argument('--local_rank',    type=int,   default=0,
                        help='Local rank for DDP (set by torchrun)')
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
    # v6/v7: depth + normal loss weights (disabled until data is downloaded)
    parser.add_argument('--depth_weight',  type=float, default=0.0)
    parser.add_argument('--normal_weight', type=float, default=0.0)

    # Stage 3 specifics
    parser.add_argument('--phase',         type=str,   default='pretrain',
                        choices=['pretrain', 'finetune', 'eval'],
                        help='Training phase')
    parser.add_argument('--train_data_root', type=str, default=TRAIN_DATA_ROOT,
                        help='Path to full-dataset train/ directory')
    parser.add_argument('--val_data_root',   type=str, default=VAL_DATA_ROOT,
                        help='Path to full-dataset test/ directory')
    parser.add_argument('--seqs',          type=str,   nargs='+', default=None)
    parser.add_argument('--val_seqs',      type=str,   nargs='+', default=None)
    parser.add_argument('--val_every',     type=int,   default=500)
    parser.add_argument('--coarse_ids_file', type=str,
                        default='/mnt/d/yunfei/LHM/DLHM/results/diverse_identities_200.txt',
                        help='File with pre-selected identity IDs for coarse phase (one per line)')
    parser.add_argument('--semantic_entropy_weight', type=float, default=0.01)
    parser.add_argument('--semantic_smoothness_weight', type=float, default=0.001)
    parser.add_argument('--body_rigidity_prior_weight', type=float, default=0.01)

    # Coarse-to-fine training
    parser.add_argument('--coarse_steps',  type=int,   default=15000)
    parser.add_argument('--coarse_seqs',   type=int,   default=200)
    parser.add_argument('--peak_lr',       type=float, default=2e-4)
    parser.add_argument('--mid_lr',        type=float, default=2e-4)
    parser.add_argument('--min_lr',        type=float, default=1e-5)
    parser.add_argument('--warmup_steps',  type=int,   default=500,
                        help='Linear LR warmup steps at start of coarse phase')

    # v7: Residual Gaussian head
    parser.add_argument('--num_residual',          type=int,   default=2048)
    parser.add_argument('--residual_num_layers',   type=int,   default=4)
    parser.add_argument('--residual_num_heads',    type=int,   default=4)
    parser.add_argument('--residual_spatial_ds',   type=int,   default=4)
    parser.add_argument('--residual_sparsity_weight', type=float, default=0.0)
    parser.add_argument('--no_residual',           action='store_true',
                        help='Disable residual head (fall back to v6 behaviour)')

    # v8: Structured-sparse persistent + error-gated residual
    parser.add_argument('--uv_dropout_rate',      type=float, default=0.25,
                        help='P0: fraction of persistent Gaussians dropped per step')
    parser.add_argument('--temporal_gate_on',     type=bool,  default=True,
                        help='P1: gate residuals in temporally unstable UV regions')
    parser.add_argument('--delta_loss_weight',    type=float, default=0.05,
                        help='P2: weight on frame-difference depth/normal regulariser')
    parser.add_argument('--no_v8',                action='store_true',
                        help='Disable all v8 mechanisms (fall back to v7 behaviour)')

    # v9: Non-rigid regularization + body-part-weighted canonical offset
    parser.add_argument('--nr_reg_weight',              type=float, default=0.01,
                        help='V9.1: weight on non-rigid |d_mu| L2 regularisation')
    parser.add_argument('--body_part_canonical_weight', type=str, default='True',
                        help='V9.2: body-part-weighted canonical offset loss')
    parser.add_argument('--canonical_offset_weight',    type=float, default=0.05,
                        help='V9.3: canonical_offset loss weight (strengthened from 0.001)')
    parser.add_argument('--nonrigid_reg_weight',        type=float, default=0.01,
                        help='Weight for nonrigid_reg term in total loss')

    args = parser.parse_args()
    # Convert string bool to actual bool
    args.body_part_canonical_weight = args.body_part_canonical_weight.lower() in ('true', '1', 'yes')

    # ── DDP init ──────────────────────────────────────────────────────────
    import torch.distributed as dist
    local_rank = int(os.environ.get('LOCAL_RANK', args.local_rank))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    if world_size > 1:
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
    rank = local_rank
    is_main = (rank == 0)
    DEVICE = f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu'
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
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

    # v8: Structured-sparse persistent + error-gated residual
    if args.no_v8:
        if not hasattr(cfg.model, 'v8'):
            from omegaconf import open_dict
            with open_dict(cfg):
                cfg.model.v8 = {}
        cfg.model.v8.uv_dropout_rate = 0.0
        cfg.model.v8.temporal_gate_on = False
        cfg.model.v8.delta_loss_weight = 0.0
    else:
        if not hasattr(cfg.model, 'v8'):
            from omegaconf import open_dict
            with open_dict(cfg):
                cfg.model.v8 = {}
        cfg.model.v8.uv_dropout_rate = args.uv_dropout_rate
        cfg.model.v8.temporal_gate_on = args.temporal_gate_on
        cfg.model.v8.delta_loss_weight = args.delta_loss_weight

    # v9: Non-rigid regularization + body-part-weighted canonical offset
    if not hasattr(cfg.model, 'v9'):
        from omegaconf import open_dict
        with open_dict(cfg):
            cfg.model.v9 = {}
    cfg.model.v9.nr_reg_weight = args.nr_reg_weight
    cfg.model.v9.body_part_canonical_weight = args.body_part_canonical_weight

    # v9: Strengthen canonical_offset weight (0.001 -> 0.05)
    cfg.training.loss_weights.canonical_offset = args.canonical_offset_weight
    # v9: Add non-rigid regularization weight
    cfg.training.loss_weights.nonrigid_reg = args.nonrigid_reg_weight

    T = args.num_frames
    V = args.num_views

    # ── Determine sequences per phase ──────────────────────────────────────
    if args.phase == 'pretrain':
        train_seqs = args.seqs if args.seqs else _discover_identity_dirs(args.train_data_root)
        val_seqs = args.val_seqs if args.val_seqs else _discover_identity_dirs(args.val_data_root)
        if not train_seqs:
            # Fall back to 10-demo if full dataset not found
            print("[Data] Full dataset not found, falling back to 10-demo")
            train_seqs = ['100831', '100832', '100833', '100834', '100835', '100836', '100837']
            val_seqs = ['100838', '100839', '100840']
            train_data_root = DEMO_DATA_ROOT
            val_data_root = DEMO_DATA_ROOT
        else:
            train_data_root = args.train_data_root
            val_data_root = args.val_data_root
    elif args.phase in ('finetune', 'eval'):
        train_seqs = [args.seq]
        val_seqs = []
        train_data_root = args.train_data_root
        val_data_root = args.val_data_root
    else:
        raise ValueError(f"Unknown phase: {args.phase}")

    # Build identity index dynamically
    seq_to_id_idx = {sid: i for i, sid in enumerate(train_seqs)}
    num_identities = len(train_seqs)
    if is_main:
        print(f"[Data] {num_identities} train identities, "
              f"{len(val_seqs)} val identities")

    # ── Data ───────────────────────────────────────────────────────────────
    from src.data.mvhumannetpp import MVHumanNetppDataset

    ds_train = MVHumanNetppDataset(
        data_root=train_data_root, num_frames=T,
        num_views=V, image_size=args.image_size,
        sequence_ids=train_seqs, split='train',
    )
    # Use the dataset's filtered seq_ids (blacklist applied) so all
    # downstream lookups stay consistent.
    train_seqs = ds_train.seq_ids
    num_identities = len(train_seqs)
    # Rebuild mapping from filtered list so indices stay in [0, num_identities)
    seq_to_id_idx = {sid: i for i, sid in enumerate(train_seqs)}

    seq_meta = {}
    for sid in train_seqs:
        n_frames = ds_train._seq_n_frames[sid]
        seq_meta[sid] = {'n_frames': n_frames, 'max_start': n_frames - T}

    if args.phase == 'pretrain':
        total_windows = sum(m['max_start'] + 1 for m in seq_meta.values())
        if is_main:
            print(f"[Data] Pretrain: {len(train_seqs)} train seqs, "
                  f"~{total_windows} total windows")
        if val_seqs:
            ds_val = MVHumanNetppDataset(
                data_root=val_data_root, num_frames=T,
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

        # ── Build coarse sequence set ──────────────────────────────────────
        if args.coarse_ids_file and os.path.exists(args.coarse_ids_file):
            with open(args.coarse_ids_file, 'r') as f:
                coarse_candidates = [line.strip() for line in f if line.strip()]
            train_set = set(train_seqs)
            coarse_train_seqs = [s for s in coarse_candidates if s in train_set]
            if len(coarse_train_seqs) < args.coarse_seqs:
                extra = [s for s in train_seqs if s not in set(coarse_train_seqs)]
                coarse_train_seqs += extra[:args.coarse_seqs - len(coarse_train_seqs)]
            coarse_train_seqs = coarse_train_seqs[:args.coarse_seqs]
            if is_main:
                print(f"[Coarse] {len(coarse_train_seqs)} IDs from {args.coarse_ids_file}")
        else:
            coarse_train_seqs = train_seqs[:args.coarse_seqs]
        fine_train_seqs = train_seqs
    else:
        sid = args.seq
        total_frames_avail = seq_meta[sid]['n_frames']
        max_start = seq_meta[sid]['max_start']
        print(f"[Data] seq={sid}: {total_frames_avail} frames, "
              f"{max_start + 1} valid start positions")

        ds_full = MVHumanNetppDataset(
            data_root=train_data_root, num_frames=total_frames_avail,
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
    # Set num_identities dynamically based on discovered sequence count
    if hasattr(cfg.model, 'identity'):
        cfg.model.identity.num_identities = num_identities
    from src.models.d_lhm_v9 import DLHMv9
    model = DLHMv9(cfg).to(DEVICE)
    if world_size > 1:
        dist.barrier()
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank,
            find_unused_parameters=True,
        )
    raw_model = model.module if world_size > 1 else model
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main:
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
        raw_model.freeze_motion()
        trainable_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable params after freeze: {trainable_after:,}")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    H = W = args.image_size
    total_frames_str = str(total_frames_avail) if total_frames_avail else 'on-the-fly'
    if is_main:
        print(f"Phase={args.phase}, UV={args.uv}, feat={args.feat}, base_ch={args.base_ch}, "
              f"V={V}, T_window={T}, total_frames={total_frames_str}, "
              f"temporal={args.temporal_type}, deform=on, "
              f"lpips={args.lpips_net}, lpips_w={args.lpips_weight}")
        if not args.no_v8:
            print(f"v8 mechanisms: uv_dropout={args.uv_dropout_rate}, "
                  f"temporal_gate={args.temporal_gate_on}, "
                  f"delta_loss_w={args.delta_loss_weight}")
        print(f"v9: canonical_offset_w={args.canonical_offset_weight}, "
              f"nonrigid_reg_w={args.nonrigid_reg_weight}, "
              f"nr_reg_weight={args.nr_reg_weight}, "
              f"body_part_canonical={args.body_part_canonical_weight}")
        print(f"Semantic losses: entropy={args.semantic_entropy_weight}, "
              f"smoothness={args.semantic_smoothness_weight}, "
              f"rigidity_prior={args.body_rigidity_prior_weight}")
        if args.phase == 'pretrain':
            print(f"Coarse->Fine: coarse_steps={args.coarse_steps}, "
                  f"coarse_seqs={len(coarse_train_seqs)} "
                  f"({','.join(coarse_train_seqs[:5])}...), "
                  f"fine_seqs={len(fine_train_seqs)}, "
                  f"LR: warmup={args.warmup_steps}steps, "
                 f"{args.peak_lr:.0e}->{args.mid_lr:.0e}->{args.min_lr:.0e}")
        print(f"Starting Stage 3 v9 {args.phase} -> {args.out}")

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

    # ── Coarse-to-fine LR schedule (with warmup) ──────────────────────────
    # LR scale is halved on each NaN-induced restore to prevent re-divergence
    lr_scale = 1.0

    warmup_steps = args.warmup_steps

    def get_lr(step):
        if step < args.coarse_steps:
            # Warmup phase (first warmup_steps of coarse)
            if step < warmup_steps:
                lr = args.peak_lr * (step + 1) / warmup_steps
            else:
                warmup_end_step = warmup_steps
                coarse_decay_steps = max(args.coarse_steps - warmup_end_step, 1)
                progress = (step - warmup_end_step) / coarse_decay_steps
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

    # Save initial checkpoint (model + optimizer) for NaN recovery
    init_ckpt_path = f'{args.out}/model_initial.pt'
    init_opt_path   = f'{args.out}/optimizer_initial.pt'
    if is_main:
        torch.save(model.state_dict(), init_ckpt_path)
        torch.save(optimizer.state_dict(), init_opt_path)

    # ── CSV logging ───────────────────────────────────────────────────────
    csv_path = f'{args.out}/psnr_curve.csv'
    csv_fields = (['step', 'window_start', 'seq_id']
                  + ['fg_psnr', 'fg_ssim']
                  + [f'psnr_t{t}' for t in range(T)]
                  + [f'ssim_t{t}' for t in range(T)]
                  + ['rgb_loss', 'ssim_loss', 'mask_loss',
                     'depth_loss', 'normal_loss',
                     'vel_loss', 'accel_loss', 'offset_loss',
                     'nonrigid_reg_loss',
                     'lpips_loss', 'rigidity_entropy',
                     'sem_entropy', 'sem_smoothness', 'body_rig_prior',
                     'residual_sparsity',
                     'loss'])
    csv_file   = open(csv_path, 'w', newline='') if is_main else None
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields) if is_main else None
    if is_main:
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

    # ── Training loop ──────────────────────────────────────────────────────
    t_start = time.time()
    for step in range(args.steps + 1):
        for pg in optimizer.param_groups:
            pg['lr'] = get_lr(step) * lr_scale

        if step < args.coarse_steps:
            active_seqs = coarse_train_seqs
            phase_tag = 'C'
        else:
            if step == args.coarse_steps and is_main:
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
        # V8 auxiliary losses are DISABLED during coarse phase to prevent
        # numerical instability in semantic/rigidity/residual heads before
        # the base RGB decoder converges.
        is_fine = (step >= args.coarse_steps)
        canon = out['canonical_gaussians']
        mesh_pos = raw_model.uv_xyz_lut[raw_model.uv_valid_mask].unsqueeze(0).to(DEVICE)

        rigidity_entropy_loss = torch.tensor(0.0, device=DEVICE)
        if is_fine and canon.rigidity_score is not None and args.rigidity_entropy_weight > 0:
            r = canon.rigidity_score.squeeze(-1).clamp(1e-6, 1 - 1e-6)
            H = -(r * torch.log(r) + (1 - r) * torch.log(1 - r))
            rigidity_entropy_loss = H.mean()

        # ---- v9: Body-part-weighted canonical offset (strengthened weight) ----
        N_persistent = int(raw_model.uv_valid_mask.sum().item())
        persistent_means = canon.means[:, :N_persistent, :]
        offset_sq = ((persistent_means - mesh_pos) ** 2).mean(dim=-1)  # (B, N_p)

        if args.body_part_canonical_weight and hasattr(raw_model, 'body_part_weight_map'):
            bp_weights = raw_model.body_part_weight_map[raw_model.uv_valid_mask].to(DEVICE)
            bp_weights = bp_weights.unsqueeze(0)  # (1, N_p)
            if is_fine and canon.rigidity_score is not None:
                rig = canon.rigidity_score[:, :N_persistent].squeeze(-1)
                offset_loss = (bp_weights * rig * offset_sq).mean() + 0.01 * rig.mean()
            else:
                offset_loss = (bp_weights * offset_sq).mean()
        else:
            offset_sq_p = offset_sq.mean()
            if is_fine and canon.rigidity_score is not None:
                rig = canon.rigidity_score[:, :N_persistent].squeeze(-1)
                offset_loss = (rig * offset_sq).mean() + 0.01 * rig.mean()
            else:
                offset_loss = offset_sq_p

        # ---- v9: Non-rigid residual regularisation ----
        nonrigid_reg_loss = torch.tensor(0.0, device=DEVICE)
        if args.nonrigid_reg_weight > 0 and out.get('nonrigid_delta_mu') is not None:
            nr_delta = out['nonrigid_delta_mu']  # (B, T, N_gs, 3)
            nonrigid_reg_loss = nr_delta.norm(dim=-1).square().mean()

        # ---- Semantic losses (fine phase only) ----
        sem_entropy = torch.tensor(0.0, device=DEVICE)
        sem_smoothness = torch.tensor(0.0, device=DEVICE)
        body_rig_prior = torch.tensor(0.0, device=DEVICE)
        if (is_fine and canon.semantic_logits is not None and canon.rigidity_score is not None
                and raw_model.semantic_loss is not None):
            sem_persistent = canon.semantic_logits[:, :N_persistent, :]
            rig_persistent = canon.rigidity_score[:, :N_persistent]
            sem_losses = raw_model.semantic_loss(
                sem_persistent, rig_persistent,
                raw_model.uv_valid_mask, raw_model.uv_resolution,
            )
            sem_entropy = sem_losses['semantic_entropy']
            sem_smoothness = sem_losses['semantic_smoothness']
            body_rig_prior = sem_losses['body_rigidity_prior']

        # ---- v7: Residual confidence sparsity (fine phase only) ----
        residual_sparsity_loss = torch.tensor(0.0, device=DEVICE)
        if is_fine and 'residual_confidences' in out:
            residual_sparsity_loss = out['residual_confidences'].mean()

        # ---- Guard each loss component against NaN/Inf ----
        _comp_nan_count = [0]  # mutable counter in closure

        def _safe_loss(val, name, weight=1.0):
            """Zero out NaN/Inf loss components, count them for recovery."""
            if torch.isnan(val) or torch.isinf(val):
                _comp_nan_count[0] += 1
                if is_main:
                    print(f"  [COMP-NaN] Step {step}: {name}={val.item():.4f} "
                          f"→ zeroed (seq={global_seq})")
                return torch.tensor(0.0, device=DEVICE)
            return weight * val

        loss = (_safe_loss(rgb_loss, 'rgb')
                + _safe_loss(ssim_loss, 'ssim', args.ssim_weight)
                + _safe_loss(mask_loss, 'mask', 0.1)
                + _safe_loss(depth_loss, 'depth', args.depth_weight)
                + _safe_loss(normal_loss, 'normal', args.normal_weight)
                + _safe_loss(vel_loss, 'vel', args.vel_weight)
                + _safe_loss(accel_loss, 'accel', args.accel_weight)
                + _safe_loss(offset_loss, 'offset', args.canonical_offset_weight)
                + _safe_loss(nonrigid_reg_loss, 'nonrigid_reg', args.nonrigid_reg_weight)
                + _safe_loss(rigidity_entropy_loss, 'rigidity_entropy',
                             args.rigidity_entropy_weight)
                + _safe_loss(sem_entropy, 'sem_entropy',
                             args.semantic_entropy_weight)
                + _safe_loss(sem_smoothness, 'sem_smoothness',
                             args.semantic_smoothness_weight)
                + _safe_loss(body_rig_prior, 'body_rig_prior',
                             args.body_rigidity_prior_weight)
                + _safe_loss(residual_sparsity_loss, 'residual_sparsity',
                             args.residual_sparsity_weight))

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

        # ---- DDP: ensure all forward outputs participate in loss ----
        if canon.semantic_logits is not None:
            loss = loss + 1e-12 * canon.semantic_logits.mean()
        if canon.rigidity_score is not None:
            loss = loss + 1e-12 * canon.rigidity_score.mean()
        if 'residual_confidences' in out:
            loss = loss + 1e-12 * out['residual_confidences'].mean()
        if 'nonrigid_delta_mu' in out:
            loss = loss + 1e-12 * out['nonrigid_delta_mu'].mean()

        # ---- Model-corruption detection via component NaN streak ----
        # Track two kinds of NaN streaks:
        #   (a) 3+ components NaN in one step → severe → restore immediately (≥3)
        #   (b) 1+ component NaN persistent for many steps → creeping corruption → restore at ≥10
        if _comp_nan_count[0] >= 3:
            comp_nan_streak = getattr(raw_model, '_comp_nan_streak', 0) + 1
        else:
            comp_nan_streak = 0
        raw_model._comp_nan_streak = comp_nan_streak

        if _comp_nan_count[0] >= 1:
            single_nan_streak = getattr(raw_model, '_single_nan_streak', 0) + 1
        else:
            single_nan_streak = 0
        raw_model._single_nan_streak = single_nan_streak

        # Check encoder NaN flag (set in UVBackProjEncoder.forward)
        encoder_nan = getattr(raw_model.encoder, '_nan_in_encoder', False)
        encoder_nan_loc = getattr(raw_model.encoder, '_nan_location', None)
        if encoder_nan:
            if is_main:
                print(f"  [ENC-NaN] Step {step}: NaN in encoder stage '{encoder_nan_loc}' "
                      f"→ sanitized, will skip step", flush=True)
            raw_model.encoder._nan_in_encoder = False
            raw_model.encoder._nan_location = None

        # Check temporal module NaN flag (set in TemporalConv3D.forward)
        temporal_nan = False
        temporal_nan_loc = None
        if hasattr(raw_model, 'temporal_module') and raw_model.temporal_module is not None:
            temporal_nan = getattr(raw_model.temporal_module, '_nan_in_temporal', False)
            temporal_nan_loc = getattr(raw_model.temporal_module, '_nan_location', None)
            if temporal_nan:
                if is_main:
                    print(f"  [TMP-NaN] Step {step}: NaN in temporal stage '{temporal_nan_loc}' "
                          f"→ sanitized, will skip step", flush=True)
                raw_model.temporal_module._nan_in_temporal = False
                raw_model.temporal_module._nan_location = None

        # Check decoder NaN flag (set by stage-by-stage checks in MultiHeadUNet)
        decoder_nan = getattr(raw_model.gaussian_decoder, '_nan_in_decoder', False)
        decoder_nan_loc = getattr(raw_model.gaussian_decoder, '_nan_location', None)
        if decoder_nan:
            if is_main:
                print(f"  [DEC-NaN] Step {step}: NaN in decoder stage '{decoder_nan_loc}' "
                      f"→ sanitized, will skip step", flush=True)
            raw_model.gaussian_decoder._nan_in_decoder = False
            raw_model.gaussian_decoder._nan_location = None

        module_nan = encoder_nan or temporal_nan or decoder_nan
        loss_nan = (torch.isnan(loss) or torch.isinf(loss)
                    or comp_nan_streak >= 3
                    or single_nan_streak >= 10)

        if loss_nan:
            # Loss NaN or persistent component NaN → model may be corrupted
            nan_count = getattr(raw_model, '_nan_streak', 0) + 1
            raw_model._nan_streak = nan_count
            reason = "loss NaN/inf" if torch.isnan(loss) or torch.isinf(loss) \
                     else f"comp_nan_streak={comp_nan_streak} single_nan_streak={single_nan_streak}"
            if is_main:
                print(f"  [WARN] Step {step}: {reason}, "
                      f"seq={global_seq} win_start={start_idx}, "
                      f"skipping backward")
            optimizer.zero_grad()
            # Restore model AND optimizer from initial checkpoint
            restored = False
            if os.path.exists(init_ckpt_path):
                ckpt = torch.load(init_ckpt_path, map_location=DEVICE, weights_only=True)
                model.load_state_dict(ckpt)
                if os.path.exists(init_opt_path):
                    opt_ckpt = torch.load(init_opt_path, map_location=DEVICE, weights_only=True)
                    optimizer.load_state_dict(opt_ckpt)
                if is_main:
                    print(f"  [WARN] Restored model+optimizer from initial checkpoint")
                restored = True
            elif os.path.exists(latest_path):
                ckpt = torch.load(latest_path, map_location=DEVICE, weights_only=True)
                model.load_state_dict(ckpt)
                if is_main:
                    print(f"  [WARN] Restored model from {latest_path} (no init ckpt)")
                restored = True
            if not restored:
                if is_main:
                    print(f"  [FATAL] No checkpoint available for NaN recovery!")
            else:
                # Halve LR to prevent re-divergence at the same LR
                old_scale = lr_scale
                lr_scale = max(lr_scale * 0.5, 1.0 / 16.0)
                if is_main:
                    print(f"  [WARN] LR scale: {old_scale:.4f} → {lr_scale:.4f} "
                          f"(effective peak={args.peak_lr * lr_scale:.1e})")
            # Halt if loss NaN persists too long
            if nan_count >= 50:
                if is_main:
                    print(f"  [FATAL] {nan_count} consecutive loss-NaN steps — halting training")
                break

        elif module_nan and not loss_nan:
            # Module NaN (encoder/temporal/decoder) with clean loss →
            # NaN was sanitized in-place in the module, skip this step but keep model+LR
            optimizer.zero_grad()
            module_streak = getattr(raw_model, '_module_nan_streak', 0) + 1
            raw_model._module_nan_streak = module_streak
            if is_main:
                print(f"  [WARN] Step {step}: module NaN (enc={encoder_nan} tmp={temporal_nan} "
                      f"dec={decoder_nan}), seq={global_seq}, "
                      f"streak={module_streak} — skipping step, keeping model+LR")
            if module_streak >= 5:
                if is_main:
                    print(f"  [WARN] Step {step}: {module_streak} consecutive module-NaN "
                          f"→ restoring from initial checkpoint")
                if os.path.exists(init_ckpt_path):
                    ckpt = torch.load(init_ckpt_path, map_location=DEVICE, weights_only=True)
                    model.load_state_dict(ckpt)
                    if os.path.exists(init_opt_path):
                        opt_ckpt = torch.load(init_opt_path, map_location=DEVICE, weights_only=True)
                        optimizer.load_state_dict(opt_ckpt)
                    if is_main:
                        print(f"  [WARN] Restored model+optimizer from initial checkpoint")
                old_scale = lr_scale
                lr_scale = max(lr_scale * 0.5, 1.0 / 16.0)
                if is_main:
                    print(f"  [WARN] LR scale: {old_scale:.4f} → {lr_scale:.4f} "
                          f"(effective peak={args.peak_lr * lr_scale:.1e})")
                raw_model._module_nan_streak = 0
        else:
            raw_model._nan_streak = 0
            raw_model._comp_nan_streak = 0  # always reset multi-component streak on clean step
            raw_model._grad_nan_streak = 0  # reset grad-NaN streak on clean forward
            raw_model._module_nan_streak = 0  # reset module-NaN streak on clean step
            if _comp_nan_count[0] == 0:
                raw_model._single_nan_streak = 0  # only reset when truly clean
            loss.backward()

            # Check for NaN/Inf in gradients BEFORE clipping (NaN grads would
            # poison clip_grad_norm_ and spread to all parameters)
            grad_nan = False
            grad_nan_params = []
            for pname, p in model.named_parameters():
                if p.grad is not None:
                    nan_count = torch.isnan(p.grad).sum().item()
                    inf_count = torch.isinf(p.grad).sum().item()
                    if nan_count > 0 or inf_count > 0:
                        grad_nan = True
                        grad_nan_params.append((pname, nan_count, inf_count, p.grad.numel()))
            if grad_nan:
                if is_main:
                    print(f"  [GRAD-NaN] Step {step}: {len(grad_nan_params)} params with NaN/Inf grads "
                          f"(seq={global_seq}, win_start={start_idx})")
                    for pname, nc, ic, total in grad_nan_params[:8]:  # cap at 8 to avoid log flood
                        print(f"    {pname}: nan={nc}/{total} inf={ic}/{total}")
                # Forward was clean, backward has NaN → numerical issue with this batch.
                # Don't restore model (weights are fine), just skip the optimizer step.
                optimizer.zero_grad()
                # Track consecutive grad-NaN events separately from forward NaN
                grad_nan_streak = getattr(raw_model, '_grad_nan_streak', 0) + 1
                raw_model._grad_nan_streak = grad_nan_streak
                if is_main:
                    print(f"  [WARN] Step {step}: NaN gradient (forward clean), "
                          f"seq={global_seq} win_start={start_idx}, "
                          f"grad_nan_streak={grad_nan_streak} — skipping step, "
                          f"keeping model+optimizer+LR")
                # Only restore if gradient NaN persists many times consecutively
                # (indicates actual weight corruption from accumulated fp16 errors)
                if grad_nan_streak >= 5:
                    if is_main:
                        print(f"  [WARN] Step {step}: {grad_nan_streak} consecutive grad-NaN "
                              f"→ restoring from initial checkpoint")
                    if os.path.exists(init_ckpt_path):
                        ckpt = torch.load(init_ckpt_path, map_location=DEVICE, weights_only=True)
                        model.load_state_dict(ckpt)
                        if os.path.exists(init_opt_path):
                            opt_ckpt = torch.load(init_opt_path, map_location=DEVICE, weights_only=True)
                            optimizer.load_state_dict(opt_ckpt)
                        if is_main:
                            print(f"  [WARN] Restored model+optimizer from initial checkpoint")
                    old_scale = lr_scale
                    lr_scale = max(lr_scale * 0.5, 1.0 / 16.0)
                    if is_main:
                        print(f"  [WARN] LR scale: {old_scale:.4f} → {lr_scale:.4f} "
                              f"(effective peak={args.peak_lr * lr_scale:.1e})")
                    raw_model._grad_nan_streak = 0
                    raw_model._nan_streak = getattr(raw_model, '_nan_streak', 0) + 1
            else:
                # Clip gradients and monitor for explosions
                g_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if g_norm > 10.0 and is_main:
                    print(f"  [GRAD] Step {step}: gradient norm={g_norm:.1f} before clip → "
                          f"clipped to 1.0")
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
        nr_val = nonrigid_reg_loss.item()
        re_val = rigidity_entropy_loss.item()
        lpips_val = lpips_loss_val.item() if isinstance(lpips_loss_val, torch.Tensor) else lpips_loss_val
        se_val = sem_entropy.item()
        ss_val = sem_smoothness.item()
        br_val = body_rig_prior.item()
        res_val = residual_sparsity_loss.item()
        del loss, rgb_loss, ssim_loss, mask_loss, depth_loss, normal_loss
        del vel_loss, accel_loss, offset_loss, nonrigid_reg_loss, rigidity_entropy_loss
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
            if is_main:
                print(f"  Step {step:4d}{phase_str} | win=[{start_idx}:{start_idx+T}] "
                      f"gf={global_frame:03d}{seq_str} | loss={loss_val:.6f} | "
                      f"PSNR={psnr_mean:.3f}dB [{pf_str}]"
                      f" | SSIM={ssim_mean:.3f} [{sf_str}]"
                      f" | rgb={rgb_val:.6f} ssim={ssim_val:.6f}"
                      f" mask={mask_val:.6f}"
                      f" depth={depth_val:.6f} normal={normal_val:.6f}"
                      f" vel={vel_val:.6f} accel={accel_val:.6f}"
                      f" off={off_val:.6f} nr={nr_val:.6f}"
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
                   'nonrigid_reg_loss': round(nr_val, 6),
                   'lpips_loss': round(lpips_val, 6),
                   'rigidity_entropy': round(re_val, 6),
                   'sem_entropy': round(se_val, 6),
                   'sem_smoothness': round(ss_val, 6),
                   'body_rig_prior': round(br_val, 6),
                   'residual_sparsity': round(res_val, 6),
                   'loss': round(loss_val, 6)}
            if is_main and (not log_rows or log_rows[-1]['step'] != step):
                log_rows.append(row)
                csv_writer.writerow(row)
                csv_file.flush()

        # ── Vis checkpoint ─────────────────────────────────────────────────
        if step % args.vis_every == 0:
            with torch.no_grad():
                if is_main:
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
                                    title=f'Stage 3 v9 Multi-Identity '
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
                    if is_main:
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

    if is_main:
        csv_file.close()

    # ── Final evaluation ──────────────────────────────────────────────────
    if is_main:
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

    if is_main:
        if all_final_psnr:
            mp = sum(all_final_psnr) / len(all_final_psnr)
            ms = sum(all_final_ssim) / len(all_final_ssim)
            ml = sum(all_final_lpips) / len(all_final_lpips)
            print(f"  Mean fg-PSNR: {mp:.3f} dB")
            print(f"  Mean fg-SSIM: {ms:.3f}")
            print(f"  Mean fg-LPIPS: {ml:.6f}")
            print(f"  v9: canonical_offset_w={args.canonical_offset_weight}, "
                  f"nonrigid_reg_w={args.nonrigid_reg_weight}, "
                  f"body_part_canonical={args.body_part_canonical_weight}")
            if not args.no_v8:
                print(f"  v8: uv_dropout={args.uv_dropout_rate}, "
                      f"temporal_gate={args.temporal_gate_on}, "
                      f"delta_loss_w={args.delta_loss_weight}")
            props = torch.cuda.get_device_properties(torch.device(DEVICE))
            print(f"  GPU: {props.name} ({props.total_memory/1024**3:.0f} GB)")
            print(f"  Config: T_window={T}, temporal={args.temporal_type}, deform=on")

        print(f"\n{'='*60}")
        print(f"Saved to {args.out}/vis/")
        print(f"Model checkpoints: {latest_path}, {best_path}")
        print(f"CSV: {csv_path}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
