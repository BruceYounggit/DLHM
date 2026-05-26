"""
Analyze rigidity_score distribution after Stage 2 training.

Loads a trained model, runs inference on a few windows, and:
1. Prints rigidity_score histogram (body vs cloth separation)
2. Visualizes rigidity_score on UV map
3. Computes correlation between rigidity and per-Gaussian motion

Usage:
    python DLHM/src/tests/analyze_rigidity.py \
        --ckpt DLHM/results/stage2/v1_full/model_final.pt \
        --seq 100831 --gpu 1
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import numpy as np
import torch
from omegaconf import OmegaConf

CFG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT = '/mnt/d/Datasets/MVHumanNet++/mvhumannet++_10demo/main'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--seq', type=str, default='100831')
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--num_windows', type=int, default=5, help='Number of random windows to analyze')
    parser.add_argument('--uv', type=int, default=256)
    parser.add_argument('--feat', type=int, default=256)
    parser.add_argument('--base_ch', type=int, default=32)
    parser.add_argument('--num_frames', type=int, default=4)
    parser.add_argument('--num_views', type=int, default=2)
    parser.add_argument('--out', type=str, default='DLHM/results/stage2/v1_full')
    args = parser.parse_args()

    DEVICE = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'

    # Load config and model
    cfg = OmegaConf.load(CFG_PATH)
    cfg.training.stage = 1
    cfg.model.uv_resolution = args.uv
    cfg.model.feature_dim = args.feat
    cfg.model.decoder.base_channels = args.base_ch
    cfg.model.temporal.enabled = True
    cfg.model.temporal.type = 'avg_pool'
    cfg.model.deformation.enabled = True
    cfg.debug.image_size = 256
    cfg.debug.num_frames = args.num_frames
    cfg.debug.num_views = args.num_views

    from src.models.d_lhm import DLHM
    model = DLHM(cfg).to(DEVICE)
    model.eval()

    if os.path.exists(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ckpt, strict=False)
        print(f"[Load] Checkpoint loaded from {args.ckpt}")
    else:
        print(f"[WARN] Checkpoint not found: {args.ckpt}, using random init")

    # Load data
    from src.data.mvhumannetpp import MVHumanNetppDataset
    ds = MVHumanNetppDataset(
        data_root=DATA_ROOT, num_frames=60,
        num_views=args.num_views, image_size=256,
        sequence_ids=[args.seq], split='train',
    )
    item = ds[0]
    batch_full = {
        'images': item['images'].unsqueeze(0),
        'masks': item['masks'].unsqueeze(0),
        'Ks': item['Ks'].unsqueeze(0),
        'viewmats': item['viewmats'].unsqueeze(0),
        'smplx_params': {k: v.unsqueeze(0) for k, v in item['smplx_params'].items()},
    }
    total_frames = batch_full['images'].shape[2]
    T = args.num_frames
    max_start = total_frames - T

    # Collect rigidity stats over multiple windows
    all_rigidity = []
    all_offsets = []
    all_velocity = []

    print(f"\nAnalyzing rigidity over {args.num_windows} random windows...")
    for wi in range(args.num_windows):
        import random
        si = random.randint(0, max_start)

        batch = {
            'images': batch_full['images'][:, :, si:si+T].to(DEVICE),
            'masks': batch_full['masks'][:, :, si:si+T].to(DEVICE),
            'Ks': batch_full['Ks'].to(DEVICE),
            'viewmats': batch_full['viewmats'].to(DEVICE),
            'smplx_params': {
                k: v[:, si:si+T].to(DEVICE)
                for k, v in batch_full['smplx_params'].items()
            },
        }

        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(batch)

        canon = out['canonical_gaussians']
        rig = canon.rigidity_score.squeeze(-1).cpu()  # (B, N_gs)

        # Offset from mesh
        mesh_pos = model.uv_xyz_lut[model.uv_valid_mask].unsqueeze(0)
        offset = (canon.means.cpu() - mesh_pos).norm(dim=-1)  # (B, N_gs)

        # Per-Gaussian velocity (if available)
        if out.get('delta_mu') is not None:
            delta_mu = out['delta_mu'].cpu()  # (B, T-1, N_gs, 3)
            avg_vel = delta_mu.norm(dim=-1).mean(dim=1)  # (B, N_gs)
        else:
            avg_vel = torch.zeros_like(offset)

        all_rigidity.append(rig)
        all_offsets.append(offset)
        all_velocity.append(avg_vel)

        print(f"  Window {wi+1}: start={si}, "
              f"rigidity μ={rig.mean().item():.3f} σ={rig.std().item():.3f} "
              f"[{rig.min().item():.3f}, {rig.max().item():.3f}]")

    # Concatenate
    rig_all = torch.cat(all_rigidity, dim=1).squeeze(0)  # (total_N_gs,)
    off_all = torch.cat(all_offsets, dim=1).squeeze(0)
    vel_all = torch.cat(all_velocity, dim=1).squeeze(0)

    # Histogram analysis
    print(f"\n{'='*60}")
    print(f"Rigidity Score Distribution (N={rig_all.numel()} Gaussians)")
    print(f"  Mean:   {rig_all.mean().item():.4f}")
    print(f"  Std:    {rig_all.std().item():.4f}")
    print(f"  Min:    {rig_all.min().item():.4f}")
    print(f"  Max:    {rig_all.max().item():.4f}")

    # Binned analysis
    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    print(f"\n  Histogram:")
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i+1]
        count = ((rig_all >= lo) & (rig_all < hi)).sum().item()
        pct = 100.0 * count / rig_all.numel()
        # Mean offset in this bin
        in_bin = (rig_all >= lo) & (rig_all < hi)
        mean_off = off_all[in_bin].mean().item() * 100 if in_bin.any() else 0  # cm
        mean_vel = vel_all[in_bin].mean().item() * 100 if in_bin.any() else 0
        bar = '█' * int(pct / 2)
        print(f"    [{lo:.1f}-{hi:.1f}): {count:7d} ({pct:5.1f}%) "
              f"| offset={mean_off:.2f}cm | vel={mean_vel:.3f}cm {bar}")

    # Correlation analysis
    rig_np = rig_all.numpy()
    off_np = off_all.numpy()
    vel_np = vel_all.numpy()
    corr_rig_off = np.corrcoef(rig_np, off_np)[0, 1]
    corr_rig_vel = np.corrcoef(rig_np, vel_np)[0, 1]
    print(f"\n  Correlation(rigidity, offset):   {corr_rig_off:.4f}")
    print(f"  Correlation(rigidity, velocity): {corr_rig_vel:.4f}")

    # UV map visualization
    H = W = args.uv
    rig_map = torch.zeros(H, W)
    rig_map[model.uv_valid_mask.cpu()] = rig_all[:model.uv_valid_mask.sum()]
    rig_map = rig_map.numpy()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    im0 = axes[0].imshow(rig_map, cmap='coolwarm', vmin=0, vmax=1)
    axes[0].set_title('Rigidity Score (0=flexible, 1=rigid)')
    plt.colorbar(im0, ax=axes[0])

    off_map = torch.zeros(H, W)
    off_map[model.uv_valid_mask.cpu()] = off_all[:model.uv_valid_mask.sum()]
    im1 = axes[1].imshow(off_map.numpy() * 100, cmap='viridis')
    axes[1].set_title('Canonical Offset (cm)')
    plt.colorbar(im1, ax=axes[1])

    vel_map = torch.zeros(H, W)
    vel_map[model.uv_valid_mask.cpu()] = vel_all[:model.uv_valid_mask.sum()]
    im2 = axes[2].imshow(vel_map.numpy() * 100, cmap='plasma')
    axes[2].set_title('Mean Per-Frame Velocity (cm)')
    plt.colorbar(im2, ax=axes[2])

    os.makedirs(f'{args.out}/vis', exist_ok=True)
    figpath = f'{args.out}/vis/rigidity_analysis.png'
    plt.tight_layout()
    plt.savefig(figpath, dpi=150)
    print(f"\nSaved rigidity UV map to {figpath}")

    # Histogram plot
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
    axes2[0].hist(rig_np, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
    axes2[0].set_xlabel('Rigidity Score')
    axes2[0].set_ylabel('Count')
    axes2[0].set_title('Rigidity Score Histogram')
    axes2[0].axvline(x=rig_np.mean(), color='red', linestyle='--', label=f'μ={rig_np.mean():.3f}')
    axes2[0].legend()

    axes2[1].scatter(rig_np[::50], off_np[::50] * 100, s=1, alpha=0.3, c='steelblue')
    axes2[1].set_xlabel('Rigidity Score')
    axes2[1].set_ylabel('Canonical Offset (cm)')
    axes2[1].set_title(f'Rigidity vs Offset (r={corr_rig_off:.3f})')

    figpath2 = f'{args.out}/vis/rigidity_histogram.png'
    plt.tight_layout()
    plt.savefig(figpath2, dpi=150)
    print(f"Saved rigidity histogram to {figpath2}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
