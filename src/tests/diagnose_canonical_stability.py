"""
Diagnose canonical space stability: fix one identity, input different frames,
extract persistent Gaussian canonical XYZ, measure per-Gaussian displacement
across frames.

If canonicalization works correctly, the same identity with different input
frames should produce near-identical canonical Gaussian positions (displacement
< 1-2 mm for most Gaussians).

Usage:
  python DLHM/src/tests/diagnose_canonical_stability.py \
    --ckpt DLHM/results/stage3/v8_v32_c3000/model_best.pt \
    --seq 100981 --num_windows 6 --out DLHM/results/canonical_diag/
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

CFG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')


def parse_args():
    p = argparse.ArgumentParser(description='Canonical space stability diagnosis')
    p.add_argument('--ckpt', type=str, required=True, help='Path to model checkpoint (.pt)')
    p.add_argument('--seq', type=str, default=None,
                   help='Identity sequence ID to test (default: pick random from dataset)')
    p.add_argument('--num_windows', type=int, default=6,
                   help='Number of different time windows to sample')
    p.add_argument('--num_frames', type=int, default=8, help='Frames per window (T)')
    p.add_argument('--num_views', type=int, default=4, help='Views per frame (V)')
    p.add_argument('--image_size', type=int, default=512)
    p.add_argument('--uv', type=int, default=256)
    p.add_argument('--feat', type=int, default=256)
    p.add_argument('--base_ch', type=int, default=64)
    p.add_argument('--out', type=str, default='DLHM/results/canonical_diag/')
    p.add_argument('--device', type=str, default='cuda:0')
    return p.parse_args()


# ---- Batch loading via dataset API ----

def load_window_batch(ds, seq_id, start_frame, num_frames, num_views, device):
    """Load one T-frame window using the dataset's get_specific_window."""
    cam_ids = ds.all_cam_ids[:num_views]
    item = ds.get_specific_window(seq_id, start_frame, num_frames, cam_ids)

    # get_specific_window returns (V, T, ...) — already matches model's (B=1, V, T, ...)
    batch = {
        'images': item['images'].unsqueeze(0).to(device),
        'masks':  item['masks'].unsqueeze(0).to(device),
        'Ks':     item['Ks'].unsqueeze(0).to(device),
        'viewmats': item['viewmats'].unsqueeze(0).to(device),
        'smplx_params': {
            k: v.unsqueeze(0).to(device)
            for k, v in item['smplx_params'].items()
        },
    }
    return batch


# ---- Model loading ----

def _discover_identity_dirs(data_root):
    seqs = sorted([
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d)) and d.isdigit()
    ])
    return seqs


def load_model(args, cfg, device):
    from src.data.mvhumannetpp import MVHumanNetppDataset

    # Probe dataset to set num_identities
    train_data_root = '/mnt/d/Datasets/MVHumanNet++/train'
    all_seqs = _discover_identity_dirs(train_data_root)
    ds_probe = MVHumanNetppDataset(
        data_root=train_data_root, num_frames=args.num_frames,
        num_views=args.num_views, image_size=args.image_size,
        sequence_ids=all_seqs, split='train',
    )

    cfg.model.uv_resolution = args.uv
    cfg.model.feature_dim = args.feat
    cfg.model.decoder.base_channels = args.base_ch
    cfg.model.temporal.enabled = True
    cfg.model.temporal.type = 'temporal_conv3d'
    cfg.model.deformation.enabled = True
    cfg.model.deformation.max_offset_cm = 5.0
    cfg.model.deformation.hidden_dim = 256
    cfg.model.deformation.num_layers = 7
    cfg.model.identity.num_identities = len(ds_probe.seq_ids)
    cfg.training.stage = 1  # enable residual head, deformation, etc.
    cfg.debug.image_size = args.image_size
    cfg.debug.num_frames = args.num_frames
    cfg.debug.num_views = args.num_views

    from src.models.d_lhm_v8 import DLHMv8
    model = DLHMv8(cfg).to(device)

    # Load checkpoint, stripping DDP/DP prefix
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    ckpt_clean = {}
    for k, v in ckpt.items():
        if k.startswith('module.'):
            ckpt_clean[k[7:]] = v
        else:
            ckpt_clean[k] = v

    missing, unexpected = model.load_state_dict(ckpt_clean, strict=False)
    if missing:
        print(f"[Load] Missing keys: {len(missing)}")
    if unexpected:
        print(f"[Load] Unexpected keys: {len(unexpected)}")

    model.eval()
    return model, ds_probe


def run(args):
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)

    print(f"Loading config from {CFG_PATH}")
    cfg = OmegaConf.load(CFG_PATH)

    print(f"Loading model from {args.ckpt}")
    model, dataset = load_model(args, cfg, device)

    # ---- Select identity ----
    valid_seqs = [s for s in dataset.seq_ids
                  if dataset._seq_n_frames.get(s, 0) >= args.num_frames * 2]
    if not valid_seqs:
        print("No sequences with enough frames!")
        sys.exit(1)

    seq_id = args.seq if args.seq and args.seq in valid_seqs else valid_seqs[0]
    if args.seq and args.seq not in valid_seqs:
        print(f"WARNING: {args.seq} has insufficient frames, using {seq_id}")

    n_frames_total = dataset._seq_n_frames[seq_id]
    print(f"\nSequence {seq_id}: {n_frames_total} total frames")

    max_start = max(n_frames_total - args.num_frames, 0)
    if max_start <= 0:
        print(f"  Only {n_frames_total} frames, can only test 1 window "
              f"(need {args.num_frames})")
        sys.exit(1)

    # Sample equally-spaced windows across the sequence
    step = max(max_start // max(args.num_windows - 1, 1), 1)
    window_starts = sorted(set(range(0, max_start + 1, step)))
    # Ensure last window reaches near end
    if window_starts and window_starts[-1] < max_start:
        window_starts.append(max_start)
    window_starts = window_starts[:args.num_windows]
    if len(window_starts) < 2:
        window_starts = [0, max_start]
    print(f"Testing {len(window_starts)} windows: {window_starts}")

    # ---- Hook to capture persistent_gaussians.means ----
    captured_means = []

    def _hook(module, input, output):
        if hasattr(output, 'means'):
            captured_means.append(output.means.detach().cpu().clone())

    hook = model.gaussian_decoder.register_forward_hook(_hook)

    print("\nExtracting canonical Gaussians for each window...")
    for ws in window_starts:
        batch = load_window_batch(dataset, seq_id, ws, args.num_frames,
                                  args.num_views, device)
        identity_idx = dataset.seq_ids.index(seq_id)
        batch['identity_idx'] = torch.tensor([identity_idx], dtype=torch.long, device=device)
        with torch.no_grad():
            _ = model(batch)
        n_gs = captured_means[-1].shape[1]
        print(f"  Window [{ws}:{ws + args.num_frames}] → {n_gs} Gaussians")

    hook.remove()

    # ---- Analysis ----
    N_windows = len(captured_means)
    N_gs = captured_means[0].shape[1]
    # Ensure all windows have same N_gs
    for i in range(1, N_windows):
        if captured_means[i].shape[1] != N_gs:
            print(f"WARNING: Window {i} has {captured_means[i].shape[1]} Gaussians "
                  f"vs {N_gs}. Truncating to min.")
    min_gs = min(m.shape[1] for m in captured_means)
    all_means = torch.stack([m[0, :min_gs] for m in captured_means], dim=0)  # (W, N, 3)

    # Per-Gaussian: mean pairwise L2 displacement
    max_disp = torch.zeros(min_gs)
    mean_disp = torch.zeros(min_gs)
    n_pairs = 0
    for i in range(N_windows):
        for j in range(i + 1, N_windows):
            d = (all_means[i] - all_means[j]).norm(dim=-1)  # (N,)
            max_disp = torch.maximum(max_disp, d)
            mean_disp = mean_disp + d
            n_pairs += 1
    mean_disp = mean_disp / max(n_pairs, 1)

    # Convert to mm (model operates in meters)
    max_disp_mm = max_disp.numpy() * 1000
    mean_disp_mm = mean_disp.numpy() * 1000

    # ---- Statistics ----
    print(f"\n{'='*60}")
    print(f"Canonical Stability Diagnosis — Sequence {seq_id}")
    print(f"{'='*60}")
    print(f"Gaussian count:            {min_gs}")
    print(f"Mean displacement:         {np.mean(mean_disp_mm):.2f} mm")
    print(f"Median displacement:       {np.median(mean_disp_mm):.2f} mm")
    print(f"Std displacement:          {np.std(mean_disp_mm):.2f} mm")
    print(f"Max displacement:          {np.max(max_disp_mm):.2f} mm")
    print(f"95th percentile mean disp: {np.percentile(mean_disp_mm, 95):.2f} mm")
    print(f"99th percentile mean disp: {np.percentile(mean_disp_mm, 99):.2f} mm")
    print(f"Fraction >1mm:             {(mean_disp_mm > 1).mean() * 100:.1f}%")
    print(f"Fraction >5mm:             {(mean_disp_mm > 5).mean() * 100:.1f}%")
    print(f"Fraction >10mm:            {(mean_disp_mm > 10).mean() * 100:.1f}%")
    print(f"Fraction >20mm:            {(mean_disp_mm > 20).mean() * 100:.1f}%")

    unstable_frac = (mean_disp_mm > 5).mean()
    if unstable_frac > 0.3:
        verdict = "FAILED — canonical space is highly unstable (>30% Gaussians shift >5mm)"
    elif unstable_frac > 0.1:
        verdict = "WARNING — moderate canonical instability (10-30% >5mm)"
    else:
        verdict = "PASS — canonical space is stable (<10% >5mm)"

    print(f"\nVerdict: {verdict}")

    # ---- Visualizations ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Canonical Stability Diagnosis — Seq {seq_id} ({n_frames_total} frames)\n'
                 f'Mean/Median disp = {np.mean(mean_disp_mm):.1f}/{np.median(mean_disp_mm):.1f} mm  '
                 f'|  >1mm: {(mean_disp_mm>1).mean()*100:.0f}%  '
                 f'>5mm: {unstable_frac*100:.0f}%  '
                 f'>10mm: {(mean_disp_mm>10).mean()*100:.0f}%\n'
                 f'Verdict: {verdict}',
                 fontsize=11, fontweight='bold')

    # 1. Histogram of per-Gaussian mean displacement
    ax = axes[0, 0]
    ax.hist(np.clip(mean_disp_mm, 0, 50), bins=100, color='steelblue',
            edgecolor='white', alpha=0.85)
    for thresh, color, label in [(1, 'green', '1mm'), (5, 'orange', '5mm'),
                                  (10, 'red', '10mm'), (20, 'darkred', '20mm')]:
        ax.axvline(x=thresh, color=color, linestyle='--', linewidth=0.8, label=label)
    ax.set_xlabel('Mean displacement (mm)')
    ax.set_ylabel('Gaussian count')
    ax.set_title(f'Per-Gaussian Mean Displacement (N={min_gs})')
    ax.legend(fontsize=7, loc='upper right')

    # 2. Histogram of max displacement (log y)
    ax = axes[0, 1]
    ax.hist(np.clip(max_disp_mm, 0, 100), bins=100, color='coral',
            edgecolor='white', alpha=0.85)
    for thresh, color, label in [(5, 'orange', '5mm'), (20, 'red', '20mm'),
                                  (50, 'darkred', '50mm')]:
        ax.axvline(x=thresh, color=color, linestyle='--', linewidth=0.8, label=label)
    ax.set_xlabel('Max displacement (mm)')
    ax.set_ylabel('Gaussian count')
    ax.set_title('Per-Gaussian Max Displacement (across all window pairs)')
    ax.legend(fontsize=7)

    # 3. CDF
    ax = axes[0, 2]
    sorted_disp = np.sort(mean_disp_mm)
    cum = np.arange(1, len(sorted_disp) + 1) / len(sorted_disp)
    ax.plot(sorted_disp, cum, 'b-', linewidth=1.5)
    ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(x=np.median(mean_disp_mm), color='gray', linestyle=':', alpha=0.5,
               label=f'Median={np.median(mean_disp_mm):.1f}mm')
    ax.axvline(x=np.percentile(mean_disp_mm, 95), color='orange', linestyle='--',
               label=f'P95={np.percentile(mean_disp_mm, 95):.1f}mm')
    ax.set_xlabel('Mean displacement (mm)')
    ax.set_ylabel('Cumulative fraction')
    ax.set_title('CDF of Per-Gaussian Mean Displacement')
    ax.legend(fontsize=8)
    ax.set_xlim(0, min(50, np.percentile(mean_disp_mm, 99)))

    # 4. 3D scatter: first vs last window displacement
    ax = axes[1, 0]
    m0 = all_means[0].numpy()
    m_last = all_means[-1].numpy()
    n_plot = min(5000, min_gs)
    idx_plot = np.random.choice(min_gs, n_plot, replace=False)
    d_plot = np.clip(np.linalg.norm(m0[idx_plot] - m_last[idx_plot], axis=-1) * 1000,
                     0, 30)
    scatter = ax.scatter(m0[idx_plot, 0], m0[idx_plot, 1],
                         c=d_plot, cmap='hot', s=1.5, alpha=0.7, vmin=0, vmax=20)
    plt.colorbar(scatter, ax=ax, label='Displacement (mm)', shrink=0.7)
    ax.set_xlabel('Canonical X (m)')
    ax.set_ylabel('Canonical Y (m)')
    ax.set_title(f'Canonical XY: window 0 vs {N_windows - 1}\n'
                 f'(colored by per-Gaussian displacement)')
    ax.set_aspect('equal')

    # 5. Displacement vectors (quiver, subsample)
    ax = axes[1, 1]
    n_q = min(500, min_gs)
    idx_q = np.random.choice(min_gs, n_q, replace=False)
    dx = (m_last[idx_q, 0] - m0[idx_q, 0]) * 1000  # mm
    dy = (m_last[idx_q, 1] - m0[idx_q, 1]) * 1000
    d_mag = np.sqrt(dx**2 + dy**2)
    colors = np.clip(d_mag, 0, 30)
    q = ax.quiver(m0[idx_q, 0], m0[idx_q, 1], dx, dy, colors,
                  cmap='plasma', angles='xy', scale_units='xy',
                  scale=0.5, width=0.003, alpha=0.8)
    plt.colorbar(q, ax=ax, label='Displacement (mm)', shrink=0.7)
    ax.set_xlabel('Canonical X (m)')
    ax.set_ylabel('Canonical Y (m)')
    ax.set_title(f'XY Displacement Vectors\n(window 0 → window {N_windows - 1}, {n_q} samples)')
    ax.set_aspect('equal')

    # 6. UV-space displacement heatmap
    ax = axes[1, 2]
    uv_res = args.uv
    if hasattr(model, 'uv_valid_mask'):
        uv_mask = model.uv_valid_mask.cpu().numpy().flatten()
        if min_gs <= len(uv_mask):
            heatmap_flat = np.full(len(uv_mask), np.nan)
            heatmap_flat[:min_gs] = mean_disp_mm[:min_gs]
            try:
                uv_grid = heatmap_flat.reshape(uv_res, uv_res)
                # Mask invalid UV regions
                mask_grid = uv_mask.reshape(uv_res, uv_res)
                uv_grid[~mask_grid.astype(bool)] = np.nan
                vmax = min(30, np.nanpercentile(uv_grid, 95))
                im = ax.imshow(uv_grid, cmap='hot', aspect='equal',
                               vmin=0, vmax=vmax, origin='lower')
                plt.colorbar(im, ax=ax, label='Mean displacement (mm)', shrink=0.7)
                ax.set_title(f'UV-Space Displacement Heatmap ({uv_res}×{uv_res})')
            except Exception as e:
                ax.text(0.5, 0.5, f'UV reshape failed:\n{e}',
                        ha='center', va='center', fontsize=9)
        else:
            ax.text(0.5, 0.5, f'N_gs ({min_gs}) > UV pixels ({len(uv_mask)})',
                    ha='center', va='center')
    else:
        ax.text(0.5, 0.5, 'No uv_valid_mask', ha='center', va='center')

    plt.tight_layout()
    fig_path = os.path.join(args.out, f'canonical_stability_{seq_id}.png')
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved: {fig_path}")

    # ---- Raw data ----
    data_path = os.path.join(args.out, f'displacement_data_{seq_id}.npz')
    np.savez(data_path,
             mean_disp_mm=mean_disp_mm.astype(np.float32),
             max_disp_mm=max_disp_mm.astype(np.float32),
             all_means=all_means.numpy().astype(np.float32),
             window_starts=np.array(window_starts),
             seq_id=seq_id,
             n_frames_total=n_frames_total,
             )
    print(f"Saved: {data_path}")

    # ---- Per-window center-of-mass ----
    print(f"\n{'='*60}")
    print("Per-Window Center-of-Mass:")
    for i, ws in enumerate(window_starts):
        com = all_means[i].mean(dim=0).numpy()
        print(f"  [{ws:3d}:{ws + args.num_frames:<3d}] "
              f"COM=({com[0]:.4f}, {com[1]:.4f}, {com[2]:.4f}) m")

    com_0 = all_means[0].mean(dim=0)
    shifts = [(all_means[i].mean(dim=0) - com_0).norm().item() * 1000
              for i in range(1, N_windows)]
    if shifts:
        print(f"  Max COM shift from window[0]: {max(shifts):.2f} mm")
        print(f"  Mean COM shift from window[0]: {np.mean(shifts):.2f} mm")

    print(f"\nDone. Outputs in {args.out}/")


if __name__ == '__main__':
    run(parse_args())
