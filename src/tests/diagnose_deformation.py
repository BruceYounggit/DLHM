"""
Comprehensive deformation + per-body-part + render-space artifact diagnosis.

Priority 1: Deformation analysis
  - LBS rigid (canonical→posed) vs non-rigid residual (delta_mu from DynamicDeformNet)
  - Temporal smoothness of residuals (frame-to-frame delta change)
  - Spatial smoothness (neighbouring Gaussians' residual similarity)

Priority 2: Per-body-part analysis
  - Classify Gaussians into head/torso/arms-hands/legs-feet via SMPL-X T-pose 3D
  - Per-part non-rigid residual distribution, temporal stats, outlier count

Priority 3: Render-space artifact analysis
  - Floaters: Gaussians >5cm from SMPL-X body surface
  - Opacity collapse: fraction near 0 or 1
  - SH coefficient variance

Usage:
  python DLHM/src/tests/diagnose_deformation.py \
    --ckpt DLHM/results/stage3/v8_v32_c3000/model_best.pt \
    --seq 100981 --num_windows 5 --out DLHM/results/deformation_diag/
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

CFG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')

# ---------------------------------------------------------------------------
# Body-part classification using SMPL-X T-pose 3D coordinates
# ---------------------------------------------------------------------------
# SMPL-X v_template coords (m): Y ∈ [-1.30, 0.42], X ∈ [-0.86, 0.86], Z ∈ [-0.15, 0.14]
# Origin is at pelvis. Head at Y≈0.4, feet at Y≈-1.3.
#
# Key anatomical landmarks:
#   Top of head:      Y ≈  0.42
#   Neck:             Y ≈  0.15
#   Shoulders:        Y ≈  0.05,  |X| ≈ 0.20
#   Pelvis (origin):  Y ≈  0.00
#   Hips:             Y ≈ -0.10,  |X| ≈ 0.08
#   Knees:            Y ≈ -0.75,  |X| ≈ 0.08
#   Ankles:           Y ≈ -1.20,  |X| ≈ 0.08
#   Hands (T-pose):   Y ≈ -0.10,  |X| ≈ 0.45
#   Elbows:           Y ≈ -0.05,  |X| ≈ 0.30


def classify_body_parts(canonical_xyz: np.ndarray) -> dict:
    """Classify (N, 3) canonical T-pose positions into body parts.

    Returns dict mapping part_name → bool mask (N,).
    """
    x, y, z = canonical_xyz[:, 0], canonical_xyz[:, 1], canonical_xyz[:, 2]
    dist_xz = np.sqrt(x**2 + z**2)

    return {
        # Head + neck: top 25cm of the body, narrow
        'head':       (y > 0.12),
        # Torso: middle body, trunk width
        'torso_upper': (y > -0.08) & (y <= 0.12) & (dist_xz < 0.30),
        'torso_lower': (y > -0.38) & (y <= -0.08) & (dist_xz < 0.25),
        # Upper arms: between shoulder and elbow
        'arms_upper_left':  (y > -0.15) & (y <= 0.12) & (x < -0.22) & (x > -0.42),
        'arms_upper_right': (y > -0.15) & (y <= 0.12) & (x >  0.22) & (x <  0.42),
        # Lower arms + hands: beyond elbow, wide X
        'arms_lower_left':  (y > -0.50) & (x < -0.35),
        'arms_lower_right': (y > -0.50) & (x >  0.35),
        # Upper legs: hip to knee
        'legs_upper_left':  (y > -0.78) & (y <= -0.38) & (x < 0.02) & (x > -0.20),
        'legs_upper_right': (y > -0.78) & (y <= -0.38) & (x > -0.02) & (x <  0.20),
        # Lower legs + feet: below knee
        'legs_lower_left':  (y <= -0.78) & (x < 0.02),
        'legs_lower_right': (y <= -0.78) & (x > -0.02),
    }


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Deformation + artifact diagnosis')
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--seq', type=str, default=None)
    p.add_argument('--num_windows', type=int, default=5)
    p.add_argument('--num_frames', type=int, default=8)
    p.add_argument('--num_views', type=int, default=4)
    p.add_argument('--image_size', type=int, default=512)
    p.add_argument('--uv', type=int, default=256)
    p.add_argument('--feat', type=int, default=256)
    p.add_argument('--base_ch', type=int, default=64)
    p.add_argument('--out', type=str, default='DLHM/results/deformation_diag/')
    p.add_argument('--device', type=str, default='cuda:0')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Batch loading
# ---------------------------------------------------------------------------

def load_window_batch(ds, seq_id, start_frame, num_frames, num_views, device):
    cam_ids = ds.all_cam_ids[:num_views]
    item = ds.get_specific_window(seq_id, start_frame, num_frames, cam_ids)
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


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _discover_identity_dirs(data_root):
    return sorted([
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d)) and d.isdigit()
    ])


def load_model(args, cfg, device):
    from src.data.mvhumannetpp import MVHumanNetppDataset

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
    cfg.training.stage = 1
    cfg.debug.image_size = args.image_size
    cfg.debug.num_frames = args.num_frames
    cfg.debug.num_views = args.num_views

    from src.models.d_lhm_v8 import DLHMv8
    model = DLHMv8(cfg).to(device)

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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args):
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)

    print(f"Loading config from {CFG_PATH}")
    cfg = OmegaConf.load(CFG_PATH)

    print(f"Loading model from {args.ckpt}")
    model, dataset = load_model(args, cfg, device)

    # Pick identity
    valid_seqs = [s for s in dataset.seq_ids
                  if dataset._seq_n_frames.get(s, 0) >= args.num_frames * 2]
    if not valid_seqs:
        print("No sequences with enough frames!"); sys.exit(1)
    seq_id = args.seq if args.seq and args.seq in valid_seqs else valid_seqs[0]
    n_frames_total = dataset._seq_n_frames[seq_id]
    print(f"\nSequence {seq_id}: {n_frames_total} total frames")

    # Sample windows
    max_start = max(n_frames_total - args.num_frames, 0)
    step = max(max_start // max(args.num_windows - 1, 1), 1)
    window_starts = sorted(set(range(0, max_start + 1, step)))
    if window_starts and window_starts[-1] < max_start:
        window_starts.append(max_start)
    window_starts = window_starts[:args.num_windows]
    if len(window_starts) < 2:
        window_starts = [0, max_start]
    print(f"Testing {len(window_starts)} windows: {window_starts}")

    # ---- Monkey-patch to capture rigid LBS output ----
    rigid_means_captured = []   # per-frame rigid LBS means

    _orig_apply_lbs = model.deformation._apply_lbs

    def _patched_apply_lbs(canonical, lbs_weights, joint_transforms):
        result = _orig_apply_lbs(canonical, lbs_weights, joint_transforms)
        rigid_means_captured.append(result.means.detach().cpu().clone())
        return result

    model.deformation._apply_lbs = _patched_apply_lbs

    # ---- Hook to capture final posed means ----
    posed_means_captured = []

    def deformation_hook(module, input, output):
        if hasattr(output, 'means'):
            posed_means_captured.append(output.means.detach().cpu().clone())

    hook_def = model.deformation.register_forward_hook(deformation_hook)

    # ---- Run forward passes ----
    all_windows_data = []

    print("\nRunning forward passes...")
    for wi, ws in enumerate(window_starts):
        batch = load_window_batch(dataset, seq_id, ws, args.num_frames,
                                  args.num_views, device)
        identity_idx = dataset.seq_ids.index(seq_id)
        batch['identity_idx'] = torch.tensor([identity_idx], dtype=torch.long, device=device)

        rigid_means_captured.clear()
        posed_means_captured.clear()

        with torch.no_grad():
            out = model(batch)

        T = args.num_frames
        # rigid: (T,) list of (1, N_gs, 3)
        # posed: same
        rigid_stack = torch.stack([r[0] for r in rigid_means_captured], dim=0)   # (T, N, 3)
        posed_stack = torch.stack([p[0] for p in posed_means_captured], dim=0)   # (T, N, 3)

        # Non-rigid residual = final posed - rigid LBS
        nonrigid_residual = posed_stack - rigid_stack   # (T, N, 3)

        canon = out['canonical_gaussians']
        canon_means   = canon.means[0].detach().cpu()       # (N, 3)
        canon_opac    = canon.opacities[0].detach().cpu()    # (N, 1)
        canon_scales  = canon.scales[0].detach().cpu()       # (N, 3)
        canon_sh      = canon.sh_coeffs[0].detach().cpu()    # (N, sh_c, 3)

        all_windows_data.append({
            'ws': ws,
            'canon_means': canon_means.numpy(),
            'canon_opacities': canon_opac.numpy(),
            'canon_scales': canon_scales.numpy(),
            'canon_sh': canon_sh.numpy(),
            'rigid_means': rigid_stack.numpy(),
            'posed_means': posed_stack.numpy(),
            'nonrigid_residual': nonrigid_residual.numpy(),
        })

        n_gs = canon_means.shape[0]
        nr_mag = nonrigid_residual.norm(dim=-1).mean().item() * 1000
        lbs_mag = (posed_stack - canon_means.unsqueeze(0)).norm(dim=-1).mean().item() * 1000
        print(f"  Window [{ws}:{ws + T}] → {n_gs} Gaussians, "
              f"|LBS|= {lbs_mag:.1f}mm, |nonrigid|= {nr_mag:.2f}mm")

    hook_def.remove()
    model.deformation._apply_lbs = _orig_apply_lbs  # restore

    # ---- Aggregate across windows ----
    N_w = len(all_windows_data)
    N_gs = min(w['canon_means'].shape[0] for w in all_windows_data)
    T = args.num_frames

    for w in all_windows_data:
        for k in ('canon_means', 'canon_opacities', 'canon_scales', 'canon_sh',
                   'rigid_means', 'posed_means', 'nonrigid_residual'):
            w[k] = w[k][:N_gs]

    canon_ref = all_windows_data[0]['canon_means']  # (N, 3)
    nonrigid_all = np.stack([w['nonrigid_residual'] for w in all_windows_data], axis=0)  # (W, T, N, 3)
    rigid_all    = np.stack([w['rigid_means']    for w in all_windows_data], axis=0)    # (W, T, N, 3)
    posed_all    = np.stack([w['posed_means']    for w in all_windows_data], axis=0)    # (W, T, N, 3)

    # Print canonical coordinate ranges for debugging body-part thresholds
    print(f"\n  Canonical means range: X=[{canon_ref[:,0].min():.3f}, {canon_ref[:,0].max():.3f}]  "
          f"Y=[{canon_ref[:,1].min():.3f}, {canon_ref[:,1].max():.3f}]  "
          f"Z=[{canon_ref[:,2].min():.3f}, {canon_ref[:,2].max():.3f}]")

    # =====================================================================
    # PRIORITY 1: Deformation Analysis
    # =====================================================================
    print(f"\n{'='*60}")
    print("PRIORITY 1: Non-Rigid Deformation Analysis")
    print(f"{'='*60}")

    nonrigid_mag_all = np.linalg.norm(nonrigid_all, axis=-1)  # (W, T, N)
    nonrigid_mm = nonrigid_mag_all * 1000

    # Per-Gaussian stats
    gs_mean_nr_mm   = nonrigid_mm.mean(axis=(0, 1))   # (N,)
    gs_max_nr_mm    = nonrigid_mm.max(axis=(0, 1))
    gs_std_nr_mm    = nonrigid_mm.std(axis=(0, 1))

    print(f"\n--- Non-Rigid Residual Magnitude (|Δμ| from DynamicDeformNet) ---")
    print(f"  Mean |Δμ| across all:     {gs_mean_nr_mm.mean():.2f} mm")
    print(f"  Median |Δμ|:              {np.median(gs_mean_nr_mm):.2f} mm")
    print(f"  Std of |Δμ|:              {gs_mean_nr_mm.std():.2f} mm")
    print(f"  Max |Δμ| (any Gauss):     {gs_max_nr_mm.max():.2f} mm")
    print(f"  P95 |Δμ|:                 {np.percentile(gs_mean_nr_mm, 95):.2f} mm")
    print(f"  P99 |Δμ|:                 {np.percentile(gs_mean_nr_mm, 99):.2f} mm")
    print(f"  Fraction >1mm:            {(gs_mean_nr_mm > 1).mean()*100:.1f}%")
    print(f"  Fraction >5mm:            {(gs_mean_nr_mm > 5).mean()*100:.1f}%")
    print(f"  Fraction >10mm:           {(gs_mean_nr_mm > 10).mean()*100:.1f}%")
    print(f"  Fraction >20mm:           {(gs_mean_nr_mm > 20).mean()*100:.1f}%")
    max_offset_mm = model.deformation.max_offset * 1000
    at_clamp = (gs_max_nr_mm >= max_offset_mm * 0.95).mean() * 100
    print(f"  Fraction at clamp ({max_offset_mm:.0f}mm): {at_clamp:.1f}%")

    # --- Temporal smoothness of non-rigid residual ---
    nr_temporal_diff = np.diff(nonrigid_all, axis=1)            # (W, T-1, N, 3)
    nr_jerk = np.linalg.norm(nr_temporal_diff, axis=-1) * 1000   # mm
    gs_mean_nr_jerk_mm = nr_jerk.mean(axis=(0, 1))  # (N,)

    print(f"\n--- Temporal Smoothness of Non-Rigid Residual ---")
    print(f"  Mean temporal jerk:       {gs_mean_nr_jerk_mm.mean():.2f} mm")
    print(f"  Median temporal jerk:     {np.median(gs_mean_nr_jerk_mm):.2f} mm")
    print(f"  P95 temporal jerk:        {np.percentile(gs_mean_nr_jerk_mm, 95):.2f} mm")
    print(f"  P99 temporal jerk:        {np.percentile(gs_mean_nr_jerk_mm, 99):.2f} mm")
    print(f"  Fraction jerk >2mm:       {(gs_mean_nr_jerk_mm > 2).mean()*100:.1f}%")
    print(f"  Fraction jerk >5mm:       {(gs_mean_nr_jerk_mm > 5).mean()*100:.1f}%")

    # --- Spatial smoothness ---
    print(f"\n--- Spatial Smoothness of Non-Rigid Residual ---")
    k = 8
    tree = cKDTree(canon_ref)
    _, nn_idx = tree.query(canon_ref, k=k + 1)
    nn_idx = nn_idx[:, 1:]  # (N, k)

    gs_mean_nr_vec = nonrigid_all.mean(axis=(0, 1))  # (N, 3)
    spatial_diffs = np.array([
        np.linalg.norm(gs_mean_nr_vec[nn_idx[i]] - gs_mean_nr_vec[i], axis=-1).mean()
        for i in range(N_gs)
    ])
    gs_spatial_mm = spatial_diffs * 1000

    print(f"  Mean spatial delta diff:   {gs_spatial_mm.mean():.2f} mm")
    print(f"  Median spatial delta diff:  {np.median(gs_spatial_mm):.2f} mm")
    print(f"  P95 spatial delta diff:    {np.percentile(gs_spatial_mm, 95):.2f} mm")

    # Also compute LBS-only magnitude (canonical→rigid) for context
    lbs_disp = np.linalg.norm(rigid_all - canon_ref[None, None, :, :], axis=-1) * 1000
    print(f"\n--- LBS Rigid Displacement (canonical→rigid, for context) ---")
    print(f"  Mean LBS displacement:    {lbs_disp.mean():.2f} mm")
    print(f"  Median LBS displacement:  {np.median(lbs_disp):.2f} mm")
    print(f"  P95 LBS displacement:     {np.percentile(lbs_disp, 95):.2f} mm")

    # =====================================================================
    # PRIORITY 2: Per-Body-Part Analysis
    # =====================================================================
    print(f"\n{'='*60}")
    print("PRIORITY 2: Per-Body-Part Analysis")
    print(f"{'='*60}")

    parts = classify_body_parts(canon_ref)
    part_names = ['head', 'torso_upper', 'torso_lower',
                  'arms_upper_left', 'arms_upper_right',
                  'arms_lower_left', 'arms_lower_right',
                  'legs_upper_left', 'legs_upper_right',
                  'legs_lower_left', 'legs_lower_right']

    # Merge into coarser groups
    group_defs = {
        'Head':          ['head'],
        'Torso':         ['torso_upper', 'torso_lower'],
        'Arms+Hands L':  ['arms_upper_left', 'arms_lower_left'],
        'Arms+Hands R':  ['arms_upper_right', 'arms_lower_right'],
        'Legs L':        ['legs_upper_left', 'legs_lower_left'],
        'Legs R':        ['legs_upper_right', 'legs_lower_right'],
    }

    part_masks = {}
    for pname in part_names:
        part_masks[pname] = parts.get(pname, np.zeros(N_gs, dtype=bool))

    print(f"\n--- Per-Body-Part Gaussian Distribution ---")
    for pname in part_names:
        m = part_masks[pname]
        print(f"  {pname:20s}: {m.sum():6d} Gaussians ({m.mean()*100:5.1f}%)")

    unclassified = N_gs
    for pname in part_names:
        unclassified -= part_masks[pname].sum()
    print(f"  {'(unclassified)':20s}: {max(0, unclassified):6d}")

    print(f"\n--- Per-Group Non-Rigid Residual ---")
    color_map = {'Head': '#e74c3c', 'Torso': '#3498db',
                 'Arms+Hands L': '#2ecc71', 'Arms+Hands R': '#27ae60',
                 'Legs L': '#9b59b6', 'Legs R': '#8e44ad'}
    for gname, sub_parts in group_defs.items():
        mask = np.zeros(N_gs, dtype=bool)
        for sp in sub_parts:
            mask = mask | part_masks.get(sp, np.zeros(N_gs, dtype=bool))
        if mask.sum() == 0:
            print(f"  {gname:15s}: (empty)")
            continue
        m = gs_mean_nr_mm[mask]
        j = gs_mean_nr_jerk_mm[mask]
        at_c = (gs_max_nr_mm[mask] >= max_offset_mm * 0.95).mean() * 100
        print(f"  {gname:15s}: {mask.sum():6d} Gauss | "
              f"|Δμ|={m.mean():.2f} med={np.median(m):.2f} P95={np.percentile(m, 95):.2f} mm | "
              f"jerk={j.mean():.2f} mm | "
              f">5mm:{(m>5).mean()*100:.0f}% >10mm:{(m>10).mean()*100:.0f}% "
              f"atClamp:{at_c:.0f}%")

    print(f"\n--- Per-Group Temporal Jerk ---")
    for gname, sub_parts in group_defs.items():
        mask = np.zeros(N_gs, dtype=bool)
        for sp in sub_parts:
            mask = mask | part_masks.get(sp, np.zeros(N_gs, dtype=bool))
        if mask.sum() == 0:
            continue
        j = gs_mean_nr_jerk_mm[mask]
        print(f"  {gname:15s}: mean={j.mean():.2f} median={np.median(j):.2f} "
              f"P95={np.percentile(j, 95):.2f} P99={np.percentile(j, 99):.2f} mm")

    print(f"\n--- Per-Group Spatial Smoothness ---")
    for gname, sub_parts in group_defs.items():
        mask = np.zeros(N_gs, dtype=bool)
        for sp in sub_parts:
            mask = mask | part_masks.get(sp, np.zeros(N_gs, dtype=bool))
        if mask.sum() == 0:
            continue
        s = gs_spatial_mm[mask]
        print(f"  {gname:15s}: mean={s.mean():.2f} median={np.median(s):.2f} "
              f"P95={np.percentile(s, 95):.2f} mm")

    # =====================================================================
    # PRIORITY 3: Render-Space Artifact Analysis
    # =====================================================================
    print(f"\n{'='*60}")
    print("PRIORITY 3: Render-Space Artifact Analysis")
    print(f"{'='*60}")

    # Floaters: distance to body surface in canonical space
    uv_xyz = model.uv_xyz_lut.cpu().numpy()
    uv_valid = model.uv_valid_mask.cpu().numpy()
    body_verts = uv_xyz.reshape(-1, 3)[uv_valid.flatten()]
    body_tree = cKDTree(body_verts)
    dist_to_surface, _ = body_tree.query(canon_ref, k=1)
    dist_to_surface_mm = dist_to_surface * 1000

    FLOATER_THRESH_MM = 50.0
    floater_mask = dist_to_surface_mm > FLOATER_THRESH_MM
    n_floaters = floater_mask.sum()

    print(f"\n--- Floater Detection ---")
    print(f"  Mean distance to surface:  {dist_to_surface_mm.mean():.2f} mm")
    print(f"  Median distance:           {np.median(dist_to_surface_mm):.2f} mm")
    print(f"  P95 distance:              {np.percentile(dist_to_surface_mm, 95):.2f} mm")
    print(f"  Max distance:              {dist_to_surface_mm.max():.2f} mm")
    print(f"  Floaters (>50mm):          {n_floaters} ({n_floaters/N_gs*100:.1f}%)")
    print(f"  Floaters (>100mm):         {(dist_to_surface_mm > 100).sum()} ({(dist_to_surface_mm > 100).mean()*100:.1f}%)")

    # Opacity
    opacities_raw = all_windows_data[0]['canon_opacities'].squeeze(-1)
    if opacities_raw.min() < -10 or opacities_raw.max() > 10:
        opacity_vals = 1.0 / (1.0 + np.exp(-opacities_raw))
    else:
        # Already in [0,1] range (post-sigmoid)
        opacity_vals = np.clip(opacities_raw, 0, 1)

    print(f"\n--- Opacity Statistics ---")
    print(f"  Mean opacity:              {opacity_vals.mean():.4f}")
    print(f"  Median opacity:            {np.median(opacity_vals):.4f}")
    print(f"  Std opacity:               {opacity_vals.std():.4f}")
    print(f"  Fraction <0.01:            {(opacity_vals < 0.01).mean()*100:.1f}%")
    print(f"  Fraction <0.05:            {(opacity_vals < 0.05).mean()*100:.1f}%")
    print(f"  Fraction >0.95:            {(opacity_vals > 0.95).mean()*100:.1f}%")
    print(f"  Fraction >0.99:            {(opacity_vals > 0.99).mean()*100:.1f}%")

    # SH variance
    sh = all_windows_data[0]['canon_sh']  # (N, sh_c, 3)
    sh_flat = sh.reshape(N_gs, -1)
    sh_per_gauss_var = sh_flat.var(axis=-1)
    sh_per_coeff_var = sh_flat.var(axis=0)

    print(f"\n--- SH Coefficient Statistics ---")
    print(f"  Per-Gauss SH var (mean):   {sh_per_gauss_var.mean():.6f}")
    print(f"  Per-Gauss SH var (median): {np.median(sh_per_gauss_var):.6f}")
    print(f"  Per-Gauss SH var (max):    {sh_per_gauss_var.max():.6f}")
    print(f"  Per-coeff var (mean):      {sh_per_coeff_var.mean():.6f}")
    print(f"  Per-coeff var (max):       {sh_per_coeff_var.max():.6f}")
    print(f"  Per-coeff var (min):       {sh_per_coeff_var.min():.6f}")
    print(f"  Fraction zero-SH-var:      {(sh_per_gauss_var < 1e-8).mean()*100:.1f}%")

    # Scales
    scales = all_windows_data[0]['canon_scales']  # (N, 3)
    scale_norm = np.linalg.norm(scales, axis=-1)
    print(f"\n--- Scale Statistics ---")
    print(f"  Mean scale norm:           {scale_norm.mean():.4f}")
    print(f"  Median scale norm:         {np.median(scale_norm):.4f}")
    print(f"  P95 scale norm:            {np.percentile(scale_norm, 95):.4f}")
    print(f"  Max scale norm:            {scale_norm.max():.4f}")
    print(f"  Fraction tiny (<1e-4):     {(scale_norm < 1e-4).mean()*100:.1f}%")
    print(f"  Fraction huge (>1.0):      {(scale_norm > 1.0).mean()*100:.1f}%")

    # =====================================================================
    # VISUALIZATIONS
    # =====================================================================
    print(f"\n{'='*60}")
    print("Generating visualizations...")
    print(f"{'='*60}")

    fig = plt.figure(figsize=(24, 18))
    fig.suptitle(
        f'Deformation & Artifact Diagnosis — Seq {seq_id} '
        f'({n_frames_total} frames, {T} fr/window × {N_w} windows)\n'
        f'N_gs={N_gs}  |  Mean non-rigid |Δμ|={gs_mean_nr_mm.mean():.1f}mm  '
        f'Mean jerk={gs_mean_nr_jerk_mm.mean():.1f}mm  '
        f'Floaters >50mm={n_floaters/N_gs*100:.1f}%  '
        f'Max clamp={max_offset_mm:.0f}mm',
        fontsize=11, fontweight='bold')

    # ---- Row 0: Non-rigid residual ----
    ax = plt.subplot(4, 4, 1)
    ax.hist(np.clip(gs_mean_nr_mm, 0, min(50, max_offset_mm * 2)), bins=100,
            color='steelblue', edgecolor='white', alpha=0.85)
    for thresh, color, label in [(1, 'green', '1mm'), (5, 'orange', '5mm'),
                                  (10, 'red', '10mm'), (max_offset_mm, 'purple', f'clamp={max_offset_mm:.0f}')]:
        ax.axvline(x=thresh, color=color, linestyle='--', linewidth=0.8, label=label)
    ax.set_xlabel('Mean |Δμ| (mm)')
    ax.set_ylabel('Gaussian count')
    ax.set_title(f'Non-Rigid Residual Magnitude')
    ax.legend(fontsize=6, loc='upper right')

    ax = plt.subplot(4, 4, 2)
    sorted_d = np.sort(gs_mean_nr_mm)
    cum = np.arange(1, len(sorted_d) + 1) / len(sorted_d)
    ax.plot(sorted_d, cum, 'b-', linewidth=1.5)
    ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(x=np.median(gs_mean_nr_mm), color='gray', linestyle=':')
    ax.axvline(x=np.percentile(gs_mean_nr_mm, 95), color='orange', linestyle='--',
               label=f'P95={np.percentile(gs_mean_nr_mm, 95):.1f}mm')
    ax.set_xlabel('Mean |Δμ| (mm)')
    ax.set_ylabel('Cumulative fraction')
    ax.set_title('CDF: Non-Rigid Residual')
    ax.legend(fontsize=7)
    ax.set_xlim(0, min(50, np.percentile(gs_mean_nr_mm, 99)))

    ax = plt.subplot(4, 4, 3)
    colors = plt.cm.viridis(np.linspace(0, 1, N_w))
    for wi in range(N_w):
        per_frame_mean = nonrigid_mm[wi].mean(axis=-1)  # (T,)
        ax.plot(range(T), per_frame_mean, 'o-', color=colors[wi],
                markersize=4, linewidth=1.2, label=f'W{window_starts[wi]}')
    ax.set_xlabel('Frame index within window')
    ax.set_ylabel('Mean |Δμ| (mm)')
    ax.set_title('Per-Frame Mean Non-Rigid Residual')
    ax.legend(fontsize=6, ncol=2)
    ax.grid(True, alpha=0.3)

    ax = plt.subplot(4, 4, 4)
    ax.hist(np.clip(gs_mean_nr_jerk_mm, 0, min(20, max_offset_mm)), bins=100,
            color='coral', edgecolor='white', alpha=0.85)
    ax.axvline(x=2, color='green', linestyle='--', linewidth=0.8, label='2mm')
    ax.axvline(x=5, color='red', linestyle='--', linewidth=0.8, label='5mm')
    ax.set_xlabel('Mean temporal jerk (mm)')
    ax.set_ylabel('Gaussian count')
    ax.set_title('Non-Rigid Temporal Jerk')
    ax.legend(fontsize=6)

    # ---- Row 1: Per-body-part ----
    ax = plt.subplot(4, 4, 5)
    group_data, group_labels, group_colors = [], [], []
    for gname, sub_parts in group_defs.items():
        mask = np.zeros(N_gs, dtype=bool)
        for sp in sub_parts:
            mask = mask | part_masks.get(sp, np.zeros(N_gs, dtype=bool))
        if mask.sum() > 0:
            group_data.append(np.clip(gs_mean_nr_mm[mask], 0, 50))
            group_labels.append(f'{gname}\n({mask.sum()})')
            group_colors.append(color_map.get(gname, '#95a5a6'))
    if group_data:
        bp = ax.boxplot(group_data, tick_labels=group_labels,
                        patch_artist=True, showfliers=False, widths=0.6)
        for patch, color in zip(bp['boxes'], group_colors):
            patch.set_facecolor(color); patch.set_alpha(0.6)
    ax.set_ylabel('Mean |Δμ| (mm)')
    ax.set_title('Per-Body-Part Non-Rigid Residual')
    ax.grid(True, alpha=0.3, axis='y')

    ax = plt.subplot(4, 4, 6)
    gdata_j, glabels_j, gcolors_j = [], [], []
    for gname, sub_parts in group_defs.items():
        mask = np.zeros(N_gs, dtype=bool)
        for sp in sub_parts:
            mask = mask | part_masks.get(sp, np.zeros(N_gs, dtype=bool))
        if mask.sum() > 0:
            gdata_j.append(np.clip(gs_mean_nr_jerk_mm[mask], 0, 20))
            glabels_j.append(f'{gname}\n({mask.sum()})')
            gcolors_j.append(color_map.get(gname, '#95a5a6'))
    if gdata_j:
        bp2 = ax.boxplot(gdata_j, tick_labels=glabels_j,
                         patch_artist=True, showfliers=False, widths=0.6)
        for patch, color in zip(bp2['boxes'], gcolors_j):
            patch.set_facecolor(color); patch.set_alpha(0.6)
    ax.set_ylabel('Mean jerk (mm)')
    ax.set_title('Per-Body-Part Temporal Jerk')
    ax.grid(True, alpha=0.3, axis='y')

    # UV heatmap of non-rigid residual
    ax = plt.subplot(4, 4, 7)
    uv_valid_flat = model.uv_valid_mask.cpu().numpy().flatten()
    if N_gs <= len(uv_valid_flat):
        heatmap = np.full(len(uv_valid_flat), np.nan)
        heatmap[:N_gs] = gs_mean_nr_mm[:N_gs]
        try:
            uv_grid = heatmap.reshape(args.uv, args.uv)
            mask_grid = uv_valid_flat.reshape(args.uv, args.uv)
            uv_grid[~mask_grid.astype(bool)] = np.nan
            vmax = min(30, np.nanpercentile(uv_grid, 95))
            im = ax.imshow(uv_grid, cmap='hot', aspect='equal',
                           vmin=0, vmax=vmax, origin='lower')
            plt.colorbar(im, ax=ax, label='Mean |Δμ| (mm)', shrink=0.7)
            ax.set_title(f'UV Non-Rigid Residual ({args.uv}×{args.uv})')
        except Exception as e:
            ax.text(0.5, 0.5, f'UV reshape failed:\n{e}', ha='center', va='center', fontsize=9)

    # UV body part segmentation
    ax = plt.subplot(4, 4, 8)
    if N_gs <= len(uv_valid_flat):
        part_labels_img = np.full(len(uv_valid_flat), -1, dtype=int)
        for pi, pname in enumerate(part_names):
            m = part_masks.get(pname, np.zeros(N_gs, dtype=bool))
            part_labels_img[:N_gs][m] = pi
        try:
            part_grid = part_labels_img.reshape(args.uv, args.uv).astype(float)
            mask_grid = uv_valid_flat.reshape(args.uv, args.uv)
            part_grid[~mask_grid.astype(bool)] = np.nan
            im = ax.imshow(part_grid, cmap='tab10', aspect='equal',
                           vmin=-0.5, vmax=len(part_names) - 0.5, origin='lower')
            ax.set_title('UV Body-Part Segmentation')
        except Exception as e:
            ax.text(0.5, 0.5, f'Part viz failed:\n{e}', ha='center', va='center', fontsize=9)

    # ---- Row 2: Artifacts ----
    ax = plt.subplot(4, 4, 9)
    ax.hist(np.clip(dist_to_surface_mm, 0, 200), bins=100, color='darkred',
            edgecolor='white', alpha=0.85)
    ax.axvline(x=FLOATER_THRESH_MM, color='orange', linestyle='--',
               label=f'Thresh={FLOATER_THRESH_MM}mm')
    ax.set_xlabel('Distance to SMPL-X surface (mm)')
    ax.set_ylabel('Gaussian count')
    ax.set_title(f'Floaters: {n_floaters/N_gs*100:.1f}% >{FLOATER_THRESH_MM}mm')
    ax.legend(fontsize=7)

    ax = plt.subplot(4, 4, 10)
    ax.hist(opacity_vals, bins=100, color='darkgreen', edgecolor='white', alpha=0.85)
    ax.axvline(x=0.01, color='red', linestyle='--', linewidth=0.8, label='0.01')
    ax.axvline(x=0.99, color='orange', linestyle='--', linewidth=0.8, label='0.99')
    ax.set_xlabel('Opacity')
    ax.set_ylabel('Gaussian count')
    ax.set_title(f'Opacity: <0.01:{(opacity_vals<0.01).mean()*100:.1f}%  '
                 f'>0.99:{(opacity_vals>0.99).mean()*100:.1f}%')
    ax.legend(fontsize=7)

    ax = plt.subplot(4, 4, 11)
    sh_var_log = np.log10(np.clip(sh_per_gauss_var, 1e-12, None))
    ax.hist(sh_var_log, bins=100, color='darkblue', edgecolor='white', alpha=0.85)
    ax.set_xlabel('log10(SH variance)')
    ax.set_ylabel('Gaussian count')
    ax.set_title(f'SH Variance: zero-var={(sh_per_gauss_var<1e-8).mean()*100:.1f}%')

    ax = plt.subplot(4, 4, 12)
    ax.hist(np.clip(gs_spatial_mm, 0, 20), bins=100, color='teal',
            edgecolor='white', alpha=0.85)
    ax.set_xlabel('Mean neighbor Δ diff (mm)')
    ax.set_ylabel('Gaussian count')
    ax.set_title(f'Spatial Smoothness: μ={gs_spatial_mm.mean():.1f}mm  '
                 f'P95={np.percentile(gs_spatial_mm, 95):.1f}mm')

    # ---- Row 3 ----
    ax = plt.subplot(4, 4, 13)
    n_s = min(5000, N_gs)
    idx_s = np.random.choice(N_gs, n_s, replace=False)
    sc = ax.scatter(canon_ref[idx_s, 0], canon_ref[idx_s, 1],
                    c=np.clip(gs_mean_nr_mm[idx_s], 0, 20),
                    cmap='hot', s=1.5, alpha=0.7, vmin=0, vmax=10)
    plt.colorbar(sc, ax=ax, label='Mean |Δμ| (mm)', shrink=0.7)
    ax.set_xlabel('Canonical X (m)')
    ax.set_ylabel('Canonical Y (m)')
    ax.set_title('Canonical XY: colored by |Δμ|')
    ax.set_aspect('equal')

    ax = plt.subplot(4, 4, 14)
    n_s2 = min(5000, N_gs)
    idx_s2 = np.random.choice(N_gs, n_s2, replace=False)
    part_per_point = np.zeros(n_s2, dtype=int)
    for pi, (gname, sub_parts) in enumerate(group_defs.items()):
        mask = np.zeros(N_gs, dtype=bool)
        for sp in sub_parts:
            mask = mask | part_masks.get(sp, np.zeros(N_gs, dtype=bool))
        part_per_point[mask[idx_s2]] = pi
    ax.scatter(canon_ref[idx_s2, 0], canon_ref[idx_s2, 1],
               c=part_per_point, cmap='tab10', s=2, alpha=0.7,
               vmin=-0.5, vmax=len(group_defs) - 0.5)
    ax.set_xlabel('Canonical X (m)')
    ax.set_ylabel('Canonical Y (m)')
    ax.set_title('Canonical XY: by body part')
    ax.set_aspect('equal')

    # Non-rigid delta quiver
    ax = plt.subplot(4, 4, 15)
    n_q = min(300, N_gs)
    idx_q = np.random.choice(N_gs, n_q, replace=False)
    d_xyz = nonrigid_all[0, 0]  # window 0, frame 0, (N, 3)
    dx = d_xyz[idx_q, 0] * 1000
    dy = d_xyz[idx_q, 1] * 1000
    d_mag = np.sqrt(dx**2 + dy**2)
    q = ax.quiver(canon_ref[idx_q, 0], canon_ref[idx_q, 1], dx, dy,
                  np.clip(d_mag, 0, 20), cmap='plasma', angles='xy',
                  scale_units='xy', scale=0.5, width=0.004, alpha=0.8)
    plt.colorbar(q, ax=ax, label='XY non-rigid Δ (mm)', shrink=0.7)
    ax.set_xlabel('Canonical X (m)')
    ax.set_ylabel('Canonical Y (m)')
    ax.set_title(f'Non-Rigid Δμ Vectors (fr0, {n_q} samples)')
    ax.set_aspect('equal')

    # Per-frame non-rigid boxplot
    ax = plt.subplot(4, 4, 16)
    frame_data_nr = [nonrigid_mm[:, t, :].flatten() for t in range(T)]
    ax.boxplot(frame_data_nr, tick_labels=[f't={t}' for t in range(T)],
               showfliers=False, widths=0.5)
    ax.set_xlabel('Frame index')
    ax.set_ylabel('|Δμ| (mm)')
    ax.set_title('Per-Frame Non-Rigid Residual')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = os.path.join(args.out, f'deformation_diag_{seq_id}.png')
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {fig_path}")

    # ---- Per-body-part detail figure ----
    fig2, axes2 = plt.subplots(2, 3, figsize=(18, 10))
    fig2.suptitle(f'Per-Body-Part Detail — Seq {seq_id}', fontsize=12, fontweight='bold')

    for ax_i, (gname, sub_parts) in enumerate(group_defs.items()):
        if ax_i >= 6:
            break
        ax = axes2[ax_i // 3, ax_i % 3]
        mask = np.zeros(N_gs, dtype=bool)
        for sp in sub_parts:
            mask = mask | part_masks.get(sp, np.zeros(N_gs, dtype=bool))
        if mask.sum() == 0:
            ax.text(0.5, 0.5, f'{gname}: (empty)', ha='center', va='center')
            ax.set_title(gname)
            continue
        for wi in range(N_w):
            # nonrigid_mm shape: (W, T, N) → per_frame_part: (T,)
            per_frame_part = nonrigid_mm[wi][:, mask].mean(axis=-1)
            ax.plot(range(T), per_frame_part, 'o-', color=colors[wi],
                    markersize=3, linewidth=1.0, alpha=0.7,
                    label=f'W{window_starts[wi]}' if ax_i == 0 else '')
        ax.set_xlabel('Frame')
        ax.set_ylabel('Mean |Δμ| (mm)')
        ax.set_title(f'{gname} ({mask.sum()} Gauss) | '
                     f'|Δμ|={gs_mean_nr_mm[mask].mean():.1f}mm')
        ax.grid(True, alpha=0.3)
    if N_w <= 10:
        axes2[0, 0].legend(fontsize=6, ncol=2)

    # Summary table
    ax_table = axes2[1, 2]
    ax_table.axis('off')
    table_data = []
    for gname, sub_parts in group_defs.items():
        mask = np.zeros(N_gs, dtype=bool)
        for sp in sub_parts:
            mask = mask | part_masks.get(sp, np.zeros(N_gs, dtype=bool))
        if mask.sum() == 0:
            continue
        m = gs_mean_nr_mm[mask]
        j = gs_mean_nr_jerk_mm[mask]
        at_c = (gs_max_nr_mm[mask] >= max_offset_mm * 0.95).mean() * 100
        table_data.append([
            gname, f'{mask.sum()}',
            f'{m.mean():.1f}', f'{np.median(m):.1f}',
            f'{np.percentile(m, 95):.1f}',
            f'{j.mean():.1f}', f'{at_c:.0f}%',
        ])
    if table_data:
        tbl = ax_table.table(cellText=table_data,
                             colLabels=['Part', 'N', '|Δμ|μ', 'med', 'P95', 'Jerk', 'atClamp'],
                             cellLoc='center', loc='center')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        tbl.scale(1.0, 1.5)
        ax_table.set_title('Summary', fontsize=10, fontweight='bold')

    plt.tight_layout()
    fig2_path = os.path.join(args.out, f'body_part_detail_{seq_id}.png')
    fig2.savefig(fig2_path, dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print(f"Saved: {fig2_path}")

    # ---- Save raw data ----
    data_path = os.path.join(args.out, f'deformation_data_{seq_id}.npz')
    np.savez_compressed(data_path,
                        canon_means=canon_ref.astype(np.float32),
                        nonrigid_all=nonrigid_all.astype(np.float32),
                        rigid_all=rigid_all.astype(np.float32),
                        posed_all=posed_all.astype(np.float32),
                        gs_mean_nr_mm=gs_mean_nr_mm.astype(np.float32),
                        gs_max_nr_mm=gs_max_nr_mm.astype(np.float32),
                        gs_mean_nr_jerk_mm=gs_mean_nr_jerk_mm.astype(np.float32),
                        gs_spatial_mm=gs_spatial_mm.astype(np.float32),
                        dist_to_surface_mm=dist_to_surface_mm.astype(np.float32),
                        opacity_vals=opacity_vals.astype(np.float32),
                        sh_per_gauss_var=sh_per_gauss_var.astype(np.float32),
                        scale_norm=scale_norm.astype(np.float32),
                        window_starts=np.array(window_starts),
                        seq_id=seq_id,
                        n_frames_total=n_frames_total,
                        )
    print(f"Saved: {data_path}")

    # ---- Summary verdicts ----
    print(f"\n{'='*60}")
    print("DIAGNOSIS SUMMARY")
    print(f"{'='*60}")

    issues = []

    # Non-rigid residual checks
    if gs_mean_nr_mm.mean() > 5:
        issues.append(f"CRITICAL: High non-rigid mean |Δμ|={gs_mean_nr_mm.mean():.1f}mm > 5mm")
    elif gs_mean_nr_mm.mean() > 2:
        issues.append(f"WARNING: Non-rigid mean |Δμ|={gs_mean_nr_mm.mean():.1f}mm > 2mm")

    nr_high_frac = (gs_mean_nr_mm > 10).mean()
    if nr_high_frac > 0.05:
        issues.append(f"WARNING: {nr_high_frac*100:.1f}% Gaussians have >10mm non-rigid residual")

    nr_at_clamp = (gs_max_nr_mm >= max_offset_mm * 0.95).mean()
    if nr_at_clamp > 0.1:
        issues.append(f"CRITICAL: {nr_at_clamp*100:.1f}% Gaussians hit max_offset clamp ({max_offset_mm:.0f}mm)")

    # Temporal jerk
    if gs_mean_nr_jerk_mm.mean() > 3:
        issues.append(f"WARNING: High non-rigid jerk ({gs_mean_nr_jerk_mm.mean():.1f}mm > 3mm)")

    # Floaters
    floater_frac = n_floaters / N_gs
    if floater_frac > 0.1:
        issues.append(f"CRITICAL: {floater_frac*100:.1f}% floaters (>50mm)")
    elif floater_frac > 0.02:
        issues.append(f"WARNING: {floater_frac*100:.1f}% floaters (>50mm)")

    # Opacity
    if (opacity_vals < 0.01).mean() > 0.3:
        issues.append(f"WARNING: {(opacity_vals < 0.01).mean()*100:.1f}% near-zero opacity")

    # SH
    if (sh_per_gauss_var < 1e-8).mean() > 0.5:
        issues.append(f"WARNING: {(sh_per_gauss_var < 1e-8).mean()*100:.1f}% zero SH variance")

    # Per-body-part high residual
    for gname, sub_parts in group_defs.items():
        mask = np.zeros(N_gs, dtype=bool)
        for sp in sub_parts:
            mask = mask | part_masks.get(sp, np.zeros(N_gs, dtype=bool))
        if mask.sum() > 0:
            pm = gs_mean_nr_mm[mask].mean()
            if pm > 8:
                issues.append(f"CRITICAL: {gname} non-rigid |Δμ|={pm:.1f}mm (very high)")
            elif pm > 4:
                issues.append(f"WARNING: {gname} non-rigid |Δμ|={pm:.1f}mm (elevated)")

    if issues:
        for issue in issues:
            print(f"  [!] {issue}")
        print(f"\n  Found {len(issues)} issue(s).")
    else:
        print("  All checks PASS.")

    print(f"\nDone. Outputs in {args.out}/")


if __name__ == '__main__':
    run(parse_args())
