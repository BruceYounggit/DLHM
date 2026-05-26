"""
Stage 1 single-frame overfit on MVHumanNet++.

Overfits the DINOv2 encoder + UNet decoder on ONE frame from ONE identity,
verifying that SMPL-X projection mask aligns with the body mask.

Per the experiment skill:
  - Source cameras: cam_00, cam_04, cam_08, cam_12
  - First frame (frame_id=0025)

Visualization (saved every --vis_every steps):
  vis/step_{N:05d}.png  — 4 columns: GT input | GT white-bg | Pred white-bg | |Diff|×3
  vis/projection_check.png — SMPL-X silhouette overlay on GT images + IoU
  vis/loss_curve.png    — fg-PSNR + rgb/mask loss vs iteration

IoU log: {out_dir}/iou_log.json — per-view IoU between SMPL-X projection & GT mask

Usage (from LHM repo root):
    python DLHM/src/tests/test_stage1_mvhpp.py \
        --seq 100831 --frame 0 --tag stage1_mvhpp_v1 \
        --steps 3000 --lr 5e-4 --uv 256 --feat 256 --base_ch 32 \
        --vis_every 300 --out DLHM/results/stage1/mvhpp_v1
"""

import argparse
import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

DEVICE   = 'cuda' if torch.cuda.is_available() else 'cpu'
CFG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT = '/mnt/d/Datasets/MVHumanNet++/mvhumannet++_10demo/main'

# Experiment skill camera split (source cameras only)
SOURCE_CAMERAS = ['cam_00', 'cam_04', 'cam_08', 'cam_12']


def fg_psnr(pred_rgb, gt_rgb, gt_mask):
    """fg-PSNR for a single view. pred_rgb is white-bg rendered."""
    mask  = (gt_mask > 0.5).squeeze(1)
    gt_wb = gt_rgb * gt_mask + (1 - gt_mask)
    mse = ((pred_rgb - gt_wb) ** 2)[mask.expand_as(pred_rgb)].mean()
    if mse < 1e-10:
        return 100.0
    return -10.0 * math.log10(mse.item())


def fg_psnr_allviews(pred_rgbs, gt_rgbs, gt_masks):
    """Compute fg-PSNR for each view; return (mean, per_view_list)."""
    V = pred_rgbs.shape[1] if pred_rgbs.dim() >= 5 else pred_rgbs.shape[0]
    psnrs = [fg_psnr(pred_rgbs[:, v] if pred_rgbs.dim() >= 5 else pred_rgbs[v],
                     gt_rgbs[:, v] if gt_rgbs.dim() >= 5 else gt_rgbs[v],
                     gt_masks[:, v] if gt_masks.dim() >= 5 else gt_masks[v])
             for v in range(V)]
    return sum(psnrs) / V, psnrs


def build_batch_single_frame(ds, seq_idx=0, device='cuda'):
    """Load a single item from MVHumanNetppDataset and add batch dim."""
    item = ds[seq_idx]
    batch = {
        'images':    item['images'].unsqueeze(0).to(device),
        'masks':     item['masks'].unsqueeze(0).to(device),
        'Ks':        item['Ks'].unsqueeze(0).to(device),
        'viewmats':  item['viewmats'].unsqueeze(0).to(device),
        'smplx_params': {k: v.unsqueeze(0).to(device)
                         for k, v in item['smplx_params'].items()},
    }
    return batch


def _render_mesh_mask(verts_world, faces, w2c, K_np, H, W):
    """Render a filled binary mask from projected mesh vertices. Returns (H,W) uint8."""
    from PIL import Image, ImageDraw

    ones = np.ones((verts_world.shape[0], 1), dtype=np.float32)
    pts_h = np.concatenate([verts_world, ones], axis=1)
    p_cam = (w2c @ pts_h.T).T
    z = p_cam[:, 2]
    front = z > 0.01

    uv = np.full((verts_world.shape[0], 2), -999.0, dtype=np.float32)
    if front.any():
        uv_f = (K_np @ (p_cam[front, :3] / z[front, None]).T).T  # (N, 3)
        uv[front, 0] = uv_f[:, 0]
        uv[front, 1] = uv_f[:, 1]

    canvas = Image.new('L', (W, H), 0)
    draw = ImageDraw.Draw(canvas)
    # Batch all triangle polygons in one pass
    all_pts = []
    for fi in range(faces.shape[0]):
        tri = faces[fi]
        pts = [(float(uv[i, 0]), float(uv[i, 1])) for i in tri]
        if not any(p[0] < -W or p[0] > 2*W or p[1] < -H or p[1] > 2*H for p in pts):
            draw.polygon(pts, fill=255)
    return (np.array(canvas) > 0).astype(np.uint8)


def _get_mask_bbox(mask):
    """Return (x1, x2, y1, y2, w, h) for a binary mask, or (0,0,0,0,0,0) if empty."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return 0, 0, 0, 0, 0, 0
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()), int(xs.max() - xs.min()), int(ys.max() - ys.min())


def compute_smplx_projection_iou(smplx_utils, smplx_params_t, Ks, viewmats, gt_masks, device,
                                  smpl_scale=None):
    """
    Project SMPL-X mesh to each camera view and compute IoU with GT body mask.

    Args:
        smpl_scale: If None, auto-computed from per-view bbox height/width ratios.
                    Applied to mesh vertices (around body center) before projection.

    Returns: (per_view_iou, mean_iou, rendered_masks, verts_world, faces, smpl_scale)
    """
    from src.utils.vis_utils import _compute_posed_smplx_mesh
    from src.utils.render_utils import c2w_to_w2c

    verts_world, faces, mesh_ok = _compute_posed_smplx_mesh(smplx_utils, smplx_params_t, device)
    if not mesh_ok:
        return None, 0.0, [], None, None, 1.0

    V = Ks.shape[0] if Ks.dim() == 3 else Ks.shape[1]
    H, W = gt_masks.shape[-2:]

    # Build per-view w2c matrices (model pipeline: c2w OpenGL → w2c OpenCV)
    c2w_cv = viewmats.clone()
    c2w_cv[..., :3, 1:3] *= -1
    if c2w_cv.dim() == 4:
        c2w_cv = c2w_cv.view(-1, 4, 4)
    w2c_mats = c2w_to_w2c(c2w_cv)

    # Helper: extract GT mask for view v from (B, V, T, C, H, W) or (V, T, C, H, W)
    def _extract_gt_mask(gt_masks, v):
        gm = gt_masks
        # Strip leading batch dim if present (dim 0 == 1)
        if gm.dim() >= 5 and gm.shape[0] == 1:
            gm = gm[0]
        # Now (V, T, C, H, W) or (V, C, H, W) — index view v
        gm = gm[v]
        # Strip remaining leading dims (T, C) until we get (H, W)
        while gm.dim() > 2:
            gm = gm[0]
        return (gm.cpu().numpy() > 0.5).astype(np.uint8)

    # ── Auto-compute smpl_scale from bbox ratios ───────────────────────────
    if smpl_scale is None:
        per_view_scales = []
        for v in range(V):
            w2c = w2c_mats[v].cpu().numpy()
            K_np = Ks[v].cpu().numpy()
            rendered = _render_mesh_mask(verts_world, faces, w2c, K_np, H, W)
            gt_mask_np = _extract_gt_mask(gt_masks, v)

            _, _, _, _, smpl_w, smpl_h = _get_mask_bbox(rendered)
            _, _, _, _, gt_w,   gt_h   = _get_mask_bbox(gt_mask_np)

            if smpl_h > 0 and smpl_w > 0 and gt_h > 0 and gt_w > 0:
                # Geometric mean of h/w ratios: preserves aspect ratio sense
                scale_v = np.sqrt((gt_h * gt_w) / (smpl_h * smpl_w))
                per_view_scales.append(float(scale_v))

        if per_view_scales:
            smpl_scale = float(np.median(per_view_scales))
            smpl_scale = max(0.7, min(1.3, smpl_scale))  # clamp
        else:
            smpl_scale = 1.0

    # ── Apply scale: shrink/expand mesh around body center ─────────────────
    center = verts_world.mean(axis=0)
    verts_scaled = center + (verts_world - center) * smpl_scale

    # ── Render with scaled mesh, compute IoUs ──────────────────────────────
    ious = []
    rendered_masks = []

    for v in range(V):
        w2c = w2c_mats[v].cpu().numpy()
        K_np = Ks[v].cpu().numpy()
        rendered = _render_mesh_mask(verts_scaled, faces, w2c, K_np, H, W)
        gt_mask_np = _extract_gt_mask(gt_masks, v)

        inter = (rendered & gt_mask_np).sum()
        union = (rendered | gt_mask_np).sum()
        ious.append(float(inter / max(union, 1)))
        rendered_masks.append(rendered)

    mean_iou = sum(ious) / len(ious) if ious else 0.0
    per_view = {f'cam_{i:02d}': ious[i] if i < len(ious) else 0.0
                for i in range(V)}
    return per_view, mean_iou, rendered_masks, verts_scaled, faces, smpl_scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq',       type=str, default='100831')
    parser.add_argument('--frame',     type=int, default=0,
                        help='Frame index into the sequence (0 = first frame 0025)')
    parser.add_argument('--steps',     type=int,   default=3000)
    parser.add_argument('--lr',        type=float, default=5e-4)
    parser.add_argument('--uv',        type=int,   default=256)
    parser.add_argument('--feat',      type=int,   default=256)
    parser.add_argument('--base_ch',   type=int,   default=32)
    parser.add_argument('--vis_every', type=int,   default=300)
    parser.add_argument('--tag',       type=str,   default='',
                        help='Version tag for output files')
    parser.add_argument('--out',       type=str,   default='DLHM/results/stage1/mvhpp_v1')
    parser.add_argument('--fg_weight', type=float, default=10.0,
                        help='Foreground loss weight')
    parser.add_argument('--smpl_scale', type=float, default=None,
                        help='Scale SMPL-X mesh to match GT mask bbox (auto if unset)')
    args = parser.parse_args()

    tag_str = f'_{args.tag}' if args.tag else ''
    os.makedirs(f'{args.out}/vis', exist_ok=True)

    from src.utils.vis_utils import save_vis_grid, save_loss_curve

    # ── Config ────────────────────────────────────────────────────────────
    cfg = OmegaConf.load(CFG_PATH)
    cfg.training.stage              = 1
    cfg.model.uv_resolution         = args.uv
    cfg.model.feature_dim           = args.feat
    cfg.model.decoder.base_channels = args.base_ch
    cfg.debug.image_size            = 256
    cfg.debug.num_frames            = 1
    cfg.debug.num_views             = len(SOURCE_CAMERAS)

    # ── Dataset (single sequence, fixed cameras, first frame) ──────────
    from src.data.mvhumannetpp import MVHumanNetppDataset
    ds = MVHumanNetppDataset(
        data_root=DATA_ROOT,
        num_frames=1,
        num_views=len(SOURCE_CAMERAS),
        image_size=256,
        split='train',
        camera_ids=SOURCE_CAMERAS,
        sequence_ids=[args.seq],
    )
    print(f"[Dataset] {len(ds)} items for seq {args.seq} with cameras {SOURCE_CAMERAS}")

    # ── Model ─────────────────────────────────────────────────────────────
    from src.models.d_lhm import DLHM
    model    = DLHM(cfg).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")

    # ── Optimizer ─────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps,
    )

    # ── Fixed batch ───────────────────────────────────────────────────────
    batch   = build_batch_single_frame(ds, seq_idx=args.frame, device=DEVICE)
    V       = batch['images'].shape[1]
    gt_rgb  = batch['images'][:, 0, 0]
    gt_mask = batch['masks'][:, 0, 0]

    # Camera names for logging
    cam_names = [f'cam_{i:02d}' for i in range(V)]

    print(f"Seq={args.seq}  UV={args.uv}  feat={args.feat}  base_ch={args.base_ch}  "
          f"V={V}  vis_every={args.vis_every}")
    print(f"Starting {args.steps}-step Stage 1 overfit → {args.out}")

    # ── SMPL-X Projection IoU Diagnostic ──────────────────────────────────
    print("\n[SMPL-X Projection IoU]")
    smplx_t0 = {k: (v[0] if isinstance(v, torch.Tensor) and v.dim() >= 2 else v)
                for k, v in batch['smplx_params'].items()}
    iou_per_view, iou_mean, rend_masks, smplx_verts, smplx_faces, smpl_scale = \
        compute_smplx_projection_iou(
            model.smplx_utils, smplx_t0,
            batch['Ks'][0], batch['viewmats'][0],
            batch['masks'], DEVICE,
            smpl_scale=args.smpl_scale)

    if iou_per_view:
        for cam_name, iou_val in iou_per_view.items():
            print(f"  {cam_name}: IoU = {iou_val:.4f}")
        print(f"  Mean IoU: {iou_mean:.4f}")
        print(f"  Auto smpl_scale: {smpl_scale:.4f} {'(user)' if args.smpl_scale is not None else '(auto)'}")

        # Save IoU log
        iou_log = {
            'sequence': args.seq,
            'frame': args.frame,
            'source_cameras': SOURCE_CAMERAS,
            'per_view_iou': iou_per_view,
            'mean_iou': iou_mean,
            'smpl_scale': float(smpl_scale),
        }
        iou_path = os.path.join(args.out, f'iou_log{tag_str}.json')
        with open(iou_path, 'w') as f:
            json.dump(iou_log, f, indent=2)
        print(f"Saved IoU log to {iou_path}")
    else:
        print("  [WARN] SMPL-X mesh computation failed, skipping IoU check")

    # ── Pre-compute SMPL-X mesh for vis grid ──────────────────────────────
    from src.utils.vis_utils import _compute_posed_smplx_mesh
    smplx_mesh_verts, smplx_mesh_faces, mesh_ok = _compute_posed_smplx_mesh(
        model.smplx_utils, smplx_t0, DEVICE)
    if mesh_ok:
        print(f"[INFO] SMPL-X mesh: {smplx_mesh_verts.shape[0]} verts — will show silhouette in vis")
    else:
        print("[WARN] SMPL-X mesh unavailable; vis 4th col = |Diff|×3")

    # ── Save step-0 vis ───────────────────────────────────────────────────
    with torch.no_grad():
        out0 = model(batch)
        pred_rgbs0  = out0['rendered'][:, :, 0]
        pred_masks0 = out0['rendered_mask'][:, :, 0]
    save_vis_grid(0, args.out,
                  pred_rgbs0.detach(), pred_masks0.detach(),
                  batch['images'][:, :, 0], batch['masks'][:, :, 0], stage=1,
                  smplx_verts_world=smplx_mesh_verts if mesh_ok else None,
                  smplx_faces=smplx_mesh_faces if mesh_ok else None,
                  Ks=batch['Ks'][0],
                  viewmats=batch['viewmats'][0])

    # ── Training loop ─────────────────────────────────────────────────────
    log_rows   = []
    csv_path   = f'{args.out}/psnr_curve{tag_str}.csv'
    V_names    = [f'psnr_{cn}' for cn in cam_names]
    iou_names  = [f'iou_{cn}' for cn in cam_names]
    csv_fields = ['step', 'fg_psnr'] + V_names + iou_names + \
                 ['mean_iou', 'rgb_loss', 'mask_loss', 'loss']
    csv_file   = open(csv_path, 'w', newline='')
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()

    for step in range(args.steps + 1):
        optimizer.zero_grad()

        out        = model(batch)
        pred_rgbs  = out['rendered'][:, :, 0]       # (1,V,3,H,W)
        pred_masks = out['rendered_mask'][:, :, 0]  # (1,V,1,H,W)
        gt_rgbs    = batch['images'][:, :, 0]
        gt_masks   = batch['masks'][:, :, 0]

        gt_wb     = gt_rgbs * gt_masks + (1 - gt_masks)
        weight    = torch.where(gt_masks > 0.5,
                                torch.full_like(gt_masks, args.fg_weight),
                                torch.ones_like(gt_masks))
        rgb_loss  = (pred_rgbs - gt_wb).abs().mul(weight.expand_as(pred_rgbs)).mean()
        mask_loss = F.l1_loss(pred_masks, gt_masks.float())
        loss      = rgb_loss + 0.1 * mask_loss

        if step > 0:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        # ── Log ───────────────────────────────────────────────────────────
        if step % 100 == 0 or (step > 0 and step % args.vis_every == 0):
            with torch.no_grad():
                psnr_mean, psnr_per_view = fg_psnr_allviews(
                    pred_rgbs, batch['images'][:, :, 0], batch['masks'][:, :, 0])
            lr_now = scheduler.get_last_lr()[0] if step > 0 else args.lr
            pv_str = ' '.join(f'{cn}={p:.1f}' for cn, p in zip(cam_names, psnr_per_view))
            print(f"  Step {step:4d} | loss={loss.item():.4f} | fg_psnr={psnr_mean:.2f}dB"
                  f" [{pv_str}]"
                  f" | rgb={rgb_loss.item():.4f} mask={mask_loss.item():.4f}"
                  f" | lr={lr_now:.2e}")
            row = {'step': step, 'fg_psnr': psnr_mean,
                   **{f'psnr_{cn}': psnr_per_view[v] for v, cn in enumerate(cam_names)},
                   'mean_iou': iou_mean,
                   **{f'iou_{cn}': iou_per_view.get(cn, 0.0) for cn in cam_names},
                   'rgb_loss': rgb_loss.item(), 'mask_loss': mask_loss.item(),
                   'loss': loss.item()}
            if not log_rows or log_rows[-1]['step'] != step:
                log_rows.append(row)
                csv_writer.writerow(row)
                csv_file.flush()

        # ── Vis checkpoint ────────────────────────────────────────────────
        if step % args.vis_every == 0:
            with torch.no_grad():
                save_vis_grid(step, args.out,
                              pred_rgbs.detach(), pred_masks.detach(),
                              gt_rgbs, gt_masks, stage=1,
                              smplx_verts_world=smplx_mesh_verts if mesh_ok else None,
                              smplx_faces=smplx_mesh_faces if mesh_ok else None,
                              Ks=batch['Ks'][0],
                              viewmats=batch['viewmats'][0])
                save_loss_curve(log_rows, args.out,
                                title=f'Stage 1 MVHumanNet++ {args.seq} — {args.out}')

    csv_file.close()

    # ── Final ─────────────────────────────────────────────────────────────
    with torch.no_grad():
        out_f      = model(batch)
        pred_rgbs  = out_f['rendered'][:, :, 0]
        pred_masks = out_f['rendered_mask'][:, :, 0]
        final_psnr = fg_psnr(pred_rgbs[:, 0], gt_rgb, gt_mask)

    save_vis_grid(args.steps, args.out,
                  pred_rgbs, pred_masks,
                  batch['images'][:, :, 0], batch['masks'][:, :, 0], stage=1,
                  smplx_verts_world=smplx_mesh_verts if mesh_ok else None,
                  smplx_faces=smplx_mesh_faces if mesh_ok else None,
                  Ks=batch['Ks'][0],
                  viewmats=batch['viewmats'][0])
    save_loss_curve(log_rows, args.out,
                    title=f'Stage 1 MVHumanNet++ {args.seq} — {args.out}')

    print(f"\n{'='*60}")
    print(f"Stage 1 MVHumanNet++ {args.seq} | final fg-PSNR: {final_psnr:.2f} dB")
    print(f"SMPL-X projection mean IoU: {iou_mean:.4f}")
    print(f"{'='*60}")
    print(f"Saved to {args.out}/")


if __name__ == '__main__':
    main()
