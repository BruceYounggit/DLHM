"""
Stage 1 train/val test — static single-frame modeling.

Trains the DINOv2 encoder + UNet decoder on a single frame from the TRAIN
sequence (0012_09), periodically evaluating on a held-out VAL sequence
(0034_04) to measure generalization.

Loss: weighted L1 (fg×10) + 0.1 × L1_mask

Usage (from LHM repo root):
    conda run -n diffuman4d python DLHM/src/tests/test_stage1_train_val.py \
        [--steps 3000] [--lr 5e-4] [--uv 256] [--feat 256] [--base_ch 32] \
        [--vis_every 300] [--out DLHM/results/stage1_trainval/v1]
"""

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import lpips
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
CFG_PATH    = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
SEQ_CFG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'dna_sequences.yaml')
DATA_ROOT   = '/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed'

# Lazy-initialized LPIPS model (AlexNet backbone, lightweight)
_lpips_fn = None


def _get_lpips():
    global _lpips_fn
    if _lpips_fn is None:
        _lpips_fn = lpips.LPIPS(net='alex').to(DEVICE)
    return _lpips_fn


def fg_psnr(pred_rgb, gt_rgb, gt_mask):
    """fg-PSNR for a single view. pred_rgb is white-bg rendered."""
    mask  = (gt_mask > 0.5).squeeze(1)
    gt_wb = gt_rgb * gt_mask + (1 - gt_mask)
    mse = ((pred_rgb - gt_wb) ** 2)[mask.expand_as(pred_rgb)].mean()
    if mse < 1e-10:
        return 100.0
    return -10.0 * math.log10(mse.item())


def fg_lpips(pred_rgb, gt_rgb, gt_mask):
    """fg-LPIPS for a single view. Lower is better. Both inputs white-bg composited."""
    gt_wb = gt_rgb * gt_mask + (1 - gt_mask)
    # pred_rgb is already white-bg rendered from the model
    lpips_fn = _get_lpips()
    dev = next(lpips_fn.parameters()).device
    # LPIPS expects (B, 3, H, W) in [0,1], normalize=True handles the scaling
    return lpips_fn(pred_rgb.unsqueeze(0).to(dev),
                    gt_wb.unsqueeze(0).to(dev),
                    normalize=True).item()


def fg_psnr_allviews(pred_rgbs, gt_rgbs, gt_masks):
    """Compute fg-PSNR for each view; return (mean, per_view_list)."""
    V = pred_rgbs.shape[1]
    psnrs = [fg_psnr(pred_rgbs[:, v], gt_rgbs[:, v], gt_masks[:, v]) for v in range(V)]
    return sum(psnrs) / V, psnrs


def fg_lpips_allviews(pred_rgbs, gt_rgbs, gt_masks):
    """Compute fg-LPIPS for each view; return (mean, per_view_list)."""
    V = pred_rgbs.shape[1]
    lpips_vals = [fg_lpips(pred_rgbs[:, v], gt_rgbs[:, v], gt_masks[:, v]) for v in range(V)]
    return sum(lpips_vals) / V, lpips_vals


def build_batch(ds, frame_idx=0, device='cuda'):
    item = ds[frame_idx]
    return {
        'images':    item['images'].unsqueeze(0).to(device),
        'masks':     item['masks'].unsqueeze(0).to(device),
        'Ks':        item['Ks'].unsqueeze(0).to(device),
        'viewmats':  item['viewmats'].unsqueeze(0).to(device),
        'smplx_params': {k: v.unsqueeze(0).to(device)
                         for k, v in item['smplx_params'].items()},
    }


def compute_val_metrics(model, batch):
    """Run inference and compute mean fg-PSNR and fg-LPIPS on a batch."""
    with torch.no_grad():
        out = model(batch)
    pred_rgbs  = out['rendered'][:, :, 0]
    pred_masks = out['rendered_mask'][:, :, 0]
    gt_rgbs    = batch['images'][:, :, 0]
    gt_masks   = batch['masks'][:, :, 0]
    psnr_mean, _ = fg_psnr_allviews(pred_rgbs, gt_rgbs, gt_masks)
    lpips_mean, _ = fg_lpips_allviews(pred_rgbs, gt_rgbs, gt_masks)
    return psnr_mean, lpips_mean, pred_rgbs, pred_masks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps',     type=int,   default=3000)
    parser.add_argument('--lr',        type=float, default=5e-4)
    parser.add_argument('--uv',        type=int,   default=256)
    parser.add_argument('--feat',      type=int,   default=256)
    parser.add_argument('--base_ch',   type=int,   default=32)
    parser.add_argument('--frame',     type=int,   default=0,
                        help='Frame index for both train and val')
    parser.add_argument('--vis_every', type=int,   default=300)
    parser.add_argument('--out',       type=str,   default='DLHM/results/stage1_trainval/v1')
    parser.add_argument('--fg_weight', type=float, default=10.0)
    parser.add_argument('--bf16',      action='store_true', default=True)
    parser.add_argument('--val_mask_source', type=str, default='file',
                        choices=['file', 'birefnet'],
                        help='Mask source for val dataset (default: file). '
                             'Use birefnet for sequences with misaligned masks.')

    args = parser.parse_args()

    os.makedirs(f'{args.out}/vis_train', exist_ok=True)
    os.makedirs(f'{args.out}/vis_val', exist_ok=True)

    from src.utils.vis_utils import save_vis_grid, save_loss_curve

    # ── Load sequence config ──────────────────────────────────────────────
    seq_cfg = OmegaConf.load(SEQ_CFG_PATH)
    train_seq = seq_cfg.stage1.train
    val_seq   = seq_cfg.stage1.val
    train_root = os.path.join(DATA_ROOT, train_seq)
    val_root   = os.path.join(DATA_ROOT, val_seq)

    # ── Config ────────────────────────────────────────────────────────────
    cfg = OmegaConf.load(CFG_PATH)
    cfg.training.stage              = 1
    cfg.model.uv_resolution         = args.uv
    cfg.model.feature_dim           = args.feat
    cfg.model.decoder.base_channels = args.base_ch
    cfg.debug.image_size            = 256
    cfg.debug.num_frames            = 1
    cfg.debug.num_views             = 4

    # ── Datasets ──────────────────────────────────────────────────────────
    from src.data.debug_dataset import DebugSingleSequenceDataset
    ds_train = DebugSingleSequenceDataset(
        data_root=train_root, num_frames=1, num_views=4, image_size=256,
    )
    ds_val = DebugSingleSequenceDataset(
        data_root=val_root, num_frames=1, num_views=4, image_size=256,
        mask_source=args.val_mask_source,
    )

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

    # ── Build batches ─────────────────────────────────────────────────────
    batch_train = build_batch(ds_train, frame_idx=args.frame, device=DEVICE)
    batch_val   = build_batch(ds_val,   frame_idx=args.frame, device=DEVICE)
    V = batch_train['images'].shape[1]

    print(f"Train: {train_seq} ({train_root})  |  Val: {val_seq} ({val_root})")
    print(f"UV={args.uv}, feat={args.feat}, base_ch={args.base_ch}, V={V}, "
          f"vis_every={args.vis_every}, fg_weight={args.fg_weight}")
    print(f"Starting {args.steps}-step Stage 1 train/val test → {args.out}")

    # ── Pre-compute SMPL-X mesh for vis (train only) ──────────────────────
    from src.utils.vis_utils import _compute_posed_smplx_mesh
    smplx_t0_train = {k: (v[0] if isinstance(v, torch.Tensor) and v.dim() >= 2 else v)
                       for k, v in batch_train['smplx_params'].items()}
    smplx_verts_train, smplx_faces_train, mesh_ok_train = _compute_posed_smplx_mesh(
        model.smplx_utils, smplx_t0_train, DEVICE)

    smplx_t0_val = {k: (v[0] if isinstance(v, torch.Tensor) and v.dim() >= 2 else v)
                     for k, v in batch_val['smplx_params'].items()}
    smplx_verts_val, smplx_faces_val, mesh_ok_val = _compute_posed_smplx_mesh(
        model.smplx_utils, smplx_t0_val, DEVICE)
    # Note: SMPL-X mesh uses TRAIN identity (betas from 0012_09).
    # Val wireframe will show train body shape overlaid on val rendering —
    # this is intentional: we use the same canonical body shape.

    # ── CSV logging ───────────────────────────────────────────────────────
    csv_path   = f'{args.out}/psnr_curve.csv'
    V_names    = [f'psnr_v{v}' for v in range(V)]
    csv_fields = (['step', 'fg_psnr', 'train_psnr', 'val_psnr', 'psnr_gap',
                   'train_lpips', 'val_lpips', 'lpips_gap']
                  + [f'train_psnr_v{v}' for v in range(V)]
                  + [f'train_lpips_v{v}' for v in range(V)]
                  + ['rgb_loss', 'mask_loss', 'loss'])
    csv_file   = open(csv_path, 'w', newline='')
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()

    log_rows = []

    for step in range(args.steps + 1):
        optimizer.zero_grad()

        # Forward pass with optional bf16
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
            out = model(batch_train)
        pred_rgbs  = out['rendered'][:, :, 0]       # (1,V,3,H,W)
        pred_masks = out['rendered_mask'][:, :, 0]  # (1,V,1,H,W)
        gt_rgbs    = batch_train['images'][:, :, 0]
        gt_masks   = batch_train['masks'][:, :, 0]

        # Weighted L1 loss
        gt_wb  = gt_rgbs * gt_masks + (1 - gt_masks)
        weight = torch.where(gt_masks > 0.5,
                             torch.full_like(gt_masks, args.fg_weight),
                             torch.ones_like(gt_masks))
        rgb_loss  = (pred_rgbs - gt_wb).abs().mul(weight.expand_as(pred_rgbs)).mean()
        mask_loss = F.l1_loss(pred_masks, gt_masks.float())
        loss      = rgb_loss + 0.1 * mask_loss

        if step > 0:
            if step == 1:
                print(f"[DEBUG] pred_rgbs requires_grad={pred_rgbs.requires_grad}, "
                      f"grad_fn={pred_rgbs.grad_fn}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        # ── Log (every 100 steps or at vis checkpoints) ───────────────────
        if step % 100 == 0 or (step > 0 and step % args.vis_every == 0):
            # Train metrics
            with torch.no_grad():
                train_psnr, train_psnr_pv = fg_psnr_allviews(
                    pred_rgbs, batch_train['images'][:, :, 0],
                    batch_train['masks'][:, :, 0])
                train_lpips, train_lpips_pv = fg_lpips_allviews(
                    pred_rgbs, batch_train['images'][:, :, 0],
                    batch_train['masks'][:, :, 0])
            # Val metrics
            val_psnr, val_lpips, _, _ = compute_val_metrics(model, batch_val)

            lr_now = scheduler.get_last_lr()[0] if step > 0 else args.lr
            gap = train_psnr - val_psnr
            lpips_gap = val_lpips - train_lpips
            pv_str = ' '.join(f'v{i}={p:.1f}' for i, p in enumerate(train_psnr_pv))
            print(f"  Step {step:4d} | loss={loss.item():.4f} | "
                  f"train_psnr={train_psnr:.2f}dB [{pv_str}] | "
                  f"val_psnr={val_psnr:.2f}dB | gap={gap:.2f}dB | "
                  f"train_lpips={train_lpips:.4f} val_lpips={val_lpips:.4f} | "
                  f"rgb={rgb_loss.item():.4f} mask={mask_loss.item():.4f} | "
                  f"lr={lr_now:.2e}")

            row = {'step': step,
                   'fg_psnr': train_psnr,  # for save_loss_curve compat
                   'train_psnr': train_psnr,
                   'val_psnr': val_psnr,
                   'psnr_gap': gap,
                   'train_lpips': train_lpips,
                   'val_lpips': val_lpips,
                   'lpips_gap': lpips_gap,
                   **{f'train_psnr_v{v}': train_psnr_pv[v] for v in range(V)},
                   **{f'train_lpips_v{v}': train_lpips_pv[v] for v in range(V)},
                   'rgb_loss': rgb_loss.item(),
                   'mask_loss': mask_loss.item(),
                   'loss': loss.item()}
            if not log_rows or log_rows[-1]['step'] != step:
                log_rows.append(row)
                csv_writer.writerow(row)
                csv_file.flush()

        # ── Vis checkpoint ────────────────────────────────────────────────
        if step % args.vis_every == 0:
            with torch.no_grad():
                # Train vis
                save_vis_grid(step, f'{args.out}/vis_train',
                              pred_rgbs.detach(), pred_masks.detach(),
                              batch_train['images'][:, :, 0],
                              batch_train['masks'][:, :, 0], stage=1,
                              smplx_verts_world=smplx_verts_train if mesh_ok_train else None,
                              smplx_faces=smplx_faces_train if mesh_ok_train else None,
                              Ks=batch_train['Ks'][0],
                              viewmats=batch_train['viewmats'][0])
                # Val vis
                val_psnr_v, _, val_rgbs, val_masks = compute_val_metrics(model, batch_val)
                save_vis_grid(step, f'{args.out}/vis_val',
                              val_rgbs, val_masks,
                              batch_val['images'][:, :, 0],
                              batch_val['masks'][:, :, 0], stage=1,
                              smplx_verts_world=smplx_verts_val if mesh_ok_val else None,
                              smplx_faces=smplx_faces_val if mesh_ok_val else None,
                              Ks=batch_val['Ks'][0],
                              viewmats=batch_val['viewmats'][0])
                save_loss_curve(log_rows, args.out,
                                title=f'Stage 1 train/val — {args.out}')

    csv_file.close()

    # ── Final ─────────────────────────────────────────────────────────────
    val_psnr_final, val_lpips_final, _, _ = compute_val_metrics(model, batch_val)
    with torch.no_grad():
        out_f = model(batch_train)
        train_psnr_final, _ = fg_psnr_allviews(
            out_f['rendered'][:, :, 0],
            batch_train['images'][:, :, 0],
            batch_train['masks'][:, :, 0])
        train_lpips_final, _ = fg_lpips_allviews(
            out_f['rendered'][:, :, 0],
            batch_train['images'][:, :, 0],
            batch_train['masks'][:, :, 0])

    # Final vis
    save_vis_grid(args.steps, f'{args.out}/vis_train',
                  out_f['rendered'][:, :, 0], out_f['rendered_mask'][:, :, 0],
                  batch_train['images'][:, :, 0], batch_train['masks'][:, :, 0],
                  stage=1,
                  smplx_verts_world=smplx_verts_train if mesh_ok_train else None,
                  smplx_faces=smplx_faces_train if mesh_ok_train else None,
                  Ks=batch_train['Ks'][0],
                  viewmats=batch_train['viewmats'][0])
    val_psnr_vf, _, val_rgbs_f, val_masks_f = compute_val_metrics(model, batch_val)
    save_vis_grid(args.steps, f'{args.out}/vis_val',
                  val_rgbs_f, val_masks_f,
                  batch_val['images'][:, :, 0], batch_val['masks'][:, :, 0],
                  stage=1,
                  smplx_verts_world=smplx_verts_val if mesh_ok_val else None,
                  smplx_faces=smplx_faces_val if mesh_ok_val else None,
                  Ks=batch_val['Ks'][0],
                  viewmats=batch_val['viewmats'][0])
    save_loss_curve(log_rows, args.out,
                    title=f'Stage 1 train/val — {args.out}')

    print(f"\n{'='*60}")
    print(f"Stage 1 train/val results:")
    print(f"  Train ({train_seq}): {train_psnr_final:.2f} dB PSNR, {train_lpips_final:.4f} LPIPS")
    print(f"  Val   ({val_seq}):   {val_psnr_final:.2f} dB PSNR, {val_lpips_final:.4f} LPIPS")
    print(f"  Generalization gap:  {train_psnr_final - val_psnr_final:.2f} dB PSNR, {val_lpips_final - train_lpips_final:.4f} LPIPS")
    print(f"{'='*60}")
    print(f"Saved to {args.out}/")


if __name__ == '__main__':
    main()
