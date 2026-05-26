"""
Stage 1 single-sequence overfit test.

Overfits the DINOv2 encoder + UNet decoder on a single frame from 0012_09,
measuring fg-PSNR vs Stage 0's 21 dB ceiling.

Visualization (saved every --vis_every steps):
  vis/step_{N:05d}.png  — grid: each row = one camera view,
                           columns: GT input | GT white-bg | Pred white-bg | |Diff|×3
  vis/loss_curve.png    — fg-PSNR + rgb/mask loss vs iteration (live-updated)

Usage (from LHM repo root):
    conda run -n diffuman4d python DLHM/src/tests/test_stage1_overfit.py \
        [--steps 3000] [--lr 5e-4] [--uv 256] [--feat 256] [--base_ch 32] \
        [--vis_every 300] [--out DLHM/results/stage1_v1]
"""

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

DEVICE   = 'cuda' if torch.cuda.is_available() else 'cpu'
CFG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT = '/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09'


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
    V = pred_rgbs.shape[1]
    psnrs = [fg_psnr(pred_rgbs[:, v], gt_rgbs[:, v], gt_masks[:, v]) for v in range(V)]
    return sum(psnrs) / V, psnrs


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps',     type=int,   default=3000)
    parser.add_argument('--lr',        type=float, default=5e-4)
    parser.add_argument('--uv',        type=int,   default=256)
    parser.add_argument('--feat',      type=int,   default=256)
    parser.add_argument('--base_ch',   type=int,   default=32)
    parser.add_argument('--frame',     type=int,   default=0)
    parser.add_argument('--vis_every', type=int,   default=300)
    parser.add_argument('--out',       type=str,   default='DLHM/results/stage1/v10')
    parser.add_argument('--fg_weight', type=float, default=10.0,
                        help='Foreground loss weight (bg weight = 1.0)')

    args = parser.parse_args()

    os.makedirs(f'{args.out}/vis', exist_ok=True)

    from src.utils.vis_utils import save_vis_grid, save_loss_curve

    # ── Config ────────────────────────────────────────────────────────────────
    cfg = OmegaConf.load(CFG_PATH)
    cfg.training.stage              = 1
    cfg.model.uv_resolution         = args.uv
    cfg.model.feature_dim           = args.feat
    cfg.model.decoder.base_channels = args.base_ch
    cfg.debug.image_size            = 256
    cfg.debug.num_frames            = 1
    cfg.debug.num_views             = 4

    # ── Dataset ───────────────────────────────────────────────────────────────
    from src.data.debug_dataset import DebugSingleSequenceDataset
    ds = DebugSingleSequenceDataset(
        data_root=DATA_ROOT, num_frames=1, num_views=4, image_size=256,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    from src.models.d_lhm import DLHM
    model    = DLHM(cfg).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")

    # ── Optimizer ─────────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps,
    )

    # ── Fixed batch ───────────────────────────────────────────────────────────
    batch   = build_batch(ds, frame_idx=args.frame, device=DEVICE)
    V       = batch['images'].shape[1]
    gt_rgb  = batch['images'][:, 0, 0]
    gt_mask = batch['masks'][:, 0, 0]

    print(f"UV={args.uv}, feat={args.feat}, base_ch={args.base_ch}, V={V}, "
          f"vis_every={args.vis_every}, fg_weight={args.fg_weight}")
    print(f"Starting {args.steps}-step Stage 1 overfit → {args.out}")

    # ── Projection diagnostic: project posed Gaussians onto GT at step 0 ──
    from src.utils.vis_utils import save_projection_diagnostic
    with torch.no_grad():
        diag_out = model(batch)
    # Get posed Gaussian means from deformation output (stored in canonical_gaussians after deform)
    # We run one forward to get the initial posed positions before any gradient update
    diag_posed_means = None
    if hasattr(model, 'deformation'):
        from src.models.d_lhm import _apply_lbs_positions
        smplx_t0 = {k: (v[:, 0] if isinstance(v, torch.Tensor) and v.dim() == 3 else v)
                    for k, v in batch['smplx_params'].items()}
        lbs_w, jT = model.smplx_utils.compute_lbs(smplx_t0, model.uv_valid_mask, DEVICE)
        tpose_xyz = model.uv_xyz_lut[model.uv_valid_mask].unsqueeze(0).to(DEVICE)
        diag_posed_means = _apply_lbs_positions(tpose_xyz, lbs_w, jT, DEVICE)
    save_projection_diagnostic(batch, args.out, posed_means=diag_posed_means)

    # ── Pre-compute full SMPL-X mesh vertices (constant, no offset learning) ──
    from src.utils.vis_utils import _compute_posed_smplx_mesh
    smplx_t0_for_mesh = {k: (v[0] if isinstance(v, torch.Tensor) and v.dim() >= 2 else v)
                         for k, v in batch['smplx_params'].items()}
    smplx_verts, smplx_faces, mesh_ok = _compute_posed_smplx_mesh(
        model.smplx_utils, smplx_t0_for_mesh, DEVICE)
    if mesh_ok:
        print(f"[INFO] SMPL-X mesh: {smplx_verts.shape[0]} verts, "
              f"{smplx_faces.shape[0]} faces — will render wireframe in vis grid")
    else:
        print("[WARN] SMPL-X mesh unavailable; vis grid will show |Diff|×3 in 4th col")

    log_rows   = []
    csv_path   = f'{args.out}/psnr_curve.csv'
    V_names    = [f'psnr_v{v}' for v in range(V)]
    csv_fields = ['step', 'fg_psnr'] + V_names + ['rgb_loss', 'mask_loss', 'loss']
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

        # White-bg rendered RGB (pred_rgbs already composited over white in stage 1)
        gt_wb     = gt_rgbs * gt_masks + (1 - gt_masks)       # GT composited over white
        # Weighted L1: high weight on fg (constrain person), low weight on bg
        # (bg weight=1.0 prevents Gaussians from drifting and causing chaotic bg)
        weight    = torch.where(gt_masks > 0.5,
                                torch.full_like(gt_masks, args.fg_weight),
                                torch.ones_like(gt_masks))    # (1,V,1,H,W)
        rgb_loss  = (pred_rgbs - gt_wb).abs().mul(weight.expand_as(pred_rgbs)).mean()
        mask_loss = F.l1_loss(pred_masks, gt_masks.float())
        loss      = rgb_loss + 0.1 * mask_loss

        if step > 0:
            if step == 1:
                print(f"[DEBUG] pred_rgbs requires_grad={pred_rgbs.requires_grad}, grad_fn={pred_rgbs.grad_fn}")
                print(f"[DEBUG] pred_masks requires_grad={pred_masks.requires_grad}, grad_fn={pred_masks.grad_fn}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        # ── Log every 100 steps or at vis checkpoints ─────────────────────────
        if step % 100 == 0 or (step > 0 and step % args.vis_every == 0):
            with torch.no_grad():
                psnr_mean, psnr_per_view = fg_psnr_allviews(
                    pred_rgbs, batch['images'][:, :, 0], batch['masks'][:, :, 0])
            lr_now = scheduler.get_last_lr()[0] if step > 0 else args.lr
            pv_str = ' '.join(f'v{i}={p:.1f}' for i, p in enumerate(psnr_per_view))
            print(f"  Step {step:4d} | loss={loss.item():.4f} | fg_psnr={psnr_mean:.2f}dB"
                  f" [{pv_str}]"
                  f" | rgb={rgb_loss.item():.4f} mask={mask_loss.item():.4f}"
                  f" | lr={lr_now:.2e}")
            row = {'step': step, 'fg_psnr': psnr_mean,
                   **{f'psnr_v{v}': psnr_per_view[v] for v in range(V)},
                   'rgb_loss': rgb_loss.item(), 'mask_loss': mask_loss.item(),
                   'loss': loss.item()}
            # Avoid duplicate rows
            if not log_rows or log_rows[-1]['step'] != step:
                log_rows.append(row)
                csv_writer.writerow(row)
                csv_file.flush()

        # ── Vis checkpoint ────────────────────────────────────────────────────
        if step % args.vis_every == 0:
            with torch.no_grad():
                save_vis_grid(step, args.out,
                              pred_rgbs.detach(), pred_masks.detach(),
                              gt_rgbs, gt_masks, stage=1,
                              smplx_verts_world=smplx_verts if mesh_ok else None,
                              smplx_faces=smplx_faces if mesh_ok else None,
                              Ks=batch['Ks'][0],
                              viewmats=batch['viewmats'][0])
                save_loss_curve(log_rows, args.out, title=f'Stage 1 overfit — {args.out}')

    csv_file.close()

    # ── Final ─────────────────────────────────────────────────────────────────
    with torch.no_grad():
        out_f      = model(batch)
        pred_rgbs  = out_f['rendered'][:, :, 0]
        pred_masks = out_f['rendered_mask'][:, :, 0]
        final_psnr = fg_psnr(pred_rgbs[:, 0], gt_rgb, gt_mask)

    save_vis_grid(args.steps, args.out,
                  pred_rgbs, pred_masks,
                  batch['images'][:, :, 0], batch['masks'][:, :, 0], stage=1,
                  smplx_verts_world=smplx_verts if mesh_ok else None,
                  smplx_faces=smplx_faces if mesh_ok else None,
                  Ks=batch['Ks'][0],
                  viewmats=batch['viewmats'][0])
    save_loss_curve(log_rows, args.out, title=f'Stage 1 overfit — {args.out}')

    print(f"\n{'='*60}")
    print(f"Stage 1 overfit result: {final_psnr:.2f} dB fg-PSNR")
    print(f"Stage 0 ceiling:        21.00 dB")
    print(f"{'='*60}")
    print(f"Saved to {args.out}/vis/")


if __name__ == '__main__':
    main()
