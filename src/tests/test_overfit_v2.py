"""
Improved 1000-step overfit test using keypoint-estimated SMPL-X params.

Changes vs test_overfit_1000.py:
  - Uses updated DebugSingleSequenceDataset (loads estimated transl from poses_3d)
  - global_orient = [π,0,0], transl ≈ hip midpoint from 3D keypoints
  - Logs all loss components separately
  - Saves rendered image at final step for visual inspection

Expected: PSNR > 20dB at step 1000 with proper body placement.

Usage:
    cd /mnt/d/yunfei/LHM
    conda run -n diffuman4d python DLHM/src/tests/test_overfit_v2.py
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import torch
import torch.nn.functional as F
import torchvision.utils as vutils
from omegaconf import OmegaConf
from src.models.d_lhm import DLHM, _compute_psnr
from src.data.debug_dataset import DebugSingleSequenceDataset
from torch.utils.data import DataLoader


CFG_PATH   = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT  = '/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09'
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
N_STEPS    = 1000
VIS_EVERY  = 100   # save GT | rendered comparison every N steps
VIS_DIR    = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'results', 'overfit_v2')


def collate_fn(batch):
    keys = batch[0].keys()
    result = {}
    for k in keys:
        if isinstance(batch[0][k], dict):
            result[k] = {kk: torch.stack([b[k][kk] for b in batch]) for kk in batch[0][k]}
        elif isinstance(batch[0][k], torch.Tensor):
            result[k] = torch.stack([b[k] for b in batch])
        else:
            result[k] = [b[k] for b in batch]
    return result


def move_batch(batch, device):
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        elif isinstance(v, dict):
            out[k] = {kk: vv.to(device) if isinstance(vv, torch.Tensor) else vv
                      for kk, vv in v.items()}
        else:
            out[k] = v
    return out


def main():
    cfg = OmegaConf.load(CFG_PATH)
    cfg.debug.image_size     = 256
    cfg.debug.num_frames     = 1
    cfg.debug.num_views      = 1
    cfg.model.uv_resolution  = 128
    cfg.training.learning_rate = 5e-4

    ds = DebugSingleSequenceDataset(
        data_root=DATA_ROOT,
        num_frames=1, num_views=1, image_size=256,
    )

    item = ds[0]
    batch = collate_fn([item])
    batch = move_batch(batch, DEVICE)

    # Show what SMPL-X params we're using
    sp = batch['smplx_params']
    print(f"global_orient: {sp['global_orient'][0, 0].tolist()}")
    print(f"transl:        {sp['transl'][0, 0].tolist()}")
    print(f"body_pose max: {sp['body_pose'].abs().max().item():.4f}")

    model = DLHM(cfg).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate)

    os.makedirs(VIS_DIR, exist_ok=True)
    print(f"\nStarting {N_STEPS}-step overfit (256px, 1 frame, 1 view)…")
    print(f"Visualisations saved to {VIS_DIR}/ every {VIS_EVERY} steps")
    t0 = time.time()

    gt = batch['images']
    mk = batch['masks']

    for step in range(N_STEPS + 1):
        optimizer.zero_grad()
        out = model(batch)
        losses = model._compute_losses(out, gt, mk)
        loss = sum(
            float(getattr(model.loss_weights, k, 1.0)) * v
            for k, v in losses.items()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % VIS_EVERY == 0:
            with torch.no_grad():
                gt_comp = gt * mk + (1.0 - mk)   # white-composite GT
                # rendered uses black bg: composite onto white before PSNR
                pred_comp = out['rendered'] + (1.0 - out['rendered_mask'])
                psnr = _compute_psnr(pred_comp.clamp(0, 1), gt_comp)
                alpha_max = out['rendered_mask'].max().item()
                render_range = f"[{out['rendered'].min():.3f},{out['rendered'].max():.3f}]"

                # Save GT-composite | white-composited render | alpha side-by-side
                pred_c   = (out['rendered'][0, 0, 0] + (1.0 - out['rendered_mask'][0, 0, 0])).clamp(0, 1)
                rendered = pred_c                                      # (3,H,W)
                gt_img   = (gt[0, 0, 0] * mk[0, 0, 0] + (1.0 - mk[0, 0, 0])).clamp(0, 1)
                alpha    = out['rendered_mask'][0, 0, 0].expand(3, -1, -1)  # (3,H,W)
                grid = torch.stack([gt_img, rendered, alpha], dim=0)  # (3,3,H,W)
                vutils.save_image(
                    grid,
                    os.path.join(VIS_DIR, f'step_{step:04d}.png'),
                    nrow=3, padding=4, pad_value=0.5,
                )

            elapsed = time.time() - t0
            loss_str = " ".join(f"{k}={v.item():.4f}" for k, v in losses.items())
            print(f"  Step {step:4d} | loss={loss.item():.4f} | psnr={psnr.item():.2f}dB"
                  f" | rgb={render_range} | α_max={alpha_max:.3f} | {elapsed:.0f}s")
            print(f"    {loss_str}")

    # Save rendered vs GT for visual inspection
    with torch.no_grad():
        out = model(batch)
        gt_comp = batch['images'] * batch['masks'] + (1.0 - batch['masks'])
        pred_comp = (out['rendered'] + (1.0 - out['rendered_mask'])).clamp(0, 1)
        final_psnr = _compute_psnr(pred_comp, gt_comp)

    try:
        rendered = out['rendered'][0, 0, 0].clamp(0, 1)    # (3, H, W)
        gt_img   = gt_comp[0, 0, 0].clamp(0, 1)            # (3, H, W)
        alpha    = out['rendered_mask'][0, 0, 0].expand(3, -1, -1)
        comparison = torch.stack([gt_img, rendered, alpha], dim=0)
        final_path = os.path.join(VIS_DIR, 'final_comparison.png')
        vutils.save_image(comparison, final_path, nrow=3)
        print(f"\nSaved GT | rendered | alpha to {final_path}")
    except Exception as e:
        print(f"[WARN] Could not save image: {e}")

    print(f"\nFinal PSNR after {N_STEPS} steps: {final_psnr.item():.2f} dB")
    if final_psnr.item() > 20.0:
        print("✓ PSNR > 20dB — pipeline converges correctly")
    else:
        print("✗ PSNR < 20dB — needs further debugging")


if __name__ == '__main__':
    main()
