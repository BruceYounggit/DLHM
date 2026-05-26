"""
Quick 1000-step overfit on a single frame+view to verify convergence.

Expected: PSNR should increase from ~10dB to >20dB in 1000 steps with
learnable UV feature.

Usage:
    cd src && conda run -n diffuman4d python tests/test_overfit_1000.py
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from src.models.d_lhm import DLHM, _compute_psnr
from src.data.debug_dataset import DebugSingleSequenceDataset
from torch.utils.data import DataLoader


CFG_PATH  = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT = '/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09'
DEVICE    = 'cuda' if torch.cuda.is_available() else 'cpu'
N_STEPS   = 1000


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


def main():
    cfg = OmegaConf.load(CFG_PATH)
    # Stage 0: single frame, single view, small image for speed
    cfg.debug.image_size     = 256
    cfg.debug.num_frames     = 1
    cfg.debug.num_views      = 1
    cfg.model.uv_resolution  = 128
    cfg.training.learning_rate = 5e-4

    ds = DebugSingleSequenceDataset(
        data_root=DATA_ROOT,
        num_frames=1, num_views=1, image_size=256,
    )
    # Fix to a single item (item 0 = camera 00, frame 0)
    item = ds[0]
    batch = collate_fn([item])
    batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor)
               else {kk: vv.to(DEVICE) for kk, vv in v.items()} if isinstance(v, dict)
               else v
             for k, v in batch.items()}

    model = DLHM(cfg).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate)

    print(f"Starting {N_STEPS}-step overfit on 1 frame, 1 view, 256px…")
    t0 = time.time()

    for step in range(N_STEPS + 1):
        optimizer.zero_grad()
        out = model(batch)
        gt = batch['images']
        mk = batch['masks']
        losses = model._compute_losses(out, gt, mk)
        loss = sum(
            float(getattr(model.loss_weights, k, 1.0)) * v
            for k, v in losses.items()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 100 == 0:
            with torch.no_grad():
                psnr = _compute_psnr(out['rendered'], gt)
            elapsed = time.time() - t0
            print(f"  Step {step:4d} | loss={loss.item():.4f} | "
                  f"psnr={psnr.item():.2f}dB | {elapsed:.0f}s")

    # Final PSNR
    with torch.no_grad():
        out = model(batch)
        final_psnr = _compute_psnr(out['rendered'], batch['images'])
    print(f"\nFinal PSNR after {N_STEPS} steps: {final_psnr.item():.2f} dB")
    if final_psnr.item() > 20.0:
        print("✓ PSNR > 20dB — pipeline converges correctly")
    else:
        print("✗ PSNR < 20dB — check pipeline")


if __name__ == '__main__':
    main()
