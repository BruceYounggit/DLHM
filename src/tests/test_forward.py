"""
Test the minimal trainable pipeline: learnable UV → Gaussian decoder → render → loss.

Usage:
    cd src && python tests/test_forward.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import torch
from omegaconf import OmegaConf
from src.models.d_lhm import DLHM
from src.data.debug_dataset import DebugSingleSequenceDataset
from torch.utils.data import DataLoader


CFG_PATH   = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT  = '/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09'
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'


def collate_fn(batch):
    """Custom collate to handle nested dict smplx_params."""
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


def test_forward():
    cfg = OmegaConf.load(CFG_PATH)
    # Use small image and 1 frame for speed
    cfg.debug.image_size = 128
    cfg.debug.num_frames = 2
    cfg.debug.num_views  = 1
    cfg.model.uv_resolution = 64   # small UV for fast test

    print("[1] Loading dataset…")
    ds = DebugSingleSequenceDataset(
        data_root=DATA_ROOT,
        num_frames=2, num_views=1, image_size=128,
    )
    dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)
    batch = next(iter(dl))
    batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor)
               else {kk: vv.to(DEVICE) for kk, vv in v.items()} if isinstance(v, dict)
               else v
             for k, v in batch.items()}

    print("[2] Building model…")
    model = DLHM(cfg).to(DEVICE)
    print(f"    Parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    print("[3] Forward pass…")
    out = model(batch)
    print(f"    rendered:      {tuple(out['rendered'].shape)}")
    print(f"    rendered_mask: {tuple(out['rendered_mask'].shape)}")
    means = out['canonical_gaussians'].means
    print(f"    Gaussians: {means.shape[1]} (per batch)")
    print(f"    Means range: [{means.min():.3f}, {means.max():.3f}]")

    print("[4] Loss computation…")
    gt = batch['images']
    mask = batch['masks']
    losses = model._compute_losses(out, gt, mask)
    for k, v in losses.items():
        print(f"    {k}: {v.item():.4f}")

    print("[5] Gradient check…")
    total = sum(v for v in losses.values())
    total.backward()
    grads = [(n, p.grad.detach()) for n, p in model.named_parameters() if p.grad is not None]
    print(f"    Parameters with gradients: {len(grads)}")
    max_grad = max(g.abs().max().item() for _, g in grads) if grads else 0.0
    print(f"    Max gradient: {max_grad:.6f}")

    assert len(grads) > 0, "No gradients computed!"
    assert not any(torch.isnan(g).any() for _, g in grads), "NaN gradients!"

    print("\nAll forward tests passed!")


if __name__ == '__main__':
    test_forward()
