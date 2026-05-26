"""
Evaluation entrypoint for D-LHM.

Usage:
    python -m src.engine.eval --config configs/d_lhm_debug.yaml --ckpt <path>
"""

from __future__ import annotations
import argparse

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from ..models.d_lhm import DLHM
from ..data.debug_dataset import DebugSingleSequenceDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/d_lhm_debug.yaml')
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--output_dir', default='outputs/eval')
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    model = DLHM.load_from_checkpoint(args.ckpt, cfg=cfg)
    model.eval()

    ds = DebugSingleSequenceDataset(
        data_root=cfg.data.processed_train_dataroot,
        num_frames=cfg.debug.num_frames,
        num_views=cfg.debug.num_views,
        image_size=cfg.debug.image_size,
        split='val',
    )
    dl = DataLoader(ds, batch_size=1, shuffle=False)

    psnrs = []
    with torch.no_grad():
        for batch in dl:
            batch = {k: v.cuda() if isinstance(v, torch.Tensor) else
                       {kk: vv.cuda() for kk, vv in v.items()}
                       if isinstance(v, dict) else v
                     for k, v in batch.items()}
            out = model(batch)
            psnr = DLHM._compute_psnr(out['rendered'], batch['images'])
            psnrs.append(psnr.item())

    print(f"Mean PSNR: {sum(psnrs)/len(psnrs):.2f} dB")


if __name__ == '__main__':
    main()
