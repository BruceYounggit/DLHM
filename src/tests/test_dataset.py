"""
Test DebugSingleSequenceDataset: load one batch and print tensor shapes.

Usage:
    cd src && python tests/test_dataset.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
from torch.utils.data import DataLoader
from src.data.debug_dataset import DebugSingleSequenceDataset


DATA_ROOT = '/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09'


def test_dataset():
    ds = DebugSingleSequenceDataset(
        data_root=DATA_ROOT,
        num_frames=4,
        num_views=2,
        image_size=256,   # small for fast testing
        split='train',
    )
    print(f"Dataset length: {len(ds)}")

    item = ds[0]
    print("\n--- Batch tensor shapes ---")
    for k, v in item.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {tuple(v.shape)} {v.dtype}")
        elif isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"    {kk}: {tuple(vv.shape)} {vv.dtype}")
        else:
            print(f"  {k}: {v}")

    # Verify expected shapes
    assert item['images'].shape == (2, 4, 3, 256, 256), \
        f"Expected (2,4,3,256,256), got {item['images'].shape}"
    assert item['masks'].shape == (2, 4, 1, 256, 256)
    assert item['Ks'].shape == (2, 3, 3)
    assert item['viewmats'].shape == (2, 4, 4)

    print("\n--- DataLoader test (batch_size=1) ---")
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    batch = next(iter(dl))
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {tuple(v.shape)}")

    print("\nAll tests passed!")


if __name__ == '__main__':
    test_dataset()
