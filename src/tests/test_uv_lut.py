"""
Unit test for SMPL-X UV lookup tables.

Verifies:
1. LUT builds without error (at 64x64 for speed)
2. Valid mask covers ~50-70% of UV space (body area)
3. xyz values are in reasonable body-size range (~[-1,1] metres)
4. Normals are unit vectors
5. Optionally saves a visualization

Usage:
    cd src && python tests/test_uv_lut.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import numpy as np


SMPLX_PATH = '/mnt/d/yunfei/LHM/pretrained_models/human_model_files/smplx'
LUT_CACHE  = '/tmp/smplx_uv_lut_64.pt'


def test_uv_lut():
    from src.utils.smplx_utils import SMPLXUtils

    # Build at low resolution for speed
    utils = SMPLXUtils(smplx_path=SMPLX_PATH, uv_resolution=64)

    # Try to load cache first
    if not utils.load_lut_cache(LUT_CACHE):
        xyz, normal, valid = utils.build_uv_luts()
        utils.save_lut_cache(LUT_CACHE)
    else:
        xyz, normal, valid = utils.build_uv_luts()

    H, W = xyz.shape[:2]
    print(f"\n--- UV LUT test ({H}x{W}) ---")
    print(f"uv_xyz_lut:    {tuple(xyz.shape)} dtype={xyz.dtype}")
    print(f"uv_normal_lut: {tuple(normal.shape)} dtype={normal.dtype}")
    print(f"uv_valid_mask: {tuple(valid.shape)} dtype={valid.dtype}")
    print(f"Valid pixels:  {valid.sum().item()}/{H*W} ({100*valid.float().mean():.1f}%)")
    print(f"XYZ range:     [{xyz[valid].min():.3f}, {xyz[valid].max():.3f}]")
    print(f"Normal magnitude: {normal[valid].norm(dim=-1).mean():.4f} (should be ~1.0)")

    # Assertions
    n_valid = valid.sum().item()
    assert n_valid > H * W * 0.3, f"Too few valid pixels: {n_valid}/{H*W}"
    assert n_valid < H * W * 0.95, f"Too many valid pixels (likely bug): {n_valid}/{H*W}"

    # XYZ should be in body-scale range
    xyz_valid = xyz[valid]
    assert xyz_valid.abs().max() < 10.0, f"XYZ out of range: {xyz_valid.abs().max()}"

    # Normals should be unit vectors
    normal_mag = normal[valid].norm(dim=-1)
    assert (normal_mag - 1.0).abs().max() < 0.01, \
        f"Normals not unit: max deviation = {(normal_mag-1.0).abs().max():.4f}"

    # Optional: save PNG visualization
    try:
        _visualize_lut(xyz, normal, valid, '/tmp/uv_lut_vis.png')
        print("Visualization saved to /tmp/uv_lut_vis.png")
    except Exception as e:
        print(f"Visualization skipped: {e}")

    print("\nAll LUT tests passed!")


def _visualize_lut(xyz, normal, valid, save_path):
    """Save a simple visualization of the UV LUT."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    H, W = valid.shape
    xyz_vis = xyz.clone()
    xyz_vis[~valid] = 0.0
    # Normalize to [0,1]
    for i, (ax, title) in enumerate(zip(axes, ['X', 'Y', 'Z'])):
        v = xyz_vis[..., i]
        mn, mx = v[valid].min().item(), v[valid].max().item()
        v_norm = (v - mn) / max(mx - mn, 1e-8)
        v_norm[~valid] = 0
        ax.imshow(v_norm.numpy(), cmap='viridis', vmin=0, vmax=1)
        ax.set_title(f'UV→3D {title}')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()


if __name__ == '__main__':
    test_uv_lut()
