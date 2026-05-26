"""
Smoke test for Stage 1: UV back-projection encoder.

Verifies:
  1. UVBackProjEncoder instantiates without errors
  2. Forward pass produces F_uv of correct shape (B, D, H_uv, W_uv)
  3. DLHM model instantiates with stage=1 (encoder wired in)
  4. Full forward pass (encoder → UNet decoder → LBS → render) completes
  5. Backward pass succeeds, gradients flow through the encoder

Usage:
    cd /mnt/d/yunfei/LHM
    conda run -n diffuman4d python DLHM/src/tests/test_encoder_smoke.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

DEVICE  = 'cuda' if torch.cuda.is_available() else 'cpu'
CFG_PATH = os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml')
DATA_ROOT = '/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09'


# ──────────────────────────────────────────────────────────────────────────────
# Test 1: UVBackProjEncoder standalone
# ──────────────────────────────────────────────────────────────────────────────
def test_encoder_standalone():
    from src.models.uv_backproj_encoder import UVBackProjEncoder
    print("[Test 1] UVBackProjEncoder standalone …")

    B, V, H, W = 1, 1, 256, 256
    N_gs = 500
    D    = 64          # small for speed
    H_uv = W_uv = 32

    enc = UVBackProjEncoder(feature_dim=D, freeze_backbone=False).to(DEVICE)

    images     = torch.rand(B, V, 3, H, W, device=DEVICE)
    posed_uvxyz = torch.randn(B, N_gs, 3, device=DEVICE)
    K          = torch.tensor([[[[500., 0., 128.], [0., 500., 128.], [0., 0., 1.]]]], device=DEVICE).expand(B, V, -1, -1)
    w2c        = torch.eye(4, device=DEVICE).unsqueeze(0).unsqueeze(0).expand(B, V, -1, -1)
    # Simple UV valid mask: just first N_gs pixels
    uv_valid   = torch.zeros(H_uv, W_uv, dtype=torch.bool, device=DEVICE)
    xs = torch.arange(N_gs) % W_uv
    ys = torch.arange(N_gs) // W_uv
    uv_valid[ys, xs] = True

    F_uv = enc(images, posed_uvxyz, K, w2c, uv_valid, H_uv)
    assert F_uv.shape == (B, D, H_uv, W_uv), f"Shape mismatch: {F_uv.shape}"
    print(f"  ✓ F_uv shape: {tuple(F_uv.shape)}")

    # Backward
    F_uv.sum().backward()
    print("  ✓ Backward succeeded")
    print("[Test 1] PASSED\n")


# ──────────────────────────────────────────────────────────────────────────────
# Test 2: Full DLHM model with stage=1
# ──────────────────────────────────────────────────────────────────────────────
def test_dlhm_stage1_full():
    from src.models.d_lhm import DLHM
    from src.data.debug_dataset import DebugSingleSequenceDataset
    print("[Test 2] DLHM stage=1 full forward + backward …")

    cfg = OmegaConf.load(CFG_PATH)
    cfg.debug.image_size     = 256
    cfg.debug.num_frames     = 1
    cfg.debug.num_views      = 1
    cfg.model.uv_resolution  = 128
    cfg.training.stage       = 1      # ← encoder active
    cfg.training.learning_rate = 5e-4
    # Use small feature_dim so the UNet fits in memory
    cfg.model.feature_dim    = 256
    cfg.model.decoder.base_channels = 16

    ds = DebugSingleSequenceDataset(
        data_root=DATA_ROOT, num_frames=1, num_views=1, image_size=256,
    )
    item = ds[0]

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

    batch = collate_fn([item])

    def move(b, dev):
        out = {}
        for k, v in b.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(dev)
            elif isinstance(v, dict):
                out[k] = {kk: vv.to(dev) if isinstance(vv, torch.Tensor) else vv for kk, vv in v.items()}
            else:
                out[k] = v
        return out

    batch = move(batch, DEVICE)

    model = DLHM(cfg).to(DEVICE)
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    out = model(batch)
    assert 'rendered' in out
    assert out['rendered'].shape[-2:] == (256, 256)
    print(f"  ✓ rendered shape: {tuple(out['rendered'].shape)}")

    # Loss + backward
    gt = batch['images']
    mk = batch['masks']
    losses = model._compute_losses(out, gt, mk)
    total  = sum(float(getattr(model.loss_weights, k, 1.0)) * v for k, v in losses.items())
    total.backward()
    print(f"  ✓ loss={total.item():.4f}  Backward succeeded")
    print("[Test 2] PASSED\n")


if __name__ == '__main__':
    test_encoder_standalone()
    test_dlhm_stage1_full()
    print("All smoke tests PASSED.")
