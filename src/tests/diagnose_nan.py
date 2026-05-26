"""
Diagnostic: verify all NaN fixes work.
Tests: identity 102729, window_start=18.
"""
import sys, os, random
import torch, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, '/mnt/d/yunfei/LHM')

from omegaconf import OmegaConf
from src.models.d_lhm_v8 import DLHMv8
from src.data.mvhumannetpp import MVHumanNetppDataset

DEVICE = 'cuda:0'
SEED = 42

cfg = OmegaConf.load(os.path.join(os.path.dirname(__file__), '..', 'configs', 'd_lhm_debug.yaml'))
cfg.training.stage = 1
cfg.model.uv_resolution = 256
cfg.model.feature_dim = 256
cfg.model.decoder.base_channels = 64
cfg.model.num_views = 4
cfg.model.num_frames = 8
cfg.model.temporal.enabled = True
cfg.model.temporal.type = 'temporal_conv3d'
cfg.model.deformation.enabled = True
cfg.model.deformation.max_offset_cm = 2.0
cfg.model.residual.enabled = True
cfg.model.residual.num_residual = 2048
cfg.model.residual.spatial_downsample = 4
cfg.model.decoder.max_offset_cm = 2.0
cfg.model.decoder.sh_degree = 3
cfg.debug.image_size = 512
cfg.debug.num_frames = 8
cfg.debug.num_views = 4
cfg.model.semantic_loss = None

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Loading model...")
model = DLHMv8(cfg).to(DEVICE)

print("Loading dataset (single identity: 102729)...")
ds = MVHumanNetppDataset(
    data_root='/mnt/d/Datasets/MVHumanNet++/train',
    split='train', image_size=512, num_frames=8, num_views=4,
    sequence_ids=['102729'],
)

sid = '102729'; win_start = 18
cam_idx = random.sample(range(16), 4)
cam_ids = [f'cam_{i:02d}' for i in cam_idx]
window = ds.get_specific_window(sid, win_start, 8, cam_ids)

batch = {
    'images': window['images'].unsqueeze(0).to(DEVICE),
    'masks': window['masks'].unsqueeze(0).to(DEVICE),
    'Ks': window['Ks'].unsqueeze(0).to(DEVICE),
    'viewmats': window['viewmats'].unsqueeze(0).to(DEVICE),
    'smplx_params': {k: v.unsqueeze(0).to(DEVICE) for k, v in window['smplx_params'].items()},
    'identity_idx': torch.tensor([0], dtype=torch.long).to(DEVICE),
}

model.zero_grad()

print("\n=== Forward pass ===")
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    out = model(batch)

# Scan outputs
print("\n--- Output scan ---")
all_clean = True
for name, tensor in out.items():
    if isinstance(tensor, torch.Tensor):
        ninf = torch.isinf(tensor).sum().item()
        nnan = torch.isnan(tensor).sum().item()
        status = "OK" if (ninf == 0 and nnan == 0) else f"BAD: inf={ninf} nan={nnan}"
        if ninf > 0 or nnan > 0:
            all_clean = False
        print(f"  [{status}] {name}: shape={tensor.shape}")

# Forward loss
pred = out['rendered']
loss = (pred - batch['images']).abs().mean()
print(f"\nForward loss: {loss.item():.6f}")

# Backward
print("Backward...")
torch.autograd.set_detect_anomaly(True)
try:
    loss.backward()
    print("Backward OK!")
except RuntimeError as e:
    print(f"[ANOMALY] {str(e)[:500]}")
torch.autograd.set_detect_anomaly(False)

# Gradient scan
nan_grads = []
for name, p in model.named_parameters():
    if p.grad is not None:
        if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
            nan_grads.append(name)
if nan_grads:
    print(f"\n[FAIL] {len(nan_grads)} params with NaN/Inf grads")
    for n in nan_grads[:5]:
        print(f"  {n}")
else:
    all_grads_ok = True
    print(f"\n[OK] All gradients clean")

if all_clean and not nan_grads:
    print("\n=== ALL CLEAN — Fix verified! ===")
else:
    print("\n=== STILL HAS ISSUES ===")

print("Done.")
