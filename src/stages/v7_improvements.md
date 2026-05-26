# D-LHM v7: Persistent + Adaptive Residual Gaussian Representation

## Problem (from v6)

v6 (like all prior versions) uses a **fully fixed UV-topology** Gaussian representation:

- N_gs ≈ 7,800 (UV=256) or ~31,000 (UV=512), determined by SMPL-X UV valid mask
- No mechanism to add, remove, or reallocate Gaussians
- Low-opacity "dead" Gaussians still consume memory, compute, and gradients
- UV area ≠ 3D detail density: torso gets large UV area, face/hands get little
- Train-val gap ~8 dB suggests the model memorizes but can't generalize

The representation behaves more like a **UV-aligned neural primitive field** than an adaptive Gaussian representation.

## Solution: Persistent + Adaptive Residual Gaussians

Following `direction.md`, v7 adds a **Residual Gaussian Refinement Head** on top of the persistent UV Gaussians. The persistent Gaussians provide stable canonical structure; residual Gaussians provide adaptive local detail.

### Design Principles

1. **Do NOT destroy UV correspondence** — persistent Gaussians stay exactly as before
2. **Add, don't replace** — residuals are concatenated, not substituted
3. **Adaptive allocation via learned queries** — each residual query learns WHERE to place itself
4. **No gradient-based densification** — feed-forward, one-shot prediction (stable for dynamic avatars)

### Architecture

```
Encoder → UV Aggregation → Temporal → Gaussian Decoder (persistent)
                                            ↓
                              ResidualGaussianHead (adaptive)
                              ├─ N_res learned queries (2048)
                              ├─ Cross-attention to UV feature map
                              ├─ Predict UV coords + Gaussian params
                              └─ Bilinear LUT lookup (position + LBS weights)
                                            ↓
                              Merge persistent (+) residual
                                            ↓
                              Deformation → Render
```

### Key Components

#### 1. ResidualGaussianHead (`residual_head.py`)

- **N_res learned queries** (default 2048, ~26% of persistent set)
- Each query **cross-attends** to the flattened UV feature map to find under-represented regions
- **Self-attention** between queries prevents clustering
- Output heads decode per-query: UV coords, offset, scale, rotation, opacity, SH, semantic, confidence

Position via **UV LUT lookup**: predicted UV coordinates → bilinear sample of:
- `uv_xyz_lut` → canonical 3D position
- `uv_normal_lut` → normal direction (for offset)
- `full_weight_map` (H, W, 55) → LBS skinning weights

This keeps positional semantics consistent with SMPL-X while allowing non-uniform density.

#### 2. LBS Weight Integration

Residual Gaussians need LBS weights for deformation. A **full skinning weight map** (H, W, 55) is prebuilt from SMPL-X template vertices and stored as a buffer. At each predicted UV coordinate, weights are bilinearly interpolated. This is cached — computed once, used for all frames.

#### 3. Merging (`_merge_gaussians`)

Persistent and residual `GaussianParams` are concatenated along the N_gs dimension. Residuals default to:
- `rigidity_score = 0` (fully flexible — can move freely)
- `confidence` in [0,1] for inference-time pruning

#### 4. Regularization

| Loss | Weight | Purpose |
|------|--------|---------|
| `residual_sparsity` | 0.001 | L1 on confidence scores — discourages unnecessary residuals |

### File Changes

| File | Status | Description |
|------|--------|-------------|
| `src/models/residual_head.py` | **NEW** | ResidualGaussianHead + ResidualDecoderLayer |
| `src/models/d_lhm_v7.py` | **NEW** | DLHMv7 model (based on v6 + residual head) |
| `src/tests/test_stage3_multiseq_v7.py` | **NEW** | v7 test script (based on v6 + residual CLI args) |
| `src/utils/smplx_utils.py` | MODIFIED | Added `build_full_weight_map()` for full (H,W,J) weight map |
| `src/configs/d_lhm_debug.yaml` | MODIFIED | Added `model.residual` config section |

### Usage

```bash
# Full v7 pretrain (with residuals, 2048)
python DLHM/src/tests/test_stage3_multiseq_v7.py \
    --steps 3000 --uv 256 --feat 256 --base_ch 64 --image_size 256 \
    --depth_weight 0.1 --normal_weight 0.05 \
    --num_residual 2048 --residual_sparsity_weight 0.001 \
    --gpu 2 --out DLHM/results/stage3/v7_pretrain

# Fallback to v6 behaviour (no residuals)
python DLHM/src/tests/test_stage3_multiseq_v7.py \
    --steps 3000 --uv 256 --feat 256 \
    --no_residual \
    --gpu 2 --out DLHM/results/stage3/v7_nors
```

### Parameter Count

At UV=256, feat=256, base_ch=64:
- Persistent model: ~19.5M (same as v6)
- Residual head: ~2.1M (6.5M with 4 decoder layers + output heads)
- Total: ~21.6M

### Expected Improvements

1. **Better detail in high-frequency regions** (face, hands, clothing folds)
2. **Reduced train-val gap** — adaptive allocation improves generalisation
3. **Lower dead-Gaussian waste** — residuals only activate where needed
4. **Inference-time pruning** — residuals with confidence < threshold can be removed

### Compatibility

- `--no_residual` flag falls back to pure v6 behaviour
- Same dataset, same config format, same rendering pipeline
- Checkpoints from v6 CANNOT be loaded directly (different state dict keys)
