# D-LHM Progress

## Stage 1: Single-Frame Overfit ✅ (2026-05-10)

Single-frame overfit on sequence `0012_09` frame 0. Stage 0 (direct optimization) baseline.

| Run | Config | PSNR | Notes |
|---|---|---|---|
| v1-v9 | Various | ~26-29 dB | Iterative improvements |
| **v10** | UV=256, feat=256, base_ch=32, lr=5e-4, 3000 steps | **30.3 dB** | Reference ceiling for single-frame |

**Architecture**: DINOv2 encoder → UV back-projection → UNet decoder → canonical Gaussians → LBS → rendering

## Stage 2: Multi-Frame Temporal Fusion ✅ (2026-05-12)

Multi-frame temporal fusion (Strategy A: avg-pool). T consecutive frames → encoder → avg-pool UV features → single canonical Gaussian → per-frame LBS → per-frame rendering → per-frame loss.

### Fixed 4-Frame Overfit

| Run | T | PSNR | SSIM | Notes |
|---|---|---|---|---|
| v1-v3 | 4 | ~26 dB | — | Iterative development |
| **v4** | 4 | **27.87 dB** | 0.9938 | Fixed frames 0-3, feature caching, SSIM loss |

Per-frame: t0=28.2, t1=28.3, t2=29.0, t3=26.0 dB. PSNR saturates ~3 dB below Stage 1 ceiling.

### Full-Sequence Sliding Window (2026-05-13)

| Run | T | Total frames | PSNR | SSIM | Notes |
|---|---|---|---|---|---|
| **v5** | 4 | **150** | **20.85 dB** | 0.9672 | Random window sampling, full feature cache |

v5 trains on random T=4 windows from all 150 frames. Each frame seen ~81× on average. PSNR is lower because the shared canonical must generalize across all poses (vs memorizing 4 specific frames).

## Key Implementation Details

- **Feature caching**: Encoder (DINOv2, frozen) output is constant. Pre-computed once for all frames using `_encoder_only` flag. Cache: ~9.6 GB CPU (150 frames × 256ch × 256×256 UV).
- **SSIM loss**: Pure PyTorch, 11×11 Gaussian kernel (σ=1.5), foreground-masked on white-bg composite. Weight: 0.1.
- **Loss**: `L = weighted_L1 (fg×10) + w_ssim × (1-SSIM) + 0.1 × L1_mask`
- **gsplat**: Requires float32 inputs. BF16 autocast used for encoder/decoder; rendering forced to float32.

## Results Directory

```
DLHM/results/
├── stage1/v10/       # 30.3 dB — Stage 1 single-frame reference
├── stage2/v4/        # 27.87 dB — Fixed 4-frame avg-pool overfit
└── stage2/v5/        # 20.85 dB — Full 150-frame sliding window
```

## Stage 1 Train/Val: Cross-Identity Generalization ❌ (2026-05-13)

Train on 0012_09 frame 0, evaluate on 0034_04 frame 0.

| Run | Train PSNR | Val PSNR | Gap | Val Masks | Notes |
|---|---|---|---|---|---|
| **v1** | 25.3 dB (step 1100) | 8.6 dB | 16.7 dB | Original (file) | Val PSNR *degraded* during training (10.6→8.6) |
| **v2** | 26.2 dB (step 900) | 6.0 dB | 20.3 dB | BiRefNet | Val PSNR flat (7.0→6.0), more honest metric |

**Root cause**: Stage 1 canonical Gaussian encodes body shape. LBS deforms for pose but can't morph between different betas (0012_09 vs 0034_04). The ~17-20 dB gap is architectural — not mask quality.

### Mask Quality Investigation

0034_04 original masks confirmed broken:
- Cam 36: **inverted mask** (bg > fg, contrast = -6.6)
- Cam 12: near-zero contrast (26 vs 106 for good cameras)
- Cam 00: acceptable (contrast = 106)

**BiRefNet integration** (`mask_source='birefnet'` in `debug_dataset.py`):
- Lazy-loaded BiRefNet pretrained model (Swin-B backbone)
- Per-(camera, frame) cache to avoid recomputation
- Produces consistent masks across all camera views
- Added `--val_mask_source` flag to test scripts

### Key Insight

Fixing masks doesn't close the generalization gap. Stage 1 needs:
1. **Identity-conditioned canonical** — feed betas to decoder for per-identity shape
2. **Multi-identity training** — train on multiple sequences for universal canonical
3. **Same-sequence val** — accept Stage 1 as per-identity and use same-sequence split

## Next Steps

1. **Strategy B/C**: Per-frame residual delta or attention-based temporal fusion to close the ~10 dB gap between sliding-window (20.85) and single-frame ceiling (30.3)
2. **Batched multi-view rendering**: Fix gsplat shape compatibility for multi-camera rendering
3. **Longer training**: v5 at 3000 steps gives ~81 views/frame; more steps could improve PSNR
4. **Larger window / different stride**: Test T=8 or sequential sliding with overlap
5. **Cross-identity architecture**: Identity-conditioned canonical or multi-identity training
