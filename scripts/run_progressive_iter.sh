#!/bin/bash
# Progressive iteration runner for Stage 2 improvements (5000 steps total).
set -e

GPU=${GPU:-1}
STEPS=${STEPS:-1000}
BASE_DIR="/mnt/d/yunfei/LHM/GDHM/results/stage2"
PYTHON="/root/miniconda3/envs/diffuman4d/bin/python"
SCRIPT="GDHM/src/tests/test_stage2_mvhpp.py"
COMMON="--steps $STEPS --num_frames 8 --num_views 4 --uv 256 --feat 256 --base_ch 32 --gpu $GPU --cache_chunk 8 --vis_every 200"

cd /mnt/d/yunfei/LHM

run_version() {
    local name="$1"; shift
    local dir="${BASE_DIR}/${name}"
    mkdir -p "${dir}/vis"
    echo ""
    echo ">>> ${name}  Output: ${dir}"
    $PYTHON $SCRIPT --out "${dir}" $COMMON "$@" 2>&1 | tee "${dir}/train.log"
    local best=$(tail -n +2 "${dir}/psnr_curve.csv" | sort -t',' -k3 -rn | head -1 | cut -d',' -f3)
    local final=$(tail -1 "${dir}/psnr_curve.csv" | cut -d',' -f3)
    echo "[${name}] Done. Best=${best}dB  Final=${final}dB"
}

# v3: Stronger Deformation (1000 steps, from scratch)
V3_DIR="${BASE_DIR}/v3_deform"
mkdir -p "${V3_DIR}/vis"
cat > "${V3_DIR}/README.md" << 'EOF'
# v3_deform — Stronger Deformation
**Date**: 2026-05-17 | **Predecessor**: v2_gpu_lbs
## Changes
- DynamicDeformNet: 5→7 layers with gradual bottleneck (256→128→64→32)
- max_offset_cm: 2.0→5.0 (more deformation range)
- velocity weight: 0.05→0.1, accel weight: 0.02→0.04
- Temporal: avg_pool (baseline)
## Config: T=8, V=4, UV=256, 1000 steps
EOF

run_version v3_deform \
  --deform_hidden 256 --deform_layers 7 --max_offset_cm 5.0 \
  --vel_weight 0.1 --accel_weight 0.04

# v4: TemporalConv3D (1000 steps, builds on v3 best)
V3_BEST="${V3_DIR}/model_best.pt"
V4_DIR="${BASE_DIR}/v4_temporal"
mkdir -p "${V4_DIR}/vis"
cat > "${V4_DIR}/README.md" << 'EOF'
# v4_temporal — TemporalConv3D
**Date**: 2026-05-17 | **Predecessor**: v3_deform
## Changes
- Temporal fusion: avg_pool → temporal_conv3d (learnable 3-layer temporal kernels)
- spatiotemporal_attention skipped (65536 UV seqs too large for CUDA attention)
- Builds on v3_deform's stronger deformation MLP
## Config: T=8, V=4, UV=256, 1000 steps
EOF

run_version v4_temporal \
  --load_ckpt "${V3_BEST}" \
  --temporal_type temporal_conv3d \
  --deform_hidden 256 --deform_layers 7 --max_offset_cm 5.0 \
  --vel_weight 0.1 --accel_weight 0.04

# v5: LPIPS Perceptual Loss (1000 steps, builds on v4 best)
V4_BEST="${V4_DIR}/model_best.pt"
V5_DIR="${BASE_DIR}/v5_perceptual"
mkdir -p "${V5_DIR}/vis"
cat > "${V5_DIR}/README.md" << 'EOF'
# v5_perceptual — LPIPS Perceptual Loss
**Date**: 2026-05-17 | **Predecessor**: v4_temporal
## Changes
- Add LPIPS (AlexNet) perceptual loss with weight 0.5
- Augments L1+SSIM with learned perceptual metric
- Builds on v4_temporal's temporal_conv3d
## Config: T=8, V=4, UV=256, 1000 steps
EOF

run_version v5_perceptual \
  --load_ckpt "${V4_BEST}" \
  --temporal_type temporal_conv3d \
  --deform_hidden 256 --deform_layers 7 --max_offset_cm 5.0 \
  --vel_weight 0.1 --accel_weight 0.04 \
  --lpips_weight 0.5

# v6: Rigidity Entropy Regularization (1000 steps, builds on v5 best)
V5_BEST="${V5_DIR}/model_best.pt"
V6_DIR="${BASE_DIR}/v6_rigidity"
mkdir -p "${V6_DIR}/vis"
cat > "${V6_DIR}/README.md" << 'EOF'
# v6_rigidity — Rigidity Entropy Regularization
**Date**: 2026-05-17 | **Predecessor**: v5_perceptual
## Changes
- Add rigidity entropy regularization (weight=0.01)
  H(r) = -[r·log(r) + (1-r)·log(1-r)]
  Pushes rigidity toward 0 (cloth) or 1 (body) extremes
- Builds on v5_perceptual's LPIPS supervision
## Config: T=8, V=4, UV=256, 1000 steps
EOF

run_version v6_rigidity \
  --load_ckpt "${V5_BEST}" \
  --temporal_type temporal_conv3d \
  --deform_hidden 256 --deform_layers 7 --max_offset_cm 5.0 \
  --vel_weight 0.1 --accel_weight 0.04 \
  --lpips_weight 0.5 \
  --rigidity_entropy_weight 0.01

# v7: Extended Fine-tuning (1000 steps, builds on v6 best)
V6_BEST="${V6_DIR}/model_best.pt"
V7_DIR="${BASE_DIR}/v7_longer"
mkdir -p "${V7_DIR}/vis"
cat > "${V7_DIR}/README.md" << 'EOF'
# v7_longer — Extended Fine-tuning (All Improvements)
**Date**: 2026-05-17 | **Predecessor**: v6_rigidity
## Changes
- Extended training: another 1000 steps with all improvements combined
- Lower lr (5e-4→1e-4) for fine-tuning phase
- Stronger deformation + temporal_conv3d + LPIPS + rigidity entropy
## Config: T=8, V=4, UV=256, 1000 steps
EOF

run_version v7_longer \
  --load_ckpt "${V6_BEST}" \
  --temporal_type temporal_conv3d \
  --deform_hidden 256 --deform_layers 7 --max_offset_cm 5.0 \
  --vel_weight 0.1 --accel_weight 0.04 \
  --lpips_weight 0.5 \
  --rigidity_entropy_weight 0.01 \
  --lr 1e-4

echo ""
echo "============================================"
echo "All iterations complete (5000 steps total)!"
echo "============================================"
for d in v3_deform v4_temporal v5_perceptual v6_rigidity v7_longer; do
    csv="${BASE_DIR}/${d}/psnr_curve.csv"
    if [ -f "$csv" ]; then
        best=$(tail -n +2 "$csv" | sort -t',' -k3 -rn | head -1 | cut -d',' -f1,3 --output-delimiter=': step=')
        echo "  ${d}: best=${best}dB"
    else
        echo "  ${d}: FAILED"
    fi
done
echo "============================================"
