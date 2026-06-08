#!/bin/bash
# Continuation: v5 (LPIPS) → v6 (rigidity entropy) → v7 (fine-tune)
set -e
cd /mnt/d/yunfei/LHM
BASE="/mnt/d/yunfei/LHM/GDHM/results/stage2"
PY="/root/miniconda3/envs/diffuman4d/bin/python"
SC="GDHM/src/tests/test_stage2_mvhpp.py"
CM="--steps 1000 --num_frames 8 --num_views 4 --uv 256 --feat 256 --base_ch 32 --gpu 1 --cache_chunk 8 --vis_every 200"
DF="--temporal_type temporal_conv3d --deform_hidden 256 --deform_layers 7 --max_offset_cm 5.0 --vel_weight 0.1 --accel_weight 0.04"

# v5
echo ">>> v5_perceptual"
mkdir -p "${BASE}/v5_perceptual/vis"
cat > "${BASE}/v5_perceptual/README.md" << 'READMEEOF'
# v5_perceptual — LPIPS Perceptual Loss
**Date**: 2026-05-17 | **Predecessor**: v4_temporal
## Changes
- Add LPIPS (AlexNet) perceptual loss with weight 0.5
- Builds on v4_temporal's temporal_conv3d
## Config: T=8, V=4, UV=256, 1000 steps
READMEEOF
$PY $SC --out "${BASE}/v5_perceptual" --load_ckpt "${BASE}/v4_temporal/model_best.pt" --lpips_weight 0.5 $DF $CM 2>&1 | tee "${BASE}/v5_perceptual/train.log"
echo "[v5] Done"

# v6
echo ">>> v6_rigidity"
mkdir -p "${BASE}/v6_rigidity/vis"
cat > "${BASE}/v6_rigidity/README.md" << 'READMEEOF'
# v6_rigidity — Rigidity Entropy Regularization
**Date**: 2026-05-17 | **Predecessor**: v5_perceptual
## Changes
- Add rigidity entropy regularization (weight=0.01)
  H(r) = -[r·log(r) + (1-r)·log(1-r)]
- Builds on v5_perceptual's LPIPS supervision
## Config: T=8, V=4, UV=256, 1000 steps
READMEEOF
$PY $SC --out "${BASE}/v6_rigidity" --load_ckpt "${BASE}/v5_perceptual/model_best.pt" --lpips_weight 0.5 --rigidity_entropy_weight 0.01 $DF $CM 2>&1 | tee "${BASE}/v6_rigidity/train.log"
echo "[v6] Done"

# v7
echo ">>> v7_longer"
mkdir -p "${BASE}/v7_longer/vis"
cat > "${BASE}/v7_longer/README.md" << 'READMEEOF'
# v7_longer — Extended Fine-tuning (All Improvements)
**Date**: 2026-05-17 | **Predecessor**: v6_rigidity
## Changes
- Extended training: another 1000 steps with all improvements combined
- Lower lr (5e-4→1e-4) for fine-tuning phase
## Config: T=8, V=4, UV=256, 1000 steps
READMEEOF
$PY $SC --out "${BASE}/v7_longer" --load_ckpt "${BASE}/v6_rigidity/model_best.pt" --lpips_weight 0.5 --rigidity_entropy_weight 0.01 --lr 1e-4 $DF $CM 2>&1 | tee "${BASE}/v7_longer/train.log"
echo "[v7] Done"

echo "=== v5→v6→v7 complete! ==="
for d in v3_deform v4_temporal v5_perceptual v6_rigidity v7_longer; do
    csv="${BASE}/${d}/psnr_curve.csv"
    if [ -f "$csv" ]; then
        best=$(tail -n +2 "$csv" | sort -t',' -k3 -rn | head -1 | cut -d',' -f1,3 --output-delimiter=': step=')
        echo "  ${d}: ${best}dB"
    else
        echo "  ${d}: FAILED"
    fi
done
