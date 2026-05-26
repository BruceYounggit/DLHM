#!/bin/bash
# v9 Multi-Stage: Pre-train (multi-seq, UV=256, base_ch=96)
#                 → Fine-tune (single-seq, UV=512, base_ch=96)
# No LPIPS — removed per user request.
set -e
cd /mnt/d/yunfei/LHM
BASE="/mnt/d/yunfei/LHM/DLHM/results/stage2"
PY="/root/miniconda3/envs/diffuman4d/bin/python"
SC="DLHM/src/tests/test_stage2_mvhpp.py"

STEPS_PT=${STEPS_PT:-2000}
STEPS_FT=${STEPS_FT:-1000}
GPU=${GPU:-1}

DF="--temporal_type temporal_conv3d --deform_hidden 256 --deform_layers 7 --max_offset_cm 5.0 --vel_weight 0.1 --accel_weight 0.04"
RE="--rigidity_entropy_weight 0.01"

echo "============================================"
echo "v9 Multi-Stage Pipeline"
echo "  Pretrain: UV=256 base_ch=96 (7 seqs)"
echo "  Finetune: UV=512 base_ch=96 (1 seq)"
echo "  No LPIPS"
echo "============================================"

# ── Phase 1: Pre-training on 7 sequences ──
echo ""
echo ">>> Phase 1: Pre-training (7 train seqs, ${STEPS_PT} steps)"
mkdir -p "${BASE}/v9_pretrain/vis"
$PY $SC --phase pretrain \
    --out "${BASE}/v9_pretrain" \
    --steps ${STEPS_PT} --num_frames 8 --num_views 4 \
    --uv 256 --feat 256 --base_ch 96 \
    --gpu ${GPU} --cache_chunk 8 --vis_every 200 --val_every 500 \
    --no-bf16 \
    $DF $RE \
    2>&1 | tee "${BASE}/v9_pretrain/train.log"
echo "[Phase 1] Pre-training done"

# ── Phase 2: Fine-tune on sequence 100831 ──
echo ""
echo ">>> Phase 2: Fine-tuning (seq=100831, UV=512, ${STEPS_FT} steps, lr=1e-4)"
mkdir -p "${BASE}/v9_finetune/vis"
$PY $SC --phase finetune --seq 100831 \
    --out "${BASE}/v9_finetune" \
    --load_ckpt "${BASE}/v9_pretrain/model_best.pt" \
    --lr 1e-4 --steps ${STEPS_FT} \
    --num_frames 8 --num_views 4 \
    --uv 512 --feat 256 --base_ch 96 \
    --gpu ${GPU} --cache_chunk 8 --vis_every 200 \
    $DF $RE \
    2>&1 | tee "${BASE}/v9_finetune/train.log"
echo "[Phase 2] Fine-tuning done"

# ── Summary ──
echo ""
echo "============================================"
echo "v9 Multi-Stage Complete!"
echo "============================================"
for d in v9_pretrain v9_finetune; do
    csv="${BASE}/${d}/psnr_curve.csv"
    if [ -f "$csv" ]; then
        best=$(tail -n +2 "$csv" | sort -t',' -k3 -rn | head -1 | cut -d',' -f1,3 --output-delimiter=': step=')
        echo "  ${d}: best=${best}dB"
    else
        echo "  ${d}: no results yet"
    fi
done
val_csv="${BASE}/v9_pretrain/val_curve.csv"
if [ -f "$val_csv" ]; then
    echo ""
    echo "Validation (pretrain):"
    tail -5 "$val_csv"
fi
echo "============================================"
