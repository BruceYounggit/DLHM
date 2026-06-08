"""Quick single-step profile with CUDA events to find the bottleneck."""
import time, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

import torch
torch.cuda.set_device(0)
DEVICE = 'cuda:0'
torch.cuda.empty_cache()
print(f"GPU 0 free: {torch.cuda.mem_get_info()[0]/1024**3:.1f} GiB")

# Just run the actual training for 3 steps and look at timing
# The log already shows per-step timing info
print("\nRunning 3-step test to measure timing...\n")

# Run as subprocess for clean measurement
import subprocess, shlex
cmd = (
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 "
    "python -u src/tests/test_stage3_multiseq_v10.py "
    "--steps 3 --coarse_steps 3 --coarse_seqs 5 --image_size 512 --num_frames 8 --num_views 4 "
    "--uv 256 --base_ch 64 --feat 256 "
    "--canonical_offset_weight 0.05 --nonrigid_reg_weight 0.01 "
    "--no_residual --out results/stage3/v10_profile --bf16"
)
result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300,
                        cwd='/mnt/d/yunfei/LHM/GDHM')

for line in result.stdout.split('\n'):
    if 'Step' in line or 'PSNR' in line or 'Phase' in line or 'Trainable' in line:
        print(line)

# GPU util analysis
print("\n--- GPU 0 memory ---")
print(f"  {torch.cuda.mem_get_info()[0]/1024**3:.1f} GiB free of {torch.cuda.mem_get_info()[1]/1024**3:.1f} GiB")
