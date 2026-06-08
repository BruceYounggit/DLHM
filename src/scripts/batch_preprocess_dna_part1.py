"""
Batch preprocessing for DNA-Rendering Part1 sequences.

For each sequence:
  1. Extract images from .smc file via Diffuman4D's extract_dnar_images.py
  2. Run MultiHMR via run_multihmr_dna.py to generate smplx_params_mhmr/

Handles the 'Part 1' (with space) vs 'Part1' (no space) naming issue in gid.json
by calling extract_images() directly instead of extract_dnar_images().

Usage (from LHM repo root):
    conda run -n diffuman4d python GDHM/src/scripts/batch_preprocess_dna_part1.py \
        [--seqs 0019_06 0022_10 ...] \
        [--camera_id 00] \
        [--skip_images] \
        [--skip_smplx]

Sequences with missing camera/colmap data (0018_05) are automatically skipped.
"""

import argparse
import os
import subprocess
import sys

# Paths
DIFFUMAN4D_ROOT = "/mnt/d/yunfei/Diffuman4D"
RAW_MAIN_DIR = "/mnt/d/Datasets/DNA-Rendering/Part1/dna_rendering_part1_main"
PROCESSED_ROOT = "/mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed"
LHM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))

# All Part1 sequences that have camera/colmap data (0018_05 is missing cameras)
ALL_PART1_SEQS = [
    "0019_06", "0022_10", "0025_11", "0031_03", "0034_04",
    "0094_02", "0095_01", "0097_04", "0111_08",
    "0235_11", "0241_10", "0307_03",
]


def check_cameras(seq: str) -> bool:
    cam_dir = os.path.join(PROCESSED_ROOT, seq, "cameras", "colmap")
    return os.path.isdir(cam_dir)


def extract_images_for_seq(seq: str) -> bool:
    """Extract images from .smc using Diffuman4D's extract_images() directly."""
    smc_path = os.path.join(RAW_MAIN_DIR, f"{seq}.smc")
    if not os.path.exists(smc_path):
        print(f"  [SKIP] SMC not found: {smc_path}")
        return False

    cameras_dir = os.path.join(PROCESSED_ROOT, seq, "cameras")
    out_images_dir = os.path.join(PROCESSED_ROOT, seq, "images")

    if os.path.isdir(out_images_dir) and len(os.listdir(out_images_dir)) > 0:
        print(f"  [SKIP] Images already exist: {out_images_dir}")
        return True

    # Call extract_images() from Diffuman4D directly, bypassing get_scene_parts()
    script = f"""
import sys
sys.path.insert(0, "{DIFFUMAN4D_ROOT}")
from scripts.download.extract_dnar_images import extract_images
extract_images(
    smc_path="{smc_path}",
    cameras_dir="{cameras_dir}",
    out_images_dir="{out_images_dir}",
    image_ext=".webp",
    image_quality=85,
    skip_exists=True,
    num_workers=8,
)
"""
    print(f"  Extracting images: {seq} ...")
    result = subprocess.run(
        ["conda", "run", "-n", "diffuman4d", "python", "-c", script],
        cwd=DIFFUMAN4D_ROOT,
        capture_output=False,
    )
    if result.returncode != 0:
        print(f"  [ERROR] Image extraction failed for {seq}")
        return False
    print(f"  [OK] Images extracted for {seq}")
    return True


def run_multihmr_for_seq(seq: str, camera_id: str = "00") -> bool:
    """Run MultiHMR on extracted images to generate smplx_params_mhmr/."""
    data_root = os.path.join(PROCESSED_ROOT, seq)
    out_dir = os.path.join(data_root, "smplx_params_mhmr")

    # Check if already done (non-empty output dir)
    if os.path.isdir(out_dir) and len(os.listdir(out_dir)) > 0:
        print(f"  [SKIP] SMPL-X params already exist: {out_dir}")
        return True

    # Check images exist
    img_dir = os.path.join(data_root, "images", camera_id)
    if not os.path.isdir(img_dir):
        print(f"  [SKIP] No images at {img_dir}")
        return False

    multihmr_script = os.path.join(LHM_ROOT, "GDHM/src/scripts/run_multihmr_dna.py")
    cmd = [
        "conda", "run", "-n", "diffuman4d",
        "python", multihmr_script,
        "--data_root", data_root,
        "--camera_id", camera_id,
        "--model_path", os.path.join(LHM_ROOT, "pretrained_models/human_model_files"),
    ]
    print(f"  Running MultiHMR: {seq} (camera {camera_id}) ...")
    result = subprocess.run(cmd, cwd=LHM_ROOT, capture_output=False)
    if result.returncode != 0:
        print(f"  [ERROR] MultiHMR failed for {seq}")
        return False
    print(f"  [OK] SMPL-X params generated for {seq}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", nargs="+", default=None,
                        help="Sequences to process (default: all 12 Part1 sequences)")
    parser.add_argument("--camera_id", default="00",
                        help="Camera view to use for MultiHMR (default: 00)")
    parser.add_argument("--skip_images", action="store_true",
                        help="Skip image extraction (assume already done)")
    parser.add_argument("--skip_smplx", action="store_true",
                        help="Skip MultiHMR SMPL-X estimation")
    args = parser.parse_args()

    seqs = args.seqs if args.seqs else ALL_PART1_SEQS

    print(f"Processing {len(seqs)} sequences: {seqs}")
    print(f"LHM root: {LHM_ROOT}")
    print(f"Processed root: {PROCESSED_ROOT}")
    print()

    ok_list, fail_list = [], []

    for seq in seqs:
        print(f"=== {seq} ===")

        if not check_cameras(seq):
            print(f"  [SKIP] No camera/colmap data for {seq}")
            fail_list.append(seq)
            continue

        success = True

        if not args.skip_images:
            success = extract_images_for_seq(seq)

        if success and not args.skip_smplx:
            success = run_multihmr_for_seq(seq, args.camera_id)

        if success:
            ok_list.append(seq)
        else:
            fail_list.append(seq)

        print()

    print("=" * 60)
    print(f"Done. OK: {len(ok_list)}, Failed/Skipped: {len(fail_list)}")
    if ok_list:
        print(f"  Success: {ok_list}")
    if fail_list:
        print(f"  Failed:  {fail_list}")


if __name__ == "__main__":
    main()
