"""
Correct SMPL-X translation depth for FOV mismatch.

MultiHMR assumes fov=60° (fl_x=887px) but DNA-Rendering cameras have
fl_x=1331px (fov=42.1°). This causes a 1.5× depth underestimate.

This script corrects the camera-space Z component of `trans` by scaling
it by fl_actual / fl_assumed, then re-converts to world space.

Usage (from LHM root):
    python GDHM/src/scripts/correct_smplx_depth.py \
        --data_root /mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09 \
        --camera_id 00
"""

import argparse
import json
import math
import os
import shutil

import numpy as np


def load_c2w_cv(data_root: str, camera_id: str):
    """Load camera-to-world matrix (OpenCV convention) from transforms.json."""
    tf_path = os.path.join(data_root, 'transforms.json')
    with open(tf_path) as f:
        data = json.load(f)

    cam_frame = None
    for frame in data.get('frames', []):
        label = str(frame.get('camera_label', ''))
        if label == camera_id or label.lstrip('0') == camera_id.lstrip('0'):
            cam_frame = frame
            break

    if cam_frame is None:
        for frame in data.get('frames', []):
            if int(frame.get('camera_label', '')) == int(camera_id):
                cam_frame = frame
                break

    if cam_frame is None:
        raise ValueError(f"Camera {camera_id} not found in transforms.json")

    c2w_gl = np.array(cam_frame['transform_matrix'], dtype=np.float64)
    if c2w_gl.shape == (3, 4):
        c2w_gl = np.vstack([c2w_gl, [0, 0, 0, 1]])

    # OpenGL → OpenCV: flip Y and Z columns
    c2w_cv = c2w_gl.copy()
    c2w_cv[:3, 1:3] *= -1

    return c2w_cv[:3, :3], c2w_cv[:3, 3]


def get_fl_from_fov(fov_deg: float, img_w: float) -> float:
    """Compute focal length (pixels) from horizontal FOV."""
    return img_w / (2.0 * math.tan(math.radians(fov_deg / 2.0)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--camera_id', default='00')
    parser.add_argument('--fov_assumed', type=float, default=60.0,
                        help='FOV assumed by MultiHMR (default: 60°)')
    parser.add_argument('--src_dir', default='smplx_params_mhmr_fov60_bak',
                        help='Source directory with old params')
    parser.add_argument('--dst_dir', default='smplx_params_mhmr',
                        help='Destination directory for corrected params')
    parser.add_argument('--dry_run', action='store_true',
                        help='Print correction without writing files')
    args = parser.parse_args()

    src_dir = os.path.join(args.data_root, args.src_dir)
    dst_dir = os.path.join(args.data_root, args.dst_dir)

    if not os.path.isdir(src_dir):
        print(f"[ERROR] Source directory not found: {src_dir}")
        return

    # Load camera extrinsics
    R_c2w, t_c2w = load_c2w_cv(args.data_root, args.camera_id)

    # Read actual fl_x from transforms.json
    tf_path = os.path.join(args.data_root, 'transforms.json')
    with open(tf_path) as f:
        tf_data = json.load(f)
    fl_actual = None
    img_w = None
    for frame in tf_data.get('frames', []):
        if str(frame.get('camera_label', '')) == args.camera_id:
            fl_actual = frame.get('fl_x')
            img_w = frame.get('w')
            break

    if fl_actual is None:
        print("[ERROR] Could not read fl_x from transforms.json")
        return

    fl_assumed = get_fl_from_fov(args.fov_assumed, img_w)
    scale_factor = fl_actual / fl_assumed

    fov_actual = 2.0 * math.degrees(math.atan(img_w / (2.0 * fl_actual)))
    print(f"[INFO] FOV assumed: {args.fov_assumed}° → fl_assumed = {fl_assumed:.1f} px")
    print(f"[INFO] FOV actual:  {fov_actual:.1f}° → fl_actual  = {fl_actual:.1f} px")
    print(f"[INFO] Depth scale factor: {scale_factor:.4f}")
    print(f"[INFO] Camera {args.camera_id} world pos: {(-R_c2w.T @ t_c2w)}")

    json_files = sorted(f for f in os.listdir(src_dir) if f.endswith('.json'))
    print(f"[INFO] Processing {len(json_files)} files...")

    if not args.dry_run:
        os.makedirs(dst_dir, exist_ok=True)

    max_delta = 0.0
    for fname in json_files:
        with open(os.path.join(src_dir, fname)) as f:
            data = json.load(f)

        # Convert world → camera space
        t_world = np.array(data['trans'], dtype=np.float64)
        p_cam = R_c2w.T @ (t_world - t_c2w)

        # Scale depth (Z in OpenCV camera space)
        old_z = p_cam[2]
        p_cam[2] *= scale_factor
        delta = abs(p_cam[2] - old_z)
        if delta > max_delta:
            max_delta = delta

        # Convert back camera → world
        t_world_new = R_c2w @ p_cam + t_c2w
        data['trans'] = t_world_new.tolist()

        if not args.dry_run:
            out_path = os.path.join(dst_dir, fname)
            with open(out_path, 'w') as f:
                json.dump(data, f, indent=2)

    print(f"[INFO] Max depth correction: {max_delta:.3f} m")
    if args.dry_run:
        print("[DRY RUN] No files written")
    else:
        print(f"[DONE] Corrected params saved to: {dst_dir}")


if __name__ == '__main__':
    main()
