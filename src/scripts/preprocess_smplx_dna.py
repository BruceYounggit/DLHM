"""
Preprocess SMPL-X parameters for a DNA-Rendering sequence using MultiHMR.

Uses the existing LHM Video2MotionPipeline to estimate per-frame SMPL-X
parameters from one camera view of the DNA-Rendering dataset. The output is
saved in smplx_params_mhmr/ in LHM-compatible JSON format, with translations
converted from camera space to world space using the camera calibration.

Usage (from the LHM repo root):
    conda run -n diffuman4d python GDHM/src/scripts/preprocess_smplx_dna.py \
        --data_root /mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09 \
        --model_path ./pretrained_models/human_model_files \
        --camera_id 00

The script:
  1. Reads images from images/{camera_id}/*.webp
  2. Writes a temp video to /tmp/dna_preprocess_temp.mp4
  3. Runs Video2MotionPipeline (MultiHMR + TemporalSMPLify)
  4. Converts translations from camera space → world space using extri.yml
  5. Saves per-frame JSON to smplx_params_mhmr/{frame_id:06d}.json
"""

import argparse
import json
import math
import os
import sys
import tempfile

import cv2
import numpy as np
import torch
import yaml

# Add LHM root to path (robust against conda run CWD changes)
_LHM_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..'))
sys.path.insert(0, _LHM_ROOT)
sys.path.insert(0, os.path.join(_LHM_ROOT, 'engine', 'pose_estimation'))


def load_camera_from_transforms(data_root: str, camera_id: str):
    """
    Load c2w matrix from transforms.json for the given camera_id.

    transforms.json stores c2w in OpenGL/Blender convention (camera looks -Z, Y up).
    We convert to OpenCV c2w (camera looks +Z, Y down) by flipping columns 1 and 2.

    Returns:
        R_c2w: (3, 3) camera-to-world rotation (OpenCV convention)
        t_c2w: (3,)   camera-to-world translation (world position of camera)
        found: bool

    This ensures SMPL-X world space == transforms.json world space == renderer world space.
    """
    tf_path = os.path.join(data_root, 'transforms.json')
    if not os.path.exists(tf_path):
        print(f"[WARN] transforms.json not found at {tf_path}")
        return None, None, False

    with open(tf_path) as f:
        data = json.load(f)

    # Find the frame matching camera_id
    cam_frame = None
    for frame in data.get('frames', []):
        label = str(frame.get('camera_label', ''))
        if label == camera_id or label.lstrip('0') == camera_id.lstrip('0') or label == camera_id.lstrip('0'):
            cam_frame = frame
            break

    if cam_frame is None:
        # Try numeric match
        for frame in data.get('frames', []):
            label = str(frame.get('camera_label', ''))
            if int(label) == int(camera_id):
                cam_frame = frame
                break

    if cam_frame is None:
        print(f"[WARN] Camera {camera_id} not found in transforms.json")
        return None, None, False

    c2w_gl = np.array(cam_frame['transform_matrix'], dtype=np.float64)  # (4, 4) OpenGL
    if c2w_gl.shape == (3, 4):
        c2w_gl = np.vstack([c2w_gl, [0, 0, 0, 1]])

    # Convert OpenGL c2w → OpenCV c2w: flip Y and Z columns
    c2w_cv = c2w_gl.copy()
    c2w_cv[:3, 1:3] *= -1

    R_c2w = c2w_cv[:3, :3]   # (3, 3)  rotation part of c2w (OpenCV)
    t_c2w = c2w_cv[:3, 3]    # (3,)    translation part of c2w

    return R_c2w, t_c2w, True


def cam_to_world(p_cam: np.ndarray, R_c2w: np.ndarray, t_c2w: np.ndarray) -> np.ndarray:
    """
    Convert point from OpenCV camera space to world space.

    p_world = R_c2w @ p_cam + t_c2w
    """
    return R_c2w @ p_cam + t_c2w


def get_frame_list(data_root: str, camera_id: str):
    """Return sorted (frame_id, image_path) pairs."""
    img_dir = os.path.join(data_root, 'images', camera_id)
    files = sorted(f for f in os.listdir(img_dir) if f.endswith('.webp'))
    pairs = []
    for f in files:
        fid = int(os.path.splitext(f)[0])
        pairs.append((fid, os.path.join(img_dir, f)))
    return pairs


def frames_to_video(frame_paths: list, out_path: str, fps: float = 30.0):
    """Write a list of image paths to a video file."""
    first = cv2.imread(frame_paths[0])
    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    for p in frame_paths:
        img = cv2.imread(p)
        if img is not None:
            writer.write(img)
    writer.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--model_path', default='./pretrained_models/human_model_files')
    parser.add_argument('--camera_id', default='00',
                        help='Which camera to use for pose estimation')
    parser.add_argument('--fitting_steps', nargs='+', type=int, default=[30, 50])
    parser.add_argument('--fps', type=float, default=30.0)
    parser.add_argument('--fov', type=float, default=None,
                        help='Camera horizontal FOV in degrees (auto-detected from transforms.json if not set)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = os.path.join(args.data_root, 'smplx_params_mhmr')
    os.makedirs(out_dir, exist_ok=True)

    # Load camera c2w from transforms.json for coordinate conversion.
    # This ensures SMPL-X world space == renderer world space (both use transforms.json).
    R_c2w, t_c2w, have_extrinsics = load_camera_from_transforms(args.data_root, args.camera_id)

    # Compute actual FOV from transforms.json camera intrinsics.
    # MultiHMR uses FOV=60° by default, but DNA-Rendering cameras have ~42° FOV
    # (fl_x ≈ 1331 for 1024px images). The 1.5× depth scale error causes SMPL-X
    # translation to be off by ~1.7m along the optical axis.
    if args.fov is None:
        tf_path = os.path.join(args.data_root, 'transforms.json')
        with open(tf_path) as _f:
            _tf_data = json.load(_f)
        # Find the reference camera to get its intrinsics
        _fl_x = None; _w = None
        for _frame in _tf_data.get('frames', []):
            if str(_frame.get('camera_label', '')) == args.camera_id:
                _fl_x = _frame.get('fl_x'); _w = _frame.get('w')
                break
        if _fl_x and _w:
            args.fov = 2.0 * math.degrees(math.atan(_w / (2.0 * _fl_x)))
            print(f'[INFO] Auto-detected FOV={args.fov:.1f}° from transforms.json '
                  f'(fl_x={_fl_x:.0f}, w={_w})')
        else:
            args.fov = 60.0
            print(f'[WARN] Could not read intrinsics from transforms.json, using FOV={args.fov}° (MultiHMR default)')
    else:
        print(f'[INFO] Using explicit FOV={args.fov}°')

    # Collect frames
    frame_list = get_frame_list(args.data_root, args.camera_id)
    frame_ids  = [fid for fid, _ in frame_list]
    img_paths  = [p   for _, p  in frame_list]

    print(f"[INFO] Processing {len(frame_list)} frames from camera {args.camera_id}")
    print(f"[INFO] Output: {out_dir}")
    if have_extrinsics:
        print(f"[INFO] Will convert translations from camera space to transforms.json world space")
        print(f"[INFO] Camera {args.camera_id} world pos: {(-R_c2w.T @ t_c2w)}")
    else:
        print(f"[WARN] No transforms.json found; translations will be in camera space")

    # Write temp video
    tmp_video = tempfile.mktemp(suffix='.mp4')
    print(f"[INFO] Writing temp video: {tmp_video}")
    frames_to_video(img_paths, tmp_video, fps=args.fps)

    # Run LHM Video2MotionPipeline
    from engine.pose_estimation.video2motion import Video2MotionPipeline

    pipeline = Video2MotionPipeline(
        model_path=args.model_path,
        fitting_steps=args.fitting_steps,
        device=device,
        kp_mode='vitpose',
        visualize=False,
        pad_ratio=0.2,
        fov=args.fov,
    )

    tmp_out_dir = tempfile.mkdtemp()
    smplx_out_dir = pipeline(tmp_video, tmp_out_dir, is_file_only=True)
    # smplx_out_dir = {tmp_out_dir}/smplx_params/

    # Load and convert the JSON outputs
    smplx_jsons = sorted(
        f for f in os.listdir(smplx_out_dir) if f.endswith('.json')
    )
    print(f"[INFO] Got {len(smplx_jsons)} SMPL-X param files; converting…")

    for i, fname in enumerate(smplx_jsons):
        if i >= len(frame_ids):
            break
        fid = frame_ids[i]

        with open(os.path.join(smplx_out_dir, fname)) as f:
            raw = json.load(f)

        # Convert translation from OpenCV camera space → transforms.json world space.
        # p_world = R_c2w @ p_cam + t_c2w  (same formula the renderer uses)
        if have_extrinsics and 'trans' in raw:
            t_cam = np.array(raw['trans'], dtype=np.float64)
            t_world = cam_to_world(t_cam, R_c2w, t_c2w)
            raw['trans'] = t_world.tolist()

            # Rotate root_pose from OpenCV camera frame → world frame.
            # R_body_cam is the body orientation in camera space.
            # R_body_world = R_c2w @ R_body_cam
            if 'root_pose' in raw:
                import cv2 as cv
                r_vec = np.array(raw['root_pose'], dtype=np.float64)
                R_body_cam, _ = cv.Rodrigues(r_vec)
                R_body_world = R_c2w @ R_body_cam
                r_world, _ = cv.Rodrigues(R_body_world)
                raw['root_pose'] = r_world.flatten().tolist()

        out_path = os.path.join(out_dir, f'{fid:06d}.json')
        with open(out_path, 'w') as f:
            json.dump(raw, f, indent=2)

    # Clean up temp files
    os.remove(tmp_video)
    print(f"\n[DONE] SMPL-X params written to: {out_dir}")
    print(f"       {len(smplx_jsons)} frames processed")


if __name__ == '__main__':
    main()
