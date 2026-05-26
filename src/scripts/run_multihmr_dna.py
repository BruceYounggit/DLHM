"""
Run MultiHMR directly on DNA-Rendering images (no mmpose/ViTPose required).

Bypasses Video2MotionPipeline by calling model.py's load_model/forward_model
directly, then converting camera-space output to world-space using transforms.json.

Usage:
    conda run -n diffuman4d python DLHM/src/scripts/run_multihmr_dna.py \
        --data_root /mnt/d/yunfei/Diffuman4D/data/dna_rendering_processed/0012_09 \
        --camera_id 00

Output:
    smplx_params_mhmr/{frame_id:06d}.json  (LHM JSON format)
"""

import argparse
import json
import os
import sys
from typing import Optional

import cv2
import numpy as np
import torch

# Path setup — both LHM root and pose_estimation dir must be on sys.path.
# model.py uses bare imports like `from blocks import ...` that need pose_estimation/ directly.
_LHM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
_POSE_EST = os.path.join(_LHM_ROOT, 'engine', 'pose_estimation')
sys.path.insert(0, _POSE_EST)   # for bare `from blocks import ...` inside model.py
sys.path.insert(0, _LHM_ROOT)

# Use bare imports since _POSE_EST is on sys.path (model.py expects this)
from model import forward_model, load_model
from pose_utils.image import img_center_padding, normalize_rgb_tensor
from pose_utils.inference_utils import get_camera_parameters


# NeRF/OpenGL c2w convention: camera +Z = backward, +Y = up
# MultiHMR output: camera space with +Z = forward, +Y = down  (OpenCV)
# Conversion: flip Y and Z axes
_OPENCV_FROM_OPENGL = np.array([
    [1,  0,  0],
    [0, -1,  0],
    [0,  0, -1],
], dtype=np.float64)


def load_camera(transforms_path: str, camera_id: str) -> tuple:
    """Load c2w (4×4) and intrinsics from transforms.json."""
    with open(transforms_path) as f:
        data = json.load(f)
    for frame in data['frames']:
        if frame['camera_label'] == camera_id:
            mat = np.array(frame['transform_matrix'], dtype=np.float64)
            if mat.shape == (3, 4):
                mat = np.vstack([mat, [0, 0, 0, 1]])
            K_orig = np.array([
                [frame['fl_x'], 0., frame['cx']],
                [0., frame['fl_y'], frame['cy']],
                [0., 0., 1.],
            ], dtype=np.float64)
            orig_wh = (int(frame['w']), int(frame['h']))
            return mat, K_orig, orig_wh
    raise KeyError(f"Camera '{camera_id}' not found in {transforms_path}")


def load_c2w(transforms_path: str, camera_id: str) -> np.ndarray:
    """Load 4×4 c2w matrix for camera_id from transforms.json (NeRF/OpenGL)."""
    with open(transforms_path) as f:
        data = json.load(f)
    for frame in data['frames']:
        if frame['camera_label'] == camera_id:
            mat = np.array(frame['transform_matrix'], dtype=np.float64)
            if mat.shape == (3, 4):
                mat = np.vstack([mat, [0, 0, 0, 1]])
            return mat
    raise KeyError(f"Camera '{camera_id}' not found in {transforms_path}")


def cam_opencv_to_world(p_cam_opencv: np.ndarray, c2w_opengl: np.ndarray) -> np.ndarray:
    """
    Convert a point from MultiHMR camera-space (OpenCV) to world-space (DNA-Rendering Y-down).

    MultiHMR camera: +X right, +Y down, +Z forward.
    NeRF/OpenGL camera: +X right, +Y up, +Z backward.
    DNA-Rendering world: Y-down (origin at scene centre).

    Steps:
      1. OpenCV cam → OpenGL cam: flip Y and Z
      2. OpenGL cam → world: apply c2w_opengl rotation
    """
    # Step 1: OpenCV → OpenGL
    p_cam_gl = _OPENCV_FROM_OPENGL @ p_cam_opencv
    # Step 2: OpenGL cam → world (translation part of c2w_opengl handles position)
    R = c2w_opengl[:3, :3]
    t = c2w_opengl[:3, 3]
    return R @ p_cam_gl + t


def mask_to_bbox(mask_path: str, pad_ratio: float = 0.3) -> Optional[tuple]:
    """
    Compute padded bounding box of person from foreground mask.
    Returns (x1, y1, x2, y2) in pixel coordinates, or None if mask not found.
    """
    if not os.path.exists(mask_path):
        return None
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    coords = np.argwhere(mask > 127)   # (N, 2) in (row, col)
    if len(coords) < 100:
        return None
    r1, c1 = coords.min(axis=0)
    r2, c2 = coords.max(axis=0)
    h, w = mask.shape
    # Pad bounding box
    dh = int((r2 - r1) * pad_ratio)
    dw = int((c2 - c1) * pad_ratio)
    x1 = max(0, c1 - dw)
    y1 = max(0, r1 - dh)
    x2 = min(w, c2 + dw)
    y2 = min(h, r2 + dh)
    return (x1, y1, x2, y2)


def compute_crop_K(
    K_orig: np.ndarray, bbox: tuple, pad_ratio: float, target_size: int
) -> torch.Tensor:
    """
    Compute camera intrinsics K for a crop+pad+resize of the original image.

    Steps mirror preprocess_image:
      1. Crop to square centred on bbox → adjust cx, cy
      2. Pad by pad_ratio → adjust cx, cy (symmetric padding)
      3. Resize to target_size → scale fx, fy, cx, cy

    Returns (3, 3) float32 tensor compatible with MultiHMR get_camera_parameters output.
    """
    x1, y1, x2, y2 = bbox
    cx_crop = (x1 + x2) / 2.0
    cy_crop = (y1 + y2) / 2.0
    half = max(x2 - x1, y2 - y1) / 2.0

    # Square crop: origin = (cx_crop - half, cy_crop - half)
    crop_size = 2 * half  # before padding

    # After img_center_padding (symmetric pad): padded_size = round((1+pad_ratio)*crop_size)
    padded_size = round((1 + pad_ratio) * crop_size)
    offset = (padded_size - crop_size) / 2.0  # offset_h = offset_w for square

    # Scale from padded to target_size
    scale = target_size / padded_size

    fx = K_orig[0, 0] * scale
    fy = K_orig[1, 1] * scale
    # Original cx,cy in image space → adjust for crop origin, then padding, then scale
    new_cx = (K_orig[0, 2] - (cx_crop - half) + offset) * scale
    new_cy = (K_orig[1, 2] - (cy_crop - half) + offset) * scale

    K = torch.tensor([
        [fx,   0.,  new_cx],
        [0.,   fy,  new_cy],
        [0.,   0.,  1.],
    ], dtype=torch.float32)
    return K


def crop_to_square(img_rgb: np.ndarray, bbox: tuple) -> tuple:
    """
    Crop image to square region centred on bbox. Returns (cropped_img, crop_meta).
    crop_meta contains offset and scale for converting back to original coordinates.
    """
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    half = max(x2 - x1, y2 - y1) // 2
    h, w = img_rgb.shape[:2]
    sx1 = max(0, cx - half)
    sy1 = max(0, cy - half)
    sx2 = min(w, cx + half)
    sy2 = min(h, cy + half)
    crop = img_rgb[sy1:sy2, sx1:sx2]
    meta = {'sx1': sx1, 'sy1': sy1, 'sx2': sx2, 'sy2': sy2}
    return crop, meta


def preprocess_image(
    img_bgr: np.ndarray, target_size: int,
    pad_ratio: float = 0.2, bbox: Optional[tuple] = None
):
    """
    Crop person (using mask bbox if available), pad, and normalise for MultiHMR.
    Returns: (1, 3, H, W) tensor, crop_meta dict.

    img_center_padding returns (padded_img, offset_w, offset_h).
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    crop_meta = {}
    if bbox is not None:
        img_rgb, crop_meta = crop_to_square(img_rgb, bbox)
    img_padded, _, _ = img_center_padding(img_rgb, pad_ratio)
    img_resized = cv2.resize(img_padded, (target_size, target_size),
                             interpolation=cv2.INTER_LINEAR)
    # normalize_rgb_tensor divides by 255 internally — pass uint8 values as float
    tensor = normalize_rgb_tensor(
        torch.from_numpy(img_resized).float().permute(2, 0, 1).unsqueeze(0)
    )
    return tensor, crop_meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--model_path',
                        default='./pretrained_models/human_model_files')
    parser.add_argument('--camera_id', default='00')
    parser.add_argument('--ckpt', default=None,
                        help='MultiHMR checkpoint (auto-detected if None)')
    parser.add_argument('--img_size', type=int, default=896)
    parser.add_argument('--fov', type=float, default=60.0)
    parser.add_argument('--det_thresh', type=float, default=0.3)
    parser.add_argument('--pad_ratio', type=float, default=0.2)
    parser.add_argument('--max_frames', type=int, default=None,
                        help='Limit number of frames (for quick debug)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Auto-detect checkpoint
    if args.ckpt is None:
        args.ckpt = os.path.join(
            args.model_path, 'pose_estimate', 'multiHMR_896_L.pt'
        )
    print(f"[INFO] Checkpoint: {args.ckpt}")
    print(f"[INFO] Model files: {args.model_path}")

    # Load MultiHMR
    model = load_model(args.ckpt, args.model_path, device=device)
    model.eval()

    # Load c2w and original camera intrinsics
    transforms_path = os.path.join(args.data_root, 'transforms.json')
    c2w, K_orig_np, orig_wh = load_camera(transforms_path, args.camera_id)
    print(f"[INFO] Camera {args.camera_id} c2w loaded. Original K: fl_x={K_orig_np[0,0]:.1f}")

    # Output directory
    out_dir = os.path.join(args.data_root, 'smplx_params_mhmr')
    os.makedirs(out_dir, exist_ok=True)

    # Collect frame files
    img_dir = os.path.join(args.data_root, 'images', args.camera_id)
    frame_files = sorted(f for f in os.listdir(img_dir) if f.endswith('.webp'))
    if args.max_frames:
        frame_files = frame_files[:args.max_frames]

    print(f"[INFO] Processing {len(frame_files)} frames from camera {args.camera_id}…")
    n_ok, n_fail = 0, 0

    mask_dir = os.path.join(args.data_root, 'fmasks', args.camera_id)

    for fname in frame_files:
        fid = int(os.path.splitext(fname)[0])
        img_path  = os.path.join(img_dir,  fname)
        mask_path = os.path.join(mask_dir, f'{fid:06d}.png')
        out_path  = os.path.join(out_dir,  f'{fid:06d}.json')

        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"  [WARN] Cannot read {img_path}")
            n_fail += 1
            continue

        # Crop person region using foreground mask
        bbox = mask_to_bbox(mask_path, pad_ratio=0.3)
        if bbox is None:
            print(f"  [WARN] No valid mask for frame {fid:06d}, using full image")
            K_frame = get_camera_parameters(args.img_size, fov=args.fov, device=device)
        else:
            # Compute actual K for crop+pad+resize so depth estimate is correct
            K_frame = compute_crop_K(K_orig_np, bbox, args.pad_ratio, args.img_size)
            K_frame = K_frame.unsqueeze(0).to(device)  # (1, 3, 3)

        tensor, crop_meta = preprocess_image(img_bgr, args.img_size, args.pad_ratio, bbox)
        tensor = tensor.to(device)

        with torch.no_grad():
            humans = forward_model(model, tensor, K_frame, det_thresh=args.det_thresh)

        if not humans:
            print(f"  [WARN] No person detected in frame {fid:06d}")
            # Save zero params as fallback
            _save_zero_json(out_path)
            n_fail += 1
            continue

        # Take person with highest detection score
        best = max(humans, key=lambda h: h['scores'].item())

        rotvec = best['rotvec'].cpu().numpy()          # (55, 3) axis-angle
        betas  = best['shape'].cpu().numpy()[:10]      # (10,)
        transl_cam = best['transl_pelvis'].cpu().numpy().flatten()  # (3,) OpenCV cam

        # Convert pelvis translation to world space
        transl_world = cam_opencv_to_world(transl_cam, c2w)

        # Convert root_pose rotation from camera-OpenCV to world frame
        # R_cv_to_world = c2w[:3,:3] @ diag(1,-1,-1)  (OpenCV→OpenGL→world)
        import cv2 as _cv2
        R_cv_to_world = c2w[:3, :3] @ _OPENCV_FROM_OPENGL
        R_body_cam, _  = _cv2.Rodrigues(rotvec[0].astype(np.float64))
        R_body_world   = R_cv_to_world @ R_body_cam
        root_pose_world, _ = _cv2.Rodrigues(R_body_world)
        root_pose_world = root_pose_world.flatten()

        smplx_param = {
            'betas':       betas.tolist(),
            'root_pose':   root_pose_world.tolist(),     # (3,) in world frame
            'body_pose':   rotvec[1:22].tolist(),         # (21, 3) local joints (unchanged)
            'lhand_pose':  rotvec[22:37].tolist(),        # (15, 3)
            'rhand_pose':  rotvec[37:52].tolist(),        # (15, 3)
            'jaw_pose':    rotvec[52:53].tolist(),        # (1, 3)
            'trans':       transl_world.tolist(),         # (3,) world space
        }

        with open(out_path, 'w') as f:
            json.dump(smplx_param, f, indent=2)
        n_ok += 1

        if n_ok % 10 == 0:
            print(f"  Processed {n_ok}/{len(frame_files)} | transl_world={transl_world.round(3)}")

    print(f"\n[DONE] {n_ok} frames OK, {n_fail} failed. Output: {out_dir}")


def _save_zero_json(out_path: str):
    """Write zero-params fallback JSON."""
    zero = {
        'betas':      [0.0] * 10,
        'root_pose':  [0.0, 0.0, 0.0],
        'body_pose':  [[0.0, 0.0, 0.0]] * 21,
        'lhand_pose': [[0.0, 0.0, 0.0]] * 15,
        'rhand_pose': [[0.0, 0.0, 0.0]] * 15,
        'jaw_pose':   [[0.0, 0.0, 0.0]],
        'trans':      [0.0, 0.0, 0.0],
    }
    with open(out_path, 'w') as f:
        json.dump(zero, f)


if __name__ == '__main__':
    main()
