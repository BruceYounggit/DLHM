#!/usr/bin/env python3
"""
Diversity-based Identity Selection for D-LHM Coarse-Stage Training.

Selects N identities from MVHumanNet++ train set that maximize diversity in:
  - Clothing/appearance: DINOv2 ViT-S/14 features from front-view images
  - Motion/pose: SMPL-X body_pose statistics across all frames

Algorithm: Two-feature Farthest Point Sampling (FPS)
  - Extract per-identity appearance and pose features
  - Z-score normalize each feature group independently
  - Concatenate, then iteratively select farthest-from-selected identities

Usage:
  python select_diverse_identities.py --n 100 --output selected_100.txt
  python select_diverse_identities.py --n 100 --output selected_100.txt \
      --features_cache features_6658.pt  # reuse cached features
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TRAIN_DIR = "/mnt/d/Datasets/MVHumanNet++/train"
FRONT_CAM = "cam_00"
MIDDLE_FRAME = "0750"  # middle of 61 frames (named 0025..1525, step 25)
DINOV2_IMAGE_SIZE = 518  # ViT-S/14 default
POSE_FEATURE_DIM = 139   # body_pose mean(63)+std(63) + global_orient std(3) + betas mean(10)
HAND_FEATURE_DIM = 12    # left_hand std(6) + right_hand std(6)
APPEARANCE_DIM = 384     # DINOv2 ViT-S CLS token


# ---------------------------------------------------------------------------
# Image preprocessing (DINOv2 standard)
# ---------------------------------------------------------------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

dinov2_transform = transforms.Compose([
    transforms.Resize(DINOV2_IMAGE_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(DINOV2_IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ---------------------------------------------------------------------------
# DINOv2 feature extractor
# ---------------------------------------------------------------------------
class DINOv2Extractor:
    """Load DINOv2 ViT-S/14 and extract CLS token features."""

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        self.model = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vits14",
            pretrained=True,
            skip_validation=True,
        )
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, 3, H, W) normalized tensor
        Returns:
            features: (B, 384) CLS token
        """
        images = images.to(self.device)
        output = self.model.forward_features(images)
        # output["x_norm_clstoken"] is (B, 384)
        return output["x_norm_clstoken"].cpu()


# ---------------------------------------------------------------------------
# Dataset for batch loading images
# ---------------------------------------------------------------------------
class IdentityImageDataset(Dataset):
    """Load the middle-frame front-view image for each identity."""

    def __init__(self, identity_dirs: list[str]):
        self.samples = []
        for ident_dir in identity_dirs:
            img_path = os.path.join(ident_dir, "images", FRONT_CAM, f"{MIDDLE_FRAME}.jpg")
            self.samples.append((os.path.basename(ident_dir), img_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ident_name, img_path = self.samples[idx]
        try:
            img = Image.open(img_path).convert("RGB")
            tensor = dinov2_transform(img)
            return ident_name, tensor, True
        except Exception as e:
            print(f"  [WARN] Failed to load {img_path}: {e}", file=sys.stderr)
            # Return a zero tensor as fallback
            return ident_name, torch.zeros(3, DINOV2_IMAGE_SIZE, DINOV2_IMAGE_SIZE), False


# ---------------------------------------------------------------------------
# SMPL-X pose feature extraction
# ---------------------------------------------------------------------------
def extract_pose_features(smplx_dir: str) -> np.ndarray | None:
    """
    Load all 61 SMPL-X frames and compute motion statistics.

    Returns:
        feature vector of shape (POSE_FEATURE_DIM + HAND_FEATURE_DIM,) = (151,)
        or None if loading fails.
    """
    smplx_files = sorted(Path(smplx_dir).glob("*.npz"))
    if len(smplx_files) == 0:
        return None

    body_poses = []
    global_orients = []
    betas_list = []
    lhand_poses = []
    rhand_poses = []

    for fpath in smplx_files:
        try:
            data = np.load(fpath)
            bp = data["body_pose"].reshape(-1)  # (63,)
            if np.isnan(bp).any():
                continue  # skip frames with corrupted pose
            body_poses.append(bp)
            global_orients.append(data["global_orient"].reshape(-1))  # (3,)
            betas_list.append(data["betas"].reshape(-1))              # (10,)
            lhand_poses.append(data["left_hand_pose"].reshape(-1))    # (6,)
            rhand_poses.append(data["right_hand_pose"].reshape(-1))   # (6,)
        except Exception:
            continue

    if len(body_poses) == 0:
        return None

    body_poses = np.stack(body_poses, axis=0)          # (T, 63)
    global_orients = np.stack(global_orients, axis=0)  # (T, 3)
    betas_list = np.stack(betas_list, axis=0)          # (T, 10)
    lhand_poses = np.stack(lhand_poses, axis=0)        # (T, 6)
    rhand_poses = np.stack(rhand_poses, axis=0)        # (T, 6)

    features = np.concatenate([
        np.nan_to_num(body_poses.mean(axis=0), nan=0.0),       # 63
        np.nan_to_num(body_poses.std(axis=0), nan=0.0),        # 63
        np.nan_to_num(global_orients.std(axis=0), nan=0.0),    # 3
        np.nan_to_num(betas_list.mean(axis=0), nan=0.0),       # 10
        np.nan_to_num(lhand_poses.std(axis=0), nan=0.0),       # 6
        np.nan_to_num(rhand_poses.std(axis=0), nan=0.0),       # 6
    ])  # 151-dim total

    return features.astype(np.float32)


# ---------------------------------------------------------------------------
# Farthest Point Sampling
# ---------------------------------------------------------------------------
def farthest_point_sampling(
    features: torch.Tensor,
    n_samples: int,
    seed_idx: int | None = None,
) -> list[int]:
    """
    Iteratively select the point farthest from all previously selected points.

    Args:
        features: (N, D) normalized feature matrix
        n_samples: number of points to select
        seed_idx: starting index (if None, pick farthest from centroid)

    Returns:
        list of selected indices in order of selection
    """
    N = features.shape[0]
    n_samples = min(n_samples, N)

    # Pick the most "extreme" point as seed (farthest from centroid)
    centroid = features.mean(dim=0)
    dist_to_centroid = torch.norm(features - centroid, dim=1)
    first = int(torch.argmax(dist_to_centroid).item())
    selected = [first]

    # min_distances[i] = distance from point i to its nearest selected neighbor
    min_distances = torch.full((N,), float("inf"), device=features.device)

    for _ in range(1, n_samples):
        last = features[selected[-1]]
        dist_to_last = torch.norm(features - last.unsqueeze(0), dim=1)
        min_distances = torch.min(min_distances, dist_to_last)
        next_idx = int(torch.argmax(min_distances).item())
        selected.append(next_idx)

    return selected


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Select diverse identities for D-LHM training")
    parser.add_argument("--n", type=int, required=True, help="Number of identities to select")
    parser.add_argument("--output", type=str, required=True, help="Output file path (txt)")
    parser.add_argument("--features_cache", type=str, default=None,
                        help="Path to cached features .pt file (save/load)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for DINOv2")
    parser.add_argument("--device", type=str, default="cuda", help="Device for DINOv2")
    parser.add_argument("--no_appearance", action="store_true",
                        help="Skip appearance features (pose-only diversity)")
    parser.add_argument("--no_pose", action="store_true",
                        help="Skip pose features (appearance-only diversity)")
    parser.add_argument("--seed_file", type=str, default=None,
                        help="Optional file with pre-selected identities to seed from")
    parser.add_argument("--max_identities", type=int, default=None,
                        help="Limit to first N identities (for testing)")
    args = parser.parse_args()

    # ---- Discover identities ----
    train_dir = Path(TRAIN_DIR)
    identity_dirs = sorted([
        str(d) for d in train_dir.iterdir()
        if d.is_dir() and (d / "smplx_params_new").exists()
    ])
    identity_names = [os.path.basename(d) for d in identity_dirs]
    if args.max_identities is not None:
        identity_dirs = identity_dirs[:args.max_identities]
        identity_names = identity_names[:args.max_identities]
    print(f"Found {len(identity_names)} identities in {TRAIN_DIR}")

    # ---- Load or extract features ----
    cache_path = args.features_cache
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached features from {cache_path}")
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        appearance_feats = data["appearance"]   # (N, 384)
        pose_feats = data["pose"]               # (N, 151)
        valid_mask = data["valid_mask"]          # (N,) bool
        identity_names = data["identity_names"]
        # Re-check NaN in case old cache used different extraction
        extra_valid = (~torch.isnan(appearance_feats).any(dim=1)) & (~torch.isnan(pose_feats).any(dim=1))
        valid_mask = valid_mask & extra_valid
        print(f"  Loaded {len(identity_names)} identities, {valid_mask.sum().item()} valid")
    else:
        # -- Appearance features (DINOv2) --
        if not args.no_appearance:
            print("Extracting DINOv2 appearance features...")
            extractor = DINOv2Extractor(device=args.device)
            dataset = IdentityImageDataset(identity_dirs)
            loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=4, shuffle=False)

            appearance_feats = []
            img_valid = []
            for batch_names, batch_imgs, batch_ok in tqdm(loader, desc="DINOv2"):
                valid_mask_batch = torch.tensor(batch_ok, dtype=torch.bool)
                if valid_mask_batch.any():
                    valid_imgs = batch_imgs[valid_mask_batch]
                    feats = extractor.extract(valid_imgs)
                    # Place features back in original positions
                    feat_idx = 0
                    batch_feats = torch.zeros(len(batch_imgs), APPEARANCE_DIM)
                    for i, ok in enumerate(batch_ok):
                        if ok:
                            batch_feats[i] = feats[feat_idx]
                            feat_idx += 1
                    appearance_feats.append(batch_feats)
                else:
                    appearance_feats.append(torch.zeros(len(batch_imgs), APPEARANCE_DIM))
                img_valid.extend(batch_ok)
            appearance_feats = torch.cat(appearance_feats, dim=0)  # (N, 384)
            img_valid = np.array(img_valid)
            print(f"  DINOv2 done. Valid images: {img_valid.sum()}/{len(img_valid)}")
        else:
            appearance_feats = torch.zeros(len(identity_names), APPEARANCE_DIM)
            img_valid = np.ones(len(identity_names), dtype=bool)

        # -- Pose features --
        if not args.no_pose:
            print("Extracting SMPL-X pose features...")
            pose_feats_list = []
            pose_valid = []
            for ident_dir in tqdm(identity_dirs, desc="SMPL-X"):
                smplx_dir = os.path.join(ident_dir, "smplx_params_new")
                feats = extract_pose_features(smplx_dir)
                if feats is not None:
                    pose_feats_list.append(feats)
                    pose_valid.append(True)
                else:
                    pose_feats_list.append(np.zeros(POSE_FEATURE_DIM + HAND_FEATURE_DIM, dtype=np.float32))
                    pose_valid.append(False)
            pose_feats = torch.from_numpy(np.stack(pose_feats_list, axis=0))  # (N, 151)
            pose_valid = np.array(pose_valid)
            print(f"  SMPL-X done. Valid: {pose_valid.sum()}/{len(pose_valid)}")
        else:
            pose_feats = torch.zeros(len(identity_names), POSE_FEATURE_DIM + HAND_FEATURE_DIM)
            pose_valid = np.ones(len(identity_names), dtype=bool)

        # Combined validity mask (including NaN check)
        appearance_nan_free = ~torch.isnan(appearance_feats).any(dim=1).numpy()
        pose_nan_free = ~torch.isnan(pose_feats).any(dim=1).numpy()
        valid_mask = img_valid & pose_valid & appearance_nan_free & pose_nan_free
        print(f"  Fully valid identities: {valid_mask.sum()}/{len(valid_mask)}")

        # Cache features
        if cache_path:
            print(f"Caching features to {cache_path}")
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            torch.save({
                "appearance": appearance_feats,
                "pose": pose_feats,
                "valid_mask": torch.from_numpy(valid_mask),
                "identity_names": identity_names,
            }, cache_path)

    # ---- Filter to valid only ----
    if isinstance(valid_mask, torch.Tensor):
        valid_mask_np = valid_mask.numpy()
    elif isinstance(valid_mask, np.ndarray):
        valid_mask_np = valid_mask
    else:
        valid_mask_np = np.array(valid_mask)
    valid_indices = np.where(valid_mask_np)[0]
    print(f"Working with {len(valid_indices)} valid identities")

    appearance_feats = appearance_feats[valid_mask_np]
    pose_feats = pose_feats[valid_mask_np]
    valid_names = [identity_names[i] for i in valid_indices]

    # ---- Normalize each feature group independently (stats from valid only) ----
    print("Normalizing features...")
    if not args.no_appearance:
        a_mean = appearance_feats.mean(dim=0, keepdim=True)
        a_std = appearance_feats.std(dim=0, keepdim=True).clamp(min=1e-6)
        appearance_norm = (appearance_feats - a_mean) / a_std
        appearance_norm = torch.nan_to_num(appearance_norm, nan=0.0)
    else:
        appearance_norm = torch.zeros(len(valid_names), APPEARANCE_DIM)

    if not args.no_pose:
        p_mean = pose_feats.mean(dim=0, keepdim=True)
        p_std = pose_feats.std(dim=0, keepdim=True).clamp(min=1e-6)
        p_std = torch.nan_to_num(p_std, nan=1.0)
        p_mean = torch.nan_to_num(p_mean, nan=0.0)
        pose_norm = (pose_feats - p_mean) / p_std
        pose_norm = torch.nan_to_num(pose_norm, nan=0.0)
    else:
        pose_norm = torch.zeros(len(valid_names), POSE_FEATURE_DIM + HAND_FEATURE_DIM)

    # ---- Concatenate features ----
    combined = torch.cat([appearance_norm, pose_norm], dim=1)  # (N_valid, 384+151)
    print(f"Combined feature dimension: {combined.shape[1]}")

    # ---- Handle seed identities ----
    seed_indices = []
    if args.seed_file and os.path.exists(args.seed_file):
        with open(args.seed_file) as f:
            seed_names = set(line.strip() for line in f if line.strip())
        for name in seed_names:
            if name in valid_names:
                seed_indices.append(valid_names.index(name))
        print(f"  Seeding from {len(seed_indices)} pre-selected identities")

    # ---- Farthest Point Sampling ----
    n_select = min(args.n, len(valid_names))
    print(f"Running FPS to select {n_select} identities...")
    t0 = time.time()

    if seed_indices:
        # Start from given seeds, then continue FPS
        selected = list(seed_indices)
        N = combined.shape[0]
        min_distances = torch.full((N,), float("inf"))
        for idx in selected:
            dist = torch.norm(combined - combined[idx].unsqueeze(0), dim=1)
            min_distances = torch.min(min_distances, dist)
        for _ in range(len(seed_indices), n_select):
            next_idx = int(torch.argmax(min_distances).item())
            selected.append(next_idx)
            dist = torch.norm(combined - combined[next_idx].unsqueeze(0), dim=1)
            min_distances = torch.min(min_distances, dist)
    else:
        selected = farthest_point_sampling(combined, n_select)

    elapsed = time.time() - t0
    print(f"  FPS done in {elapsed:.1f}s")

    # ---- Output ----
    selected_names = [valid_names[i] for i in selected]
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        for name in selected_names:
            f.write(f"{name}\n")

    print(f"\nSelected {len(selected_names)} identities → {args.output}")
    print(f"First 10: {selected_names[:10]}")

    # ---- Diversity statistics ----
    selected_feats = combined[selected]
    # Mean pairwise distance among selected
    if len(selected) > 1:
        dists = torch.cdist(selected_feats, selected_feats)
        mask = ~torch.eye(len(selected), dtype=bool)
        mean_dist = dists[mask].mean().item()
        print(f"Mean pairwise distance (selected): {mean_dist:.4f}")

    # Compare with random baseline
    random_idx = np.random.choice(len(valid_names), size=n_select, replace=False)
    random_feats = combined[random_idx]
    if len(random_idx) > 1:
        rand_dists = torch.cdist(random_feats, random_feats)
        rand_mask = ~torch.eye(len(random_idx), dtype=bool)
        rand_mean_dist = rand_dists[rand_mask].mean().item()
        print(f"Mean pairwise distance (random): {rand_mean_dist:.4f}")
        print(f"Diversity gain: {mean_dist / rand_mean_dist:.2f}x")

    # Per-group diversity
    print("\n--- Per-group diversity ---")
    selected_app = appearance_norm[selected]
    selected_pose = pose_norm[selected]
    random_app = appearance_norm[random_idx]
    random_pose = pose_norm[random_idx]

    for label, sel, rnd in [
        ("Appearance", selected_app, random_app),
        ("Pose", selected_pose, random_pose),
    ]:
        if sel.shape[1] < 2:
            continue
        sel_dist = torch.cdist(sel, sel)
        m = ~torch.eye(len(sel), dtype=bool)
        rnd_dist = torch.cdist(rnd, rnd)
        print(f"  {label}: selected={sel_dist[m].mean():.4f}, random={rnd_dist[m].mean():.4f}, "
              f"gain={sel_dist[m].mean() / rnd_dist[m].mean():.2f}x")

    return selected_names


if __name__ == "__main__":
    main()
