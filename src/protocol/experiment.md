# Experiment Protocol for MVHPP / MVHumanNet++

This document defines the unified evaluation protocol for all compared methods in the DLHM benchmark.

The goal is to ensure fair comparison between:

- Feed-forward generalizable methods (e.g., DLHM, 4DGT, Forge4D)
- Per-subject optimization methods (e.g., HumanNeRF, GauHuman, HUGS)
- Hybrid avatar methods (e.g., LHM, RoGSplat)

---

# 1. Dataset Setup

We use the MVHPP dataset:

- Total identities:
  - Train: 6658 identities
  - Test: 400 identities

Each identity contains:

- 16 calibrated cameras:
  - cam_00 ~ cam_15
- Each camera has:
  - 60 temporal frames

---

# 2. Camera Split (View Protocol)

We define a fixed sparse-view training setting.

## 2.1 Training Cameras (All Methods)

The following cameras are used as input observations:


cam_00, cam_03, cam_07, cam_12


This setting simulates sparse-view capture conditions.

---

## 2.2 Novel View Cameras (NVS Evaluation)

All remaining cameras are used for evaluation:


cam_01, cam_02, cam_04, cam_05, cam_06,
cam_08, cam_09, cam_10, cam_11,
cam_13, cam_14, cam_15


These cameras are strictly unseen during training.

---

# 3. Temporal Split (Frame Protocol)

Each camera contains 60 frames.

We define a temporal split for Novel Pose Animation (NPA).

## 3.1 Training Frames


frame 0 ~ 41 (70%)


Used for model training or per-subject optimization.

---

## 3.2 Test Frames (NPA Evaluation)


frame 42 ~ 59 (30%)


Used for evaluating temporal generalization and animation quality.

---

# 4. Task Definitions

## 4.1 Novel View Synthesis (NVS)

Evaluate spatial generalization.

### Input:
- Training cameras only:

cam_00, cam_03, cam_07, cam_12

- Training frames:

frame 0 ~ 41


### Test:
- All unseen cameras
- Same or held-out poses

### Goal:
Evaluate view extrapolation ability.

---

## 4.2 Novel Pose Animation (NPA)

Evaluate temporal generalization.

### Input:
- Training cameras:

cam_00, cam_03, cam_07, cam_12

- Training frames:

frame 0 ~ 41


### Test:
- Future frames:

frame 42 ~ 59


### Goal:
Evaluate motion extrapolation and temporal consistency.

---

# 5. Method Categorization and Training Rules

To ensure fair comparison, all methods are grouped into two categories.

---

## 5.1 Feed-forward / Generalizable Methods

Examples:
- DLHM
- 4DGT
- Forge4D
- RoGSplat
- LIFe-GoM
- LHM
- X-Avatar

### Training Rule:
- Train on MVHPP training identities only:

6658 identities


### Testing Rule:
- Evaluate directly on:

400 unseen identities, for demo representation, use the first 10 identities


### Input Constraint:

If monocular input is required:

cam_00 must be used as the default input view


If sparse-view input is required:

cam_00, cam_03, cam_07, cam_12


---

## 5.2 Per-subject Optimization Methods

Examples:
- HumanNeRF
- GauHuman
- HUGS

### Training Rule:
- No cross-identity training
- Each test identity is optimized independently

### Data Usage per identity:
- Cameras:

cam_00, cam_03, cam_07, cam_12

- Frames:

frame 0 ~ 41


### Testing Rule:
- Evaluate on:
- Novel cameras (NVS)
- Novel frames (NPA)

---

# 6. Evaluation Metrics

## 6.1 Static Rendering Metrics (NVS)

- PSNR ↑
- SSIM ↑
- LPIPS ↓

---

## 6.2 Temporal Metrics (NPA)

- tLPIPS ↓
- Temporal jitter ↓
- Motion consistency error ↓

---

## 6.3 Efficiency Metrics

- FPS ↑
- Inference time ↓
- Memory usage ↓

---

# 7. Fairness Constraints

To ensure fair comparison:

- All methods must use identical camera split
- No method is allowed to access test cameras during training
- No method is allowed to access future frames
- Per-subject methods cannot use cross-identity information
- Feed-forward methods cannot fine-tune on test identities

---

# 8. Fairness Statement (for paper)

The following statement should be included in the manuscript:

> Per-subject optimization methods are trained independently on each test identity using only the fixed training camera subset (cam_00, cam_03, cam_07, cam_12) and training frames (0–41).  
> Feed-forward methods are trained on the MVHPP training split (6658 identities) and evaluated zero-shot on the test split (400 identities).  
> All methods are evaluated under identical camera and temporal splits for both novel view synthesis and novel pose animation.

---

# 9. Notes

- This protocol is designed for sparse-view + cross-identity + temporal extrapolation evaluation.
- It is strictly enforced across all baselines including Gaussian-based, NeRF-based, and hybrid avatar methods.
- The goal is to evaluate generalizable 4D human reconstruction under unified conditions.