# skill.md
# Stage1 Dynamic DLHM Experiment Skill
# Feed-Forward Persistent 4D Gaussian Avatar Modeling

---

# Objective

Stage1 focuses on extending DLHM from:

- static single-frame avatar reconstruction

to:

- single-sequence multi-frame dynamic avatar modeling.

The goal is to validate:

- temporal Gaussian persistence
- dynamic clothed human modeling
- semantic-aware motion decomposition
- temporally consistent novel-view rendering

This stage does NOT target cross-identity generalization.

The primary objective is:

> Stable dynamic 4D avatar reconstruction for one identity under long multi-view video sequences.

---

# Core Stage1 Design

Stage1 introduces four key components:

1. Chunk-wise streaming temporal modeling
2. Motion constraint decoupling
3. Motion disentanglement
4. Gaussian attribute extension

These components form the foundation for future generalized dynamic avatar modeling.

---

# 1. Chunk-wise Streaming Temporal Modeling

## Motivation

Full-sequence temporal modeling over 200+ frames introduces:

- memory explosion
- unstable optimization
- temporal attention collapse
- Gaussian drift

Therefore:

Stage1 adopts chunk-wise streaming temporal modeling.

---

## Sequence Processing Strategy

Instead of processing the entire sequence globally:

```text
Full sequence
    ↓
Temporal chunks
    ↓
Local dynamic modeling
    ↓
Streaming temporal memory
```

Recommended configuration:

```text
Sequence length:
200~500 frames

Chunk size:
16~32 frames

Temporal overlap:
4~8 frames
```

---

## Chunk Processing Pipeline

Each chunk performs:

1. Multi-view UV feature aggregation
2. Gaussian deformation prediction
3. Temporal refinement
4. Local rendering supervision

The next chunk inherits:

- canonical Gaussian state
- temporal memory token
- semantic Gaussian attributes

---

## Advantages

Chunk-wise streaming provides:

- scalable temporal modeling
- stable long-sequence optimization
- persistent Gaussian identity
- reduced memory consumption

This design is more suitable for DLHM than global temporal transformers.

---

# 2. Motion Constraint Decoupling

## Motivation

Human body and clothing follow fundamentally different motion behaviors.

Using a unified motion regularization causes:

- cloth sticking
- over-smoothed dynamics
- unrealistic motion
- temporal artifacts

Therefore:

Stage1 separates motion constraints by semantic type.

---

# Semantic Gaussian Categories

Each Gaussian belongs to one category:

```text
Body Gaussian
Cloth Gaussian
Hair Gaussian
```

---

# Body Gaussian Constraints

Body-related Gaussians should remain relatively stable.

Apply:

- temporal smoothness
- local rigidity
- neighbor consistency
- pose-aligned deformation

Purpose:

- preserve identity
- reduce Gaussian drifting
- stabilize rendering

---

# Cloth/Hair Gaussian Constraints

Cloth and hair Gaussians should remain flexible.

Apply:

- local temporal continuity
- velocity smoothness
- soft spatial coherence

Avoid strong rigidity constraints.

Purpose:

- preserve dynamic motion
- allow secondary deformation
- improve realism

---

# Key Design Principle

Stage1 should NOT treat all Gaussian primitives equally.

Instead:

Different semantic regions must follow different motion priors.

---

# 3. Motion Disentanglement

## Motivation

Even with semantic labels, using a single deformation branch still entangles:

- body motion
- cloth motion
- hair dynamics

This leads to unstable deformation behavior.

Therefore:

Stage1 explicitly separates motion branches.

---

# Deformation Branch Design

Recommended structure:

```text
Canonical Gaussian Avatar
    ↓
Semantic-aware decomposition
        ├── Body deformation branch
        ├── Cloth deformation branch
        └── Hair deformation branch
```

---

# Body Branch

Responsible for:

- articulated motion
- pose-conditioned deformation
- identity-preserving movement

Characteristics:

- smooth
- stable
- temporally persistent

---

# Cloth Branch

Responsible for:

- cloth flutter
- wrinkle dynamics
- loose garment motion

Characteristics:

- flexible
- high-frequency
- locally dynamic

---

# Hair Branch

Responsible for:

- secondary motion
- delayed dynamics
- long-hair oscillation

Characteristics:

- highly non-rigid
- temporally sensitive

---

# Expected Benefits

Motion disentanglement improves:

- temporal consistency
- cloth realism
- rendering stability
- deformation controllability

This is one of the key contributions of Stage1.

---

# 4. Gaussian Attribute Extension

## Motivation

Standard Gaussian attributes are insufficient for dynamic clothed human modeling.

Stage1 extends Gaussian primitives with semantic and motion-aware attributes.

---

# Standard Attributes

Current Gaussian representation includes:

```text
position
scale
rotation
opacity
SH coefficients
```

---

# Extended Attributes

Stage1 introduces:

```text
semantic_type
rigidity_score
dynamic_group
temporal_state
```

---

# semantic_type

Defines Gaussian category:

```text
body
cloth
hair
```

Can be initialized from:

- UV segmentation
- SMPLX correspondence
- learned semantic prediction

---

# rigidity_score

Defines motion flexibility:

```text
0 → rigid
1 → highly dynamic
```

Usage:

- adaptive temporal regularization
- motion weighting
- deformation control

---

# dynamic_group

Groups Gaussians into motion clusters.

Useful for:

- cloth regions
- hair regions
- local dynamic refinement

---

# temporal_state

Stores chunk-level temporal information.

Useful for:

- streaming persistence
- temporal continuity
- dynamic memory propagation

---

# Recommended Stage1 Architecture

```text
Multi-view video sequence
    ↓
UV-space temporal feature aggregation
    ↓
Canonical Gaussian avatar
    ↓
Gaussian semantic decomposition
        ├── Body Gaussian
        ├── Cloth Gaussian
        └── Hair Gaussian
    ↓
Motion disentangled deformation
        ├── Body branch
        ├── Cloth branch
        └── Hair branch
    ↓
Chunk-wise temporal refinement
    ↓
4D Gaussian avatar rendering
```

---

# Stage1 Experimental Goal

Stage1 should validate:

- temporal Gaussian persistence
- semantic-aware motion decomposition
- stable clothed human dynamics
- temporally consistent novel-view rendering

NOT cross-identity generalization.

---

# Recommended Evaluation

## Reconstruction Metrics

Evaluate:

- PSNR
- SSIM
- LPIPS

for:

- novel-view rendering
- dynamic video rendering

---

# Temporal Metrics

Additional dynamic evaluation:

- temporal LPIPS
- video consistency
- frame flickering
- Gaussian persistence stability

---

# Key Ablation Studies

## Ablation 1

Semantic Gaussian decomposition:

- with / without semantic categories

---

## Ablation 2

Motion constraint decoupling:

- shared constraints
- separated constraints

---

## Ablation 3

Motion disentanglement:

- shared deformation branch
- separated deformation branches

---

## Ablation 4

Chunk-wise streaming:

- global temporal modeling
- streaming chunk modeling

---

# Future Extension

Stage1 provides the foundation for:

- generalized dynamic avatars
- cross-identity modeling
- physics-guided cloth simulation
- hybrid neural-simulation avatar systems

Future work may integrate:

- differentiable cloth simulation
- physics engines
- neural deformation priors
- controllable garment dynamics

---

# Final Goal

The final objective of DLHM is:

> Feed-forward persistent semantic-aware 4D Gaussian avatar modeling with realistic clothed human dynamics and temporally stable novel-view rendering.