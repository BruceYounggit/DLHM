# direction.md
# DLHM Residual Gaussian Direction
# Persistent + Adaptive Feed-Forward 4D Gaussian Avatar

---

# Core Problem

Current DLHM uses a fully fixed UV-topology Gaussian representation.

The number and spatial distribution of Gaussians are entirely determined by the SMPL-X UV layout:

- UV 256 → ~7.8k Gaussians
- UV 512 → ~31k Gaussians

All Gaussians remain persistent throughout training and inference.

Even low-opacity Gaussians:

- remain in memory
- participate in deformation
- receive gradients

There is currently:

- no densification
- no pruning
- no adaptive allocation
- no topology refinement

This causes several major limitations:

1. UV area does not match 3D detail complexity
2. High-frequency regions are under-represented
3. Generalization relies on scale/opacity compensation
4. Cross-identity rendering becomes over-smoothed
5. Temporal deformation becomes pose-dependent

The current DLHM representation behaves more like:

- UV-aligned neural primitive field

rather than:

- adaptive Gaussian representation

---

# Main Direction

The recommended direction is NOT:

- fully dynamic topology learning
- unrestricted Gaussian spawning
- full 3DGS-style densification

These approaches are unstable for dynamic avatars.

Instead, DLHM should evolve into:

# Persistent + Adaptive Gaussian Representation

using:

1. Persistent canonical UV Gaussians
2. Adaptive residual Gaussian refinement

---

# Core Design Principle

Do NOT destroy:

- UV correspondence
- canonical persistence
- semantic consistency
- temporal identity

Instead:

add local adaptive refinement on top of persistent UV Gaussians.

---

# Recommended Architecture

```text
Multi-view inputs
    ↓
UV feature aggregation
    ↓
Persistent canonical UV Gaussians
    ↓
Semantic decomposition
        ├── body
        ├── cloth
        └── hair
    ↓
Residual Gaussian refinement head
    ↓
Merged Gaussian representation
    ↓
Dynamic deformation
    ↓
Rendering