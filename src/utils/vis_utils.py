"""
Visualization utilities for GDHM overfit and training scripts.

Provides:
  save_vis_grid()    — per-step comparison grid (GT input / GT white-bg / Pred white-bg / |Diff|×3)
  save_loss_curve()  — loss + fg-PSNR plot vs iteration
"""

from __future__ import annotations
import os
from typing import List, Dict

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_uint8(tensor: torch.Tensor) -> np.ndarray:
    """(3,H,W) float[0,1] → (H,W,3) uint8."""
    return (tensor.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def _label(arr: np.ndarray, text: str, font_size: int = 13) -> np.ndarray:
    """Overlay text on top-left of (H,W,3) uint8 array."""
    img  = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    draw.text((4, 3), text, fill=(255, 255, 0), font=font)
    return np.array(img)


# ── Projection diagnostic ─────────────────────────────────────────────────

def save_projection_diagnostic(batch: dict, out_dir: str, posed_means: torch.Tensor = None):
    """
    Save per-view diagnostic image.

    Shows GT image with:
      - Green mask overlay + green cross at GT mask centroid
      - Red dots: posed Gaussian means projected to image (if posed_means provided)

    Args:
        batch:        model input batch (images, masks, Ks, viewmats)
        out_dir:      output directory
        posed_means:  (B, N_gs, 3) or (N_gs, 3) world-space Gaussian positions after LBS

    Saved to: {out_dir}/vis/projection_check.png
    """
    from PIL import Image, ImageDraw

    images   = batch['images'][0, :, 0]    # (V, 3, H, W)
    masks    = batch['masks'][0, :, 0]     # (V, 1, H, W)
    Ks       = batch['Ks'][0]              # (V, 3, 3)
    c2w_gl   = batch['viewmats'][0]        # (V, 4, 4)  c2w OpenGL

    # Convert OpenGL c2w → OpenCV w2c for projection
    c2w_cv = c2w_gl.clone()
    c2w_cv[..., :3, 1:3] *= -1            # flip Y and Z columns → OpenCV c2w
    # w2c: (V, 4, 4)
    w2c = torch.zeros_like(c2w_cv)
    w2c[..., :3, :3] = c2w_cv[..., :3, :3].transpose(-1, -2)
    w2c[..., :3, 3]  = -(c2w_cv[..., :3, :3].transpose(-1, -2) @ c2w_cv[..., :3, 3:4])[..., 0]
    w2c[..., 3, 3]   = 1.0

    V, _, H, W = images.shape

    # Subsample Gaussians for projection (avoid overplotting)
    proj_pts = None
    if posed_means is not None:
        pts = posed_means
        if pts.dim() == 3:
            pts = pts[0]                   # (N_gs, 3)
        pts = pts.cpu()
        # Subsample to at most 2000 points for clarity
        if pts.shape[0] > 2000:
            idx = torch.randperm(pts.shape[0])[:2000]
            pts = pts[idx]
        proj_pts = pts                     # (N, 3) world space

    rows = []
    for v in range(V):
        img_np  = _to_uint8(images[v])
        msk_np  = (masks[v, 0].cpu().numpy() > 0.5).astype(np.uint8)
        K_v     = Ks[v].cpu().numpy()      # (3, 3)
        w2c_v   = w2c[v].cpu().numpy()     # (4, 4)

        # GT mask centroid
        ys, xs = np.where(msk_np)
        gt_cx = float(xs.mean()) if len(ys) > 0 else -1
        gt_cy = float(ys.mean()) if len(ys) > 0 else -1

        img_pil = Image.fromarray(img_np).convert('RGBA')

        # Semi-transparent green mask overlay
        green     = Image.new('RGBA', img_pil.size, (0, 200, 0, 0))
        green_a   = Image.fromarray((msk_np * 60).astype(np.uint8), 'L')
        green.putalpha(green_a)
        img_pil   = Image.alpha_composite(img_pil, green).convert('RGB')

        draw = ImageDraw.Draw(img_pil)

        # GT centroid cross (green)
        if gt_cx >= 0:
            r = 6
            draw.line([(gt_cx - r, gt_cy), (gt_cx + r, gt_cy)], fill=(0, 255, 0), width=2)
            draw.line([(gt_cx, gt_cy - r), (gt_cx, gt_cy + r)], fill=(0, 255, 0), width=2)

        # Project posed Gaussian means (red dots)
        if proj_pts is not None:
            pts_np = proj_pts.numpy()                   # (N, 3)
            ones   = np.ones((pts_np.shape[0], 1))
            pts_h  = np.concatenate([pts_np, ones], axis=1)  # (N, 4)
            # Camera space
            p_cam  = (w2c_v @ pts_h.T).T               # (N, 4)
            z      = p_cam[:, 2]
            front  = z > 0.01                           # only points in front of camera
            p_cam  = p_cam[front]
            z      = z[front]
            # Project: [u, v] = K @ (p_cam[:3] / z)
            p_img  = (K_v @ (p_cam[:, :3] / z[:, None]).T).T  # (N, 3)
            u, v_coord = p_img[:, 0], p_img[:, 1]
            # Draw small red circles
            for ui, vi in zip(u, v_coord):
                ui, vi = float(ui), float(vi)
                if 0 <= ui < W and 0 <= vi < H:
                    draw.ellipse([(ui - 1.5, vi - 1.5), (ui + 1.5, vi + 1.5)],
                                 fill=(255, 0, 0))

            # Compute projected centroid
            valid_u = u[(u >= 0) & (u < W) & (v_coord >= 0) & (v_coord < H)]
            valid_v = v_coord[(u >= 0) & (u < W) & (v_coord >= 0) & (v_coord < H)]
            if len(valid_u) > 0:
                pcx, pcy = float(valid_u.mean()), float(valid_v.mean())
                rp = 6
                draw.line([(pcx - rp, pcy), (pcx + rp, pcy)], fill=(255, 0, 0), width=2)
                draw.line([(pcx, pcy - rp), (pcx, pcy + rp)], fill=(255, 0, 0), width=2)
                label = (f"v{v}: GT=({gt_cx:.0f},{gt_cy:.0f}) "
                         f"Pred=({pcx:.0f},{pcy:.0f}) "
                         f"Δ=({gt_cx - pcx:.0f},{gt_cy - pcy:.0f})")
            else:
                label = f"v{v}: GT=({gt_cx:.0f},{gt_cy:.0f}) Pred=off-screen"
        else:
            label = f"v{v}: GT cent=({gt_cx:.0f},{gt_cy:.0f})"

        draw.text((4, 3), label, fill=(255, 255, 0))
        rows.append(np.array(img_pil))

    grid = np.concatenate(rows, axis=1)
    os.makedirs(os.path.join(out_dir, 'vis'), exist_ok=True)
    Image.fromarray(grid).save(os.path.join(out_dir, 'vis', 'projection_check.png'))


# ── SMPL-X Wireframe ──────────────────────────────────────────────────────────

def _compute_posed_smplx_mesh(smplx_utils, smplx_params_t, device):
    """
    Compute full SMPL-X mesh vertices in world space (after LBS) for a single frame.

    Tries the smplx model first; falls back to direct NPZ-based LBS computation
    (uses J_regressor, kintree_table, shapedirs from SMPLX_NEUTRAL.npz).

    Args:
        smplx_utils:    SMPLXUtils instance (with _model, _v_template, _weights, _f)
        smplx_params_t: dict of (1, D) or (D,) tensors for one frame
        device:         target device

    Returns:
        verts_world: (V, 3) numpy float32 — posed vertices in world space
        faces:       (F, 3) numpy int64   — mesh triangle indices
        success:     bool
    """
    import numpy as np

    # Extract params as (1, D) cpu tensors (flatten 2D→1D for body_pose etc.)
    def _extract(key, dim):
        if key in smplx_params_t:
            v = smplx_params_t[key].cpu().float()
            # Flatten 2D arrays like body_pose (21,3) → (63,)
            if v.dim() == 2 and v.shape[1] == 3 and dim > 3:
                v = v.flatten()
            if v.dim() == 0:
                v = v.unsqueeze(0)
            if v.dim() == 1:
                v = v.unsqueeze(0)
            return v[..., :dim]
        return torch.zeros(1, dim)

    betas        = _extract('betas', 10)           # (1, 10)
    body_pose    = _extract('body_pose', 63)       # (1, 63)
    global_orient = _extract('global_orient', 3)   # (1, 3)
    transl       = _extract('transl', 3)           # (1, 3)

    faces = smplx_utils._f
    if faces is None or smplx_utils._v_template is None or smplx_utils._weights is None:
        return None, None, False
    faces = faces.astype(np.int64)

    # ── Try smplx model first ────────────────────────────────────────────────
    model = smplx_utils._model
    if model is not None:
        try:
            model = model.cpu()
            kwargs = {}
            for k, shape in [('betas', (1,10)), ('body_pose', (1,63)),
                             ('global_orient', (1,3)), ('transl', (1,3)),
                             ('expression', (1,10)), ('jaw_pose', (1,3)),
                             ('left_hand_pose', (1,45)), ('right_hand_pose', (1,45))]:
                kwargs[k] = _extract(k, shape[1])
            with torch.no_grad():
                out = model(**kwargs)
            verts_world = out.vertices[0].cpu().numpy().astype(np.float32)
            return verts_world, faces, True
        except Exception as e:
            print(f"[INFO] smplx model forward failed ({e}), using NPZ fallback…")

    # ── NPZ fallback: compute LBS directly ───────────────────────────────────
    try:
        smplx_npz_path = smplx_utils.smplx_path
        if not smplx_npz_path.endswith('.npz'):
            import os
            smplx_npz_path = os.path.join(
                smplx_npz_path, f'SMPLX_{smplx_utils.gender.upper()}.npz')
        npz = np.load(smplx_npz_path, allow_pickle=True)

        v_template  = torch.from_numpy(npz['v_template'].astype(np.float32))  # (V, 3)
        shapedirs   = torch.from_numpy(npz['shapedirs'].astype(np.float32))   # (V, 3, D_beta)
        J_reg       = torch.from_numpy(npz['J_regressor'].astype(np.float32)) # (J, V)
        kintree     = torch.from_numpy(npz['kintree_table'].astype(np.int64)) # (2, J)
        parents     = kintree[0]  # first row = parent indices
        weights_npz = torch.from_numpy(npz['weights'].astype(np.float32))     # (V, J)
        J = J_reg.shape[0]       # 55 joints
        V = v_template.shape[0]  # 10475 verts
        num_betas = min(betas.shape[1], shapedirs.shape[2])
        B = 1

        # Shape blendshapes: v_shaped = v_template + shapedirs @ betas
        shapedirs_b = shapedirs[:, :, :num_betas]                   # (V, 3, num_betas)
        v_shaped = v_template + (shapedirs_b @ betas[0, :num_betas].unsqueeze(-1)).squeeze(-1)  # (V, 3)

        # Joint positions from shaped vertices
        J_tpose = J_reg @ v_shaped  # (J, 3)
        J_tpose = J_tpose.unsqueeze(0)  # (1, J, 3)

        # Build pose rotation matrices
        full_pose = torch.cat([global_orient, body_pose], dim=1)  # (1, 66)
        from src.utils.lbs import batch_rodrigues
        pose_mat = batch_rodrigues(full_pose.view(-1, 3)).view(B, -1, 3, 3)  # (1, 22, 3, 3)

        # Build joint transforms (same as _lbs_joints_transform but on CPU)
        K_pose = pose_mat.shape[1]
        T_local = torch.zeros(B, J, 4, 4)
        T_local[:, :, 3, 3] = 1.0
        T_local[:, :K_pose, :3, :3] = pose_mat
        T_local[:, 0, :3, 3] = J_tpose[:, 0] + transl        # root
        for j in range(1, J):
            par = parents[j].item()
            T_local[:, j, :3, 3] = J_tpose[:, j] - J_tpose[:, par]

        # Chain transforms
        A = torch.zeros_like(T_local)
        A[:, 0] = T_local[:, 0]
        for j in range(1, J):
            par = parents[j].item()
            A[:, j] = A[:, par] @ T_local[:, j]

        # Rest transforms (identity rotations)
        T_rest = T_local.clone()
        T_rest[:, :K_pose, :3, :3] = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(B, K_pose, 3, 3)
        T_rest[:, 0, :3, 3] = J_tpose[:, 0]    # no transl in rest
        A_rest = torch.zeros_like(T_rest)
        A_rest[:, 0] = T_rest[:, 0]
        for j in range(1, J):
            par = parents[j].item()
            A_rest[:, j] = A_rest[:, par] @ T_rest[:, j]

        # Relative transforms A_rel = A @ A_rest^{-1}
        BJ = B * J
        A_flat = A.view(BJ, 4, 4)
        Arest_flat = A_rest.view(BJ, 4, 4)
        A_rel_flat = torch.linalg.solve(
            Arest_flat.transpose(-1, -2), A_flat.transpose(-1, -2)
        ).transpose(-1, -2)
        A_rel = A_rel_flat.view(B, J, 4, 4)

        # Apply LBS to all mesh vertices
        # Blend transforms: (B=1, V, 4, 4) = sum_j weights[v,j] * A_rel[j]
        w = weights_npz.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # (1, V, J, 1, 1)
        T_blend = (w * A_rel.unsqueeze(1)).sum(dim=2)  # (1, V, 4, 4)

        ones = torch.ones(B, V, 1)
        v_h = torch.cat([v_shaped.unsqueeze(0), ones], dim=-1).unsqueeze(-1)  # (1, V, 4, 1)
        posed = (T_blend @ v_h).squeeze(-1)[..., :3]  # (1, V, 3)

        verts_world = posed[0].cpu().numpy().astype(np.float32)
        return verts_world, faces, True
    except Exception as e:
        import traceback
        print(f"[WARN] NPZ fallback LBS failed: {e}")
        traceback.print_exc()
        return None, None, False


def _render_smplx_silhouette(verts_world, faces, K_np, w2c_np, H, W):
    """
    Project SMPL-X mesh and render a FILLED silhouette (white on black).

    Rasterizes filled triangles for every Nth face, producing a binary-mask-like
    image that can be directly compared with GT mask column.

    Args:
        verts_world: (V, 3) numpy  world-space vertices (posed)
        faces:       (F, 3) numpy  triangle indices
        K_np:        (3, 3) numpy  intrinsics
        w2c_np:      (4, 4) numpy  world-to-camera
        H, W:        canvas size

    Returns:
        (H, W, 3) uint8 numpy array — black bg with white filled silhouette
    """
    import numpy as np

    canvas = np.zeros((H, W), dtype=np.uint8)

    # Project all vertices
    ones = np.ones((verts_world.shape[0], 1), dtype=np.float32)
    pts_h = np.concatenate([verts_world, ones], axis=1)
    p_cam = (w2c_np @ pts_h.T).T
    z = p_cam[:, 2]
    front = z > 0.01
    if not front.any():
        return np.stack([canvas, canvas, canvas], axis=-1)

    uv = np.full((verts_world.shape[0], 2), -1.0, dtype=np.float32)
    front_idx = np.where(front)[0]
    uv_f = (K_np @ (p_cam[front, :3] / z[front, None]).T).T
    uv[front_idx, 0] = uv_f[:, 0]
    uv[front_idx, 1] = uv_f[:, 1]

    # Draw filled triangles (every 4th face for dense silhouette)
    from PIL import Image, ImageDraw
    canvas_pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(canvas_pil)

    for fi in range(0, faces.shape[0], 4):
        tri = faces[fi]
        pts = [(float(uv[i, 0]), float(uv[i, 1])) for i in tri]
        # Skip if any vertex is off-screen
        if any(p[0] < -W or p[0] > 2*W or p[1] < -H or p[1] > 2*H for p in pts):
            continue
        draw.polygon(pts, fill=255)

    mask = np.array(canvas_pil)
    return np.stack([mask, mask, mask], axis=-1)


# Legacy alias
_render_wireframe_on_black = _render_smplx_silhouette


# ── Grid ─────────────────────────────────────────────────────────────────────

def save_vis_grid(
    step: int,
    out_dir: str,
    pred_rgbs: torch.Tensor,    # (B, V, 3, H, W)  or  (V, 3, H, W)
    pred_masks: torch.Tensor,   # (B, V, 1, H, W)  or  (V, 1, H, W)
    gt_rgbs: torch.Tensor,      # same shape
    gt_masks: torch.Tensor,
    stage: int = 1,
    tag: str = '',
    smplx_verts_world = None,   # (V_mesh, 3) numpy  posed SMPL-X vertices
    smplx_faces = None,         # (F, 3) numpy      mesh faces
    Ks: torch.Tensor = None,    # (V, 3, 3)          camera intrinsics
    viewmats: torch.Tensor = None,  # (V, 4, 4)      c2w OpenGL
    subdir: str = 'vis',
):
    """
    Save a per-view comparison grid image.

    Layout (each row = one camera view):
      [ GT input ]  [ GT white-bg ]  [ Pred white-bg ]  [ SMPL-X Wireframe ]

    The 4th column shows the SMPL-X mesh (no learned offsets) projected onto
    the camera view as a white wireframe on black background.  This reveals
    whether the initial body position aligns with GT before any offset learning.

    Saved to: {out_dir}/{subdir}/step_{step:04d}{tag}.png
    """
    # Accept (B,V,...) or (V,...); always work on first batch element
    if pred_rgbs.dim() == 5:
        pred_rgbs, pred_masks = pred_rgbs[0], pred_masks[0]
        gt_rgbs,   gt_masks   = gt_rgbs[0],   gt_masks[0]
    if Ks is not None and Ks.dim() == 3:
        pass  # (V, 3, 3) already flat
    if viewmats is not None and viewmats.dim() == 3:
        pass  # (V, 4, 4) already flat

    V    = pred_rgbs.shape[0]
    rows = []

    # Pre-compute w2c matrices if we have mesh data
    w2c_list = None
    if smplx_verts_world is not None and smplx_faces is not None \
       and Ks is not None and viewmats is not None:
        c2w_cv = viewmats.clone()
        c2w_cv[..., :3, 1:3] *= -1            # OpenGL → OpenCV c2w
        w2c_list = []
        for v in range(V):
            w2c_v = torch.zeros(4, 4)
            R = c2w_cv[v, :3, :3]
            t = c2w_cv[v, :3, 3]
            w2c_v[:3, :3] = R.T
            w2c_v[:3, 3]  = -(R.T @ t)
            w2c_v[3, 3]   = 1.0
            w2c_list.append(w2c_v.cpu().numpy())

    for v in range(V):
        pr = pred_rgbs[v]   # (3,H,W)
        pm = pred_masks[v]  # (1,H,W)
        gr = gt_rgbs[v]
        gm = gt_masks[v]

        gt_wb_t = gr * gm + (1 - gm)                    # tensor, for diff
        gt_inp  = _to_uint8(gr)
        gt_wb   = _to_uint8(gt_wb_t)
        pred_wb = _to_uint8(pr.clamp(0, 1))
        diff    = _to_uint8(
            (pr.clamp(0, 1) - gt_wb_t).abs().clamp(0, 1) * 3
        )

        gt_inp  = _label(gt_inp,  f"GT input  cam{v}")
        gt_wb   = _label(gt_wb,   f"GT white-bg cam{v}")
        pred_wb = _label(pred_wb, f"Pred white-bg cam{v}")

        # 4th column: SMPL-X silhouette (or diff if mesh unavailable)
        if w2c_list is not None:
            H_img, W_img = pr.shape[1], pr.shape[2]
            sil = _render_smplx_silhouette(
                smplx_verts_world, smplx_faces,
                Ks[v].cpu().numpy(), w2c_list[v],
                H_img, W_img,
            )
            sil_label = _label(sil, f"SMPL-X silhouette cam{v}")
            rows.append(np.concatenate([gt_inp, gt_wb, pred_wb, sil_label], axis=1))
        else:
            diff = _label(diff, f"|Diff|×3  cam{v}")
            rows.append(np.concatenate([gt_inp, gt_wb, pred_wb, diff], axis=1))

    grid = np.concatenate(rows, axis=0)

    # Header strip
    W = grid.shape[1]
    strip = np.zeros((28, W, 3), dtype=np.uint8)
    strip_pil = Image.fromarray(strip)
    draw = ImageDraw.Draw(strip_pil)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        font = ImageFont.load_default()
    seq = os.path.basename(out_dir)
    cols = "GT input  |  GT white-bg  |  Pred white-bg  |  SMPL-X silhouette"
    if w2c_list is None:
        cols = "GT input  |  GT white-bg  |  Pred white-bg  |  |Diff|×3"
    draw.text((8, 5), f"Step {step:05d}  |  Stage {stage}  |  {seq}  |  {cols}",
              fill=(255, 255, 255), font=font)
    grid = np.concatenate([np.array(strip_pil), grid], axis=0)

    vis_dir = os.path.join(out_dir, subdir)
    os.makedirs(vis_dir, exist_ok=True)
    fname = f'step_{step:05d}{tag}.png'
    Image.fromarray(grid).save(os.path.join(vis_dir, fname))


# ── Loss curve ────────────────────────────────────────────────────────────────

def save_loss_curve(
    log_rows: List[Dict],
    out_dir: str,
    stage0_ceiling: float = 21.0,
    title: str = '',
):
    """
    Save fg-PSNR + loss curves as PNG with separate subplots per loss group.

    Losses are grouped by semantic category so different magnitudes are visible:
      Row 1: PSNR + SSIM
      Row 2: Image-quality losses (rgb, ssim, mask, lpips)
      Row 3: Temporal losses (vel, accel)
      Row 4: Regularization losses (offset, rigidity_entropy, semantic_*)
      Row 5: Total loss

    Saved to: {out_dir}/vis/loss_curve.png (always under vis/)
    """
    if not log_rows:
        return

    steps = [r['step'] for r in log_rows]
    psnrs = [r['fg_psnr'] for r in log_rows]

    # ------------------------------------------------------------------
    # Loss grouping
    # ------------------------------------------------------------------
    # Standard loss keys + Stage-3 semantic keys (no _loss suffix)
    _known_loss_keys = {'rgb_loss', 'ssim_loss', 'mask_loss', 'vel_loss',
                        'accel_loss', 'offset_loss', 'lpips_loss',
                        'rigidity_entropy', 'sem_entropy', 'sem_smoothness',
                        'body_rig_prior', 'loss'}
    # Exclude non-loss columns that happen to be in log_rows
    _non_loss_keys = {'step', 'window_start', 'seq_id', 'fg_psnr', 'fg_ssim'}
    _non_loss_keys.update({f'psnr_t{t}' for t in range(32)})
    _non_loss_keys.update({f'ssim_t{t}' for t in range(32)})
    all_loss_keys = sorted([k for k in log_rows[0]
                            if k in _known_loss_keys
                            or (k not in _non_loss_keys and (k == 'loss' or k.endswith('_loss')))])

    groups = [
        ('Image Quality', ['rgb_loss', 'ssim_loss', 'mask_loss', 'lpips_loss']),
        ('Temporal',      ['vel_loss', 'accel_loss']),
        ('Regularization', ['offset_loss', 'rigidity_entropy',
                            'sem_entropy', 'sem_smoothness', 'body_rig_prior']),
        ('Total',         ['loss']),
    ]

    # Filter each group to keys actually present in log_rows
    active_groups = []
    for gname, gkeys in groups:
        present = [k for k in gkeys if k in all_loss_keys]
        if present:
            active_groups.append((gname, present))

    # Also detect any extra keys not in predefined groups
    grouped_set = set()
    for _, gkeys in active_groups:
        grouped_set.update(gkeys)
    extra_keys = [k for k in all_loss_keys if k not in grouped_set]
    if extra_keys:
        active_groups.append(('Other', extra_keys))

    n_rows = 1 + len(active_groups)  # PSNR row + one per loss group
    height_per_row = 3.0
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, height_per_row * n_rows),
                             sharex=True)
    if n_rows == 1:
        axes = [axes]
    ax_psnr = axes[0]
    ax_losses = axes[1:]  # one per loss group

    fig.suptitle(title or f'Loss curves — {os.path.basename(out_dir)}', fontsize=14)

    # ------------------------------------------------------------------
    # Row 1: PSNR (mean + per-frame)
    # ------------------------------------------------------------------
    pf_keys = sorted([k for k in log_rows[0] if k.startswith('psnr_t')],
                     key=lambda x: int(x.split('t')[1]))
    ax_psnr.plot(steps, psnrs, 'b-', markersize=0, linewidth=2.5,
                 label='fg-PSNR mean (dB)', zorder=5)
    colors_t = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    for i, tk in enumerate(pf_keys):
        pvals = [r.get(tk, float('nan')) for r in log_rows]
        ax_psnr.plot(steps, pvals, '--', color=colors_t[i % len(colors_t)],
                     markersize=0, linewidth=1.0, label=tk, alpha=0.75)
    ax_psnr.axhline(stage0_ceiling, color='r', linestyle='--', linewidth=1,
                    label=f'ceiling ({stage0_ceiling:.0f} dB)')
    ax_psnr.set_ylabel('PSNR (dB)', fontsize=10)
    ax_psnr.legend(fontsize=7, ncol=3, loc='upper left')
    ax_psnr.grid(True, alpha=0.3)
    y_top = max(max(psnrs) * 1.2, stage0_ceiling * 1.1) if psnrs else 25
    ax_psnr.set_ylim(bottom=0, top=y_top)

    # SSIM on twin axis (top row)
    if 'fg_ssim' in log_rows[0]:
        ssims = [r['fg_ssim'] for r in log_rows]
        ax_ssim = ax_psnr.twinx()
        ax_ssim.plot(steps, ssims, 'r-', markersize=0, linewidth=2.0,
                     label='fg-SSIM', alpha=0.85)
        ax_ssim.set_ylabel('SSIM', color='r', fontsize=10)
        ax_ssim.set_ylim(0, 1.05)
        ax_ssim.tick_params(axis='y', labelcolor='r')

    # ------------------------------------------------------------------
    # Loss rows — one subplot per group
    # ------------------------------------------------------------------
    loss_colors = {
        'rgb_loss':    '#2ca02c', 'ssim_loss':   '#ff7f0e',
        'mask_loss':   '#d62728', 'lpips_loss':  '#e377c2',
        'vel_loss':    '#1f77b4', 'accel_loss':  '#9467bd',
        'offset_loss': '#8c564b', 'rigidity_entropy': '#7f7f7f',
        'sem_entropy': '#17becf', 'sem_smoothness':  '#bcbd22',
        'body_rig_prior': '#e377c2', 'loss':     'k',
    }

    for ax, (gname, gkeys) in zip(ax_losses, active_groups):
        for lk in gkeys:
            vals = [r.get(lk, float('nan')) for r in log_rows]
            c = loss_colors.get(lk, None)
            lw = 2.0 if lk == 'loss' else 1.2
            ls = '-' if lk == 'loss' else '-'
            ax.plot(steps, vals, color=c, linestyle=ls, linewidth=lw,
                    label=lk, alpha=0.85)
        ax.set_ylabel(gname, fontsize=10)
        ax.legend(fontsize=7, ncol=len(gkeys), loc='upper right')
        ax.grid(True, alpha=0.3)
        # Auto-scale: trim outliers for cleaner view
        all_vals = [v for lk in gkeys for v in (r.get(lk, float('nan')) for r in log_rows) if not (v is None or (isinstance(v, float) and (v != v)))]
        if all_vals:
            vmin, vmax = min(all_vals), max(all_vals)
            margin = (vmax - vmin) * 0.15 if vmax > vmin else 0.1 * abs(vmax)
            ax.set_ylim(bottom=max(0, vmin - margin), top=vmax + margin)

    ax_losses[-1].set_xlabel('Iteration', fontsize=10)

    plt.tight_layout()
    os.makedirs(os.path.join(out_dir, 'vis'), exist_ok=True)
    plt.savefig(os.path.join(out_dir, 'vis', 'loss_curve.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)
