"""
VisCallback: PyTorch Lightning callback that saves GT | rendered | alpha
comparison grids to disk at regular training intervals.

Output path: <vis_dir>/<run_name>/step_{step:06d}_v{view}_t{frame}.png
Grid layout (left-to-right): GT (white-composited), rendered (white-composited), alpha
"""

from __future__ import annotations
import os
from typing import Optional

import torch
import torchvision.utils as vutils
import pytorch_lightning as pl


class VisCallback(pl.Callback):
    """
    Args:
        vis_dir:      root directory for saved images (e.g. GDHM/results)
        run_name:     sub-directory name (defaults to 'run')
        every_n_steps: save interval in training steps
        max_views:    how many views to save per step (saves first N views)
        max_frames:   how many frames to save per step
    """

    def __init__(
        self,
        vis_dir: str = 'GDHM/results',
        run_name: str = 'run',
        every_n_steps: int = 500,
        max_views: int = 2,
        max_frames: int = 2,
    ):
        super().__init__()
        self.out_dir      = os.path.join(vis_dir, run_name)
        self.every_n      = every_n_steps
        self.max_views    = max_views
        self.max_frames   = max_frames
        os.makedirs(self.out_dir, exist_ok=True)

    # ------------------------------------------------------------------

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs,
        batch,
        batch_idx: int,
    ):
        step = trainer.global_step
        if step % self.every_n != 0:
            return

        pl_module.eval()
        with torch.no_grad():
            out = pl_module(batch)

        self._save_grid(out, batch, step)
        pl_module.train()

    # ------------------------------------------------------------------

    def _save_grid(self, out, batch, step: int):
        rendered    = out['rendered']      # (B, V, T, 3, H, W)
        rendered_m  = out['rendered_mask'] # (B, V, T, 1, H, W)
        gt_images   = batch['images']      # (B, V, T, 3, H, W)
        gt_masks    = batch['masks']       # (B, V, T, 1, H, W)

        n_views  = min(self.max_views,  rendered.shape[1])
        n_frames = min(self.max_frames, rendered.shape[2])

        for v in range(n_views):
            for t in range(n_frames):
                # White-composite GT
                gt_comp = (
                    gt_images[0, v, t] * gt_masks[0, v, t] +
                    (1.0 - gt_masks[0, v, t])
                ).clamp(0, 1)   # (3, H, W)

                # White-composite rendered
                pred_comp = (
                    rendered[0, v, t] + (1.0 - rendered_m[0, v, t])
                ).clamp(0, 1)  # (3, H, W)

                # GT mask and rendered alpha side-by-side to diagnose alignment
                gt_mask_vis  = gt_masks[0, v, t].expand(3, -1, -1).clamp(0, 1)
                rendered_alpha = rendered_m[0, v, t].expand(3, -1, -1).clamp(0, 1)

                # 4-panel grid: GT | render_img | GT_mask | rendered_alpha
                grid = torch.stack([gt_comp, pred_comp, gt_mask_vis, rendered_alpha])
                fname = f'step_{step:06d}_v{v}_t{t}.png'
                vutils.save_image(
                    grid,
                    os.path.join(self.out_dir, fname),
                    nrow=4, padding=4, pad_value=0.5,
                )
