"""
Training entrypoint for D-LHM using PyTorch Lightning.

Usage:
    python -m src.engine.train --config configs/d_lhm_debug.yaml
"""

from __future__ import annotations
import argparse
import os

import pytorch_lightning as pl
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from ..models.d_lhm import DLHM
from ..data.debug_dataset import DebugSingleSequenceDataset
from .vis_callback import VisCallback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/d_lhm_debug.yaml')
    parser.add_argument('--ckpt', default=None, help='Resume from checkpoint')
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)

    # ---- Dataset ----
    train_ds = DebugSingleSequenceDataset(
        data_root=cfg.data.processed_train_dataroot,
        num_frames=cfg.debug.num_frames,
        num_views=cfg.debug.num_views,
        image_size=cfg.debug.image_size,
        split='train',
    )
    val_ds = DebugSingleSequenceDataset(
        data_root=cfg.data.processed_train_dataroot,
        num_frames=cfg.debug.num_frames,
        num_views=cfg.debug.num_views,
        image_size=cfg.debug.image_size,
        split='val',
    )

    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    # ---- Model ----
    model = DLHM(cfg)

    # ---- Callbacks ----
    from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(cfg.logging.output_dir, 'checkpoints'),
        every_n_train_steps=cfg.logging.save_every_n_steps,
        save_top_k=-1,
    )
    lr_cb  = LearningRateMonitor(logging_interval='step')
    vis_cb = VisCallback(
        vis_dir='DLHM/results',
        run_name=cfg.logging.project_name,
        every_n_steps=cfg.logging.val_every_n_steps,
    )

    # ---- Logger ----
    logger = None
    if cfg.logging.use_wandb:
        try:
            from pytorch_lightning.loggers import WandbLogger
            logger = WandbLogger(project=cfg.logging.project_name)
        except Exception as e:
            print(f"[WARN] W&B logger failed: {e}. Using TensorBoard.")

    if logger is None:
        from pytorch_lightning.loggers import TensorBoardLogger
        logger = TensorBoardLogger(save_dir=cfg.logging.output_dir)

    # ---- Trainer ----
    trainer = pl.Trainer(
        max_steps=cfg.training.max_steps,
        precision=cfg.training.precision,
        logger=logger,
        callbacks=[ckpt_cb, lr_cb, vis_cb],
        log_every_n_steps=cfg.logging.log_every_n_steps,
        val_check_interval=cfg.logging.val_every_n_steps,
        accelerator='gpu',
        devices=1,
    )

    trainer.fit(model, train_dl, val_dl, ckpt_path=args.ckpt)


if __name__ == '__main__':
    main()
