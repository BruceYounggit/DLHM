"""
Rendering loss: L1 + SSIM + LPIPS.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class RenderLoss(nn.Module):
    """
    Combined rendering loss.

    L_render = L1(pred, gt) + (1 - SSIM(pred, gt)) + lpips_weight * LPIPS(pred, gt)
    """

    def __init__(self, lpips_weight: float = 0.5):
        super().__init__()
        self.lpips_weight = lpips_weight
        self._lpips = None   # lazy init to avoid import overhead

    def _get_lpips(self, device):
        if self._lpips is None:
            try:
                import lpips
                self._lpips = lpips.LPIPS(net='vgg').to(device)
                for p in self._lpips.parameters():
                    p.requires_grad_(False)
            except ImportError:
                self._lpips = False   # lpips not available
        return self._lpips

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, V, T, 3, H, W) or (B, 3, H, W)  predicted RGB in [0, 1]
            gt:   same shape as pred
        Returns:
            scalar loss
        """
        pred_flat = pred.reshape(-1, *pred.shape[-3:])   # (N, 3, H, W)
        gt_flat   = gt.reshape(-1, *gt.shape[-3:])

        l1   = F.l1_loss(pred_flat, gt_flat)
        ssim = 1.0 - _ssim(pred_flat, gt_flat)

        loss = l1 + ssim

        lpips_fn = self._get_lpips(pred.device)
        if lpips_fn and self.lpips_weight > 0:
            # LPIPS expects values in [-1, 1]
            p_in = pred_flat * 2 - 1
            g_in = gt_flat * 2 - 1
            loss = loss + self.lpips_weight * lpips_fn(p_in, g_in).mean()

        return loss


def _ssim(pred: torch.Tensor, gt: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Simplified differentiable SSIM."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    kernel = _gaussian_kernel(window_size, 1.5).to(pred.device)
    kernel = kernel.expand(pred.shape[1], 1, window_size, window_size)

    mu1 = F.conv2d(pred, kernel, groups=pred.shape[1], padding=window_size//2)
    mu2 = F.conv2d(gt,   kernel, groups=gt.shape[1],   padding=window_size//2)
    mu1_sq, mu2_sq = mu1 ** 2, mu2 ** 2
    mu12 = mu1 * mu2

    sigma1_sq = F.conv2d(pred*pred, kernel, groups=pred.shape[1], padding=window_size//2) - mu1_sq
    sigma2_sq = F.conv2d(gt*gt,     kernel, groups=gt.shape[1],   padding=window_size//2) - mu2_sq
    sigma12   = F.conv2d(pred*gt,   kernel, groups=pred.shape[1], padding=window_size//2) - mu12

    num = (2*mu12 + C1) * (2*sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    return (num / den.clamp(min=1e-8)).mean()


def _gaussian_kernel(size: int, sigma: float) -> torch.Tensor:
    coords = torch.arange(size).float() - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return (g.unsqueeze(0) * g.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
