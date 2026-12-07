"""Lightweight 3D brain MRI encoder hook + saliency map utility for Phase 2 imaging."""

from __future__ import annotations

import torch
import torch.nn as nn


class BrainMRI3DEncoder(nn.Module):
    """Compact 3D CNN encoder producing MRI embeddings from preprocessed 3D volumes.

    Designed to plug directly into the MRI expert once raw 3D MRI scans (.nii/.dcm)
    are supplied in Phase 2, keeping parameter count small for $0 CPU inference.
    """

    def __init__(self, in_channels: int = 1, embedding_dim: int = 32) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(16),
            nn.GELU(),
            nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.GELU(),
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool3d(1),
        )
        self.proj = nn.Linear(64, embedding_dim)

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        """Encode 3D MRI tensor [B, 1, D, H, W] -> [B, embedding_dim]."""
        h = self.features(volume).flatten(1)
        return self.proj(h)


def compute_3d_saliency(
    encoder: BrainMRI3DEncoder,
    head: nn.Module,
    volume: torch.Tensor,
) -> torch.Tensor:
    """Compute smooth input-gradient saliency map [B, 1, D, H, W] for explainability."""
    vol = volume.detach().clone().requires_grad_(True)
    emb = encoder(vol)
    score = head(emb).sum()
    score.backward()
    grad = vol.grad.detach().abs()
    flat_max = grad.flatten(1).max(dim=1).values.view(-1, 1, 1, 1, 1).clamp_min(1e-8)
    return grad / flat_max
