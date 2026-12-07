"""Modality-specific hazard experts outputting (mu_{m,k}, tau_{m,k}) + learned prior."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityExpert(nn.Module):
    """Encodes a single modality into discrete-time hazard logits (mu) and precisions (tau)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_intervals: int = 6,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hidden_dim, num_intervals)
        self.raw_tau_head = nn.Linear(hidden_dim, num_intervals)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mu [B, K], tau > 0 [B, K], embedding [B, H])."""
        emb = self.encoder(x)
        mu = self.mu_head(emb)
        # Keep precisions strictly positive and bounded for numerical stability
        tau = F.softplus(self.raw_tau_head(emb)) + 1e-3
        return mu, tau, emb


class PriorExpert(nn.Module):
    """Always-present learned prior expert (mu_0, tau_0) for sparse inputs."""

    def __init__(self, num_intervals: int = 6) -> None:
        super().__init__()
        self.mu_0 = nn.Parameter(torch.full((1, num_intervals), -2.2))
        self.raw_tau_0 = nn.Parameter(torch.zeros(1, num_intervals))

    def forward(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return prior (mu_0 [B, K], tau_0 [B, K])."""
        tau_0 = F.softplus(self.raw_tau_0) + 1e-3
        return self.mu_0.expand(batch_size, -1), tau_0.expand(batch_size, -1)
