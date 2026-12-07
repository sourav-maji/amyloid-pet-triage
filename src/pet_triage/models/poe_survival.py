"""Unified 3-expert Product-of-Experts discrete-time survival model."""

from __future__ import annotations

import torch
import torch.nn as nn

from pet_triage.models.experts import ModalityExpert, PriorExpert
from pet_triage.models.fusion import evidential_beta_fusion, poe_gaussian_fusion


def hazards_to_risk(hazards: torch.Tensor) -> torch.Tensor:
    """Convert discrete hazards h_k [B, K] into cumulative conversion risk F(k) = 1 - S(k)."""
    surv = torch.cumprod(1.0 - hazards.clamp(1e-6, 1.0 - 1e-6), dim=-1)
    return 1.0 - surv


class PoESurvivalModel(nn.Module):
    """Availability-robust 3-expert discrete-time survival model."""

    def __init__(
        self,
        clinical_dim: int,
        mri_dim: int,
        pet_dim: int,
        hidden_dim: int = 64,
        num_intervals: int = 6,
        dropout: float = 0.15,
        fusion_mode: str = "poe",
    ) -> None:
        super().__init__()
        self.num_intervals = num_intervals
        self.hidden_dim = hidden_dim
        self.fusion_mode = fusion_mode

        self.clinical_expert = ModalityExpert(clinical_dim, hidden_dim, num_intervals, dropout)
        self.mri_expert = ModalityExpert(mri_dim, hidden_dim, num_intervals, dropout)
        self.pet_expert = ModalityExpert(pet_dim, hidden_dim, num_intervals, dropout)
        self.prior_expert = PriorExpert(num_intervals=num_intervals)

    def encode_experts(
        self,
        x_clinical: torch.Tensor,
        x_mri: torch.Tensor,
        x_pet: torch.Tensor,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Run all three modality encoders independently."""
        return {
            "clinical": self.clinical_expert(x_clinical),
            "mri": self.mri_expert(x_mri),
            "pet": self.pet_expert(x_pet),
        }

    def fuse(
        self,
        expert_outputs: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse any subset specified by mask [B, 3] for (clinical, mri, pet)."""
        batch_size = mask.shape[0]
        prior_mu, prior_tau = self.prior_expert(batch_size)
        mus = [expert_outputs[k][0] for k in ("clinical", "mri", "pet")]
        taus = [expert_outputs[k][1] for k in ("clinical", "mri", "pet")]

        if self.fusion_mode == "evidential":
            return evidential_beta_fusion(mus, taus, prior_mu, prior_tau, mask)
        return poe_gaussian_fusion(mus, taus, prior_mu, prior_tau, mask)

    def forward(
        self,
        x_clinical: torch.Tensor,
        x_mri: torch.Tensor,
        x_pet: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute fused survival predictions and individual expert outputs."""
        experts = self.encode_experts(x_clinical, x_mri, x_pet)
        hazards, mu_fused, tau_fused = self.fuse(experts, mask)
        risk = hazards_to_risk(hazards)

        return {
            "hazards": hazards,
            "risk": risk,
            "mu_fused": mu_fused,
            "tau_fused": tau_fused,
            "mu_clinical": experts["clinical"][0],
            "tau_clinical": experts["clinical"][1],
            "emb_clinical": experts["clinical"][2],
            "mu_mri": experts["mri"][0],
            "tau_mri": experts["mri"][1],
            "emb_mri": experts["mri"][2],
            "mu_pet": experts["pet"][0],
            "tau_pet": experts["pet"][1],
            "emb_pet": experts["pet"][2],
        }
