"""Precision-weighted Product-of-Experts (PoE) and Evidential Beta fusion."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def poe_gaussian_fusion(
    expert_mus: list[torch.Tensor],
    expert_taus: list[torch.Tensor],
    prior_mu: torch.Tensor,
    prior_tau: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse observed Gaussian hazard experts via precision-weighted Product-of-Experts.

    Args:
        expert_mus: list of M tensors [B, K]
        expert_taus: list of M tensors [B, K] (strictly positive)
        prior_mu: [B, K]
        prior_tau: [B, K]
        mask: binary availability [B, M]

    Returns:
        hazards: probit-approximated hazard probabilities [B, K] in (0, 1)
        mu_fused: fused posterior mean logit [B, K]
        tau_fused: fused posterior precision [B, K]
    """
    tau_total = prior_tau.clone()
    weighted_mu = prior_tau * prior_mu

    for idx, (mu_m, tau_m) in enumerate(zip(expert_mus, expert_taus)):
        m_mask = mask[:, idx : idx + 1]  # [B, 1]
        tau_obs = tau_m * m_mask
        tau_total = tau_total + tau_obs
        weighted_mu = weighted_mu + tau_obs * mu_m

    mu_fused = weighted_mu / tau_total.clamp_min(1e-6)
    var_fused = 1.0 / tau_total.clamp_min(1e-6)
    # Probit approximation scales down extreme logits when posterior uncertainty is high
    probit_logit = mu_fused / torch.sqrt(1.0 + (math.pi / 8.0) * var_fused)
    hazards = torch.sigmoid(probit_logit)
    return hazards, mu_fused, tau_total


def evidential_beta_fusion(
    expert_mus: list[torch.Tensor],
    expert_taus: list[torch.Tensor],
    prior_mu: torch.Tensor,
    prior_tau: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Beta-evidence fusion alternative for ablation comparisons against Gaussian PoE.

    Maps each expert's (mu, tau) to positive Beta pseudo-counts (alpha, beta) and
    combines observed evidence additively onto the learned prior evidence.
    """
    prior_prob = torch.sigmoid(prior_mu)
    alpha_total = 1.0 + prior_tau * prior_prob
    beta_total = 1.0 + prior_tau * (1.0 - prior_prob)

    for idx, (mu_m, tau_m) in enumerate(zip(expert_mus, expert_taus)):
        m_mask = mask[:, idx : idx + 1]
        p_m = torch.sigmoid(mu_m)
        strength = F.softplus(tau_m) * m_mask
        alpha_total = alpha_total + strength * p_m
        beta_total = beta_total + strength * (1.0 - p_m)

    total_evidence = (alpha_total + beta_total).clamp_min(1e-6)
    hazards = (alpha_total / total_evidence).clamp(1e-5, 1.0 - 1e-5)
    mu_equiv = torch.logit(hazards)
    return hazards, mu_equiv, total_evidence
