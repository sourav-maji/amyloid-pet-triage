"""Four training losses for availability-robust, calibrated survival prediction."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from pet_triage.models.poe_survival import PoESurvivalModel, hazards_to_risk


def discrete_survival_nll(
    hazards: torch.Tensor,
    last_interval: torch.Tensor,
    event: torch.Tensor,
) -> torch.Tensor:
    """Unweighted discrete-time survival negative log-likelihood keeping censored subjects.

    Args:
        hazards: [B, K] predicted interval hazards in (0, 1)
        last_interval: [B] integer in 1..K
        event: [B] 1.0 if AD occurred in last_interval, 0.0 if censored
    """
    bsz, num_intervals = hazards.shape
    device = hazards.device
    k_idx = torch.arange(1, num_intervals + 1, device=device).unsqueeze(0).expand(bsz, -1)
    li = last_interval.unsqueeze(1)

    # Intervals up to last_interval are observed
    obs_mask = (k_idx <= li).float()
    targets = ((k_idx == li) & (event.unsqueeze(1) > 0.5)).float()

    h = hazards.clamp(1e-6, 1.0 - 1e-6)
    bce = -(targets * torch.log(h) + (1.0 - targets) * torch.log(1.0 - h))
    per_patient = (bce * obs_mask).sum(dim=1) / obs_mask.sum(dim=1).clamp_min(1.0)
    return per_patient.mean()


def _sample_random_subsets(observed_mask: torch.Tensor) -> torch.Tensor:
    """Sample a random non-empty subset S <= A_i for each row in the batch."""
    bsz, n_mod = observed_mask.shape
    device = observed_mask.device
    keep = (torch.rand((bsz, n_mod), device=device) > 0.45).float() * observed_mask

    # Ensure every row retains at least one actually observed modality
    empty = keep.sum(dim=1) == 0
    if empty.any():
        # Pick the first available modality deterministically or randomly among observed
        probs = observed_mask[empty] / observed_mask[empty].sum(dim=1, keepdim=True).clamp_min(1.0)
        chosen = torch.multinomial(probs, num_samples=1)
        fallback = torch.zeros_like(keep[empty])
        fallback.scatter_(1, chosen, 1.0)
        keep[empty] = fallback
    return keep


def subset_consistency_loss(
    model: PoESurvivalModel,
    experts: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    observed_mask: torch.Tensor,
    teacher_hazards: torch.Tensor,
    n_subsets: int = 2,
) -> torch.Tensor:
    """Force masked-subset predictions to match stop-gradient full-observed teacher."""
    teacher = teacher_hazards.detach().clamp(1e-6, 1.0 - 1e-6)
    total = torch.tensor(0.0, device=observed_mask.device)

    for _ in range(max(n_subsets, 1)):
        sub_mask = _sample_random_subsets(observed_mask)
        sub_hazards, _, _ = model.fuse(experts, sub_mask)
        sub_h = sub_hazards.clamp(1e-6, 1.0 - 1e-6)
        # Symmetric/forward Bernoulli KL over intervals
        kl = teacher * torch.log(teacher / sub_h) + (1.0 - teacher) * torch.log((1.0 - teacher) / (1.0 - sub_h))
        total = total + kl.mean()

    return total / max(n_subsets, 1)


def modality_balance_loss(
    experts: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    observed_mask: torch.Tensor,
    last_interval: torch.Tensor,
    event: torch.Tensor,
) -> torch.Tensor:
    """Single-expert discrete survival likelihoods so MRI/PET experts stay predictive alone."""
    total = torch.tensor(0.0, device=observed_mask.device)
    active_count = 0

    for idx, name in enumerate(("clinical", "mri", "pet")):
        mod_obs = observed_mask[:, idx] > 0.5
        if not mod_obs.any():
            continue
        mu_m, tau_m, _ = experts[name]
        var_m = 1.0 / tau_m.clamp_min(1e-6)
        h_m = torch.sigmoid(mu_m / torch.sqrt(1.0 + (math.pi / 8.0) * var_m))
        total = total + discrete_survival_nll(h_m[mod_obs], last_interval[mod_obs], event[mod_obs])
        active_count += 1

    return total / max(active_count, 1)


def ipcw_brier_24m_loss(
    hazards: torch.Tensor,
    y_24m: torch.Tensor,
    ipcw_24m: torch.Tensor,
    known_24m: torch.Tensor,
    landmark_interval: int = 4,
) -> torch.Tensor:
    """24-month IPCW Brier score calibration penalty (landmark_interval=4 for 4*6m=24m)."""
    valid = (known_24m > 0.5) & (ipcw_24m > 0)
    if not valid.any():
        return torch.tensor(0.0, device=hazards.device)

    risk_24m = hazards_to_risk(hazards)[:, landmark_interval - 1]
    sq_err = (risk_24m[valid] - y_24m[valid]) ** 2
    w = ipcw_24m[valid]
    return (w * sq_err).sum() / w.sum().clamp_min(1e-6)


def compute_total_loss(
    model: PoESurvivalModel,
    batch: dict[str, torch.Tensor],
    lambda_consistency: float = 0.5,
    lambda_balance: float = 0.3,
    lambda_calibration: float = 1.0,
    min_subsets_per_step: int = 2,
    landmark_interval: int = 4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the 4-term training objective and return scalar logs."""
    experts = model.encode_experts(batch["clinical"], batch["mri"], batch["pet"])
    mask = batch["mask"]
    hazards, _, _ = model.fuse(experts, mask)

    l_surv = discrete_survival_nll(hazards, batch["last_interval"], batch["event"])
    l_cons = subset_consistency_loss(
        model,
        experts,
        mask,
        hazards,
        n_subsets=min_subsets_per_step,
    )
    l_bal = modality_balance_loss(experts, mask, batch["last_interval"], batch["event"])
    l_cal = ipcw_brier_24m_loss(
        hazards,
        batch["y_24m"],
        batch["ipcw_24m"],
        batch["known_24m"],
        landmark_interval=landmark_interval,
    )

    total = l_surv + lambda_consistency * l_cons + lambda_balance * l_bal + lambda_calibration * l_cal
    logs = {
        "total": float(total.item()),
        "surv": float(l_surv.item()),
        "consistency": float(l_cons.item()),
        "balance": float(l_bal.item()),
        "calibration": float(l_cal.item()),
    }
    return total, logs
