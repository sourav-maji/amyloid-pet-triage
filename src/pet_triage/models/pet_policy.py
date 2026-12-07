"""Per-patient 'Who needs an amyloid PET?' predictor and Monte Carlo value simulator."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from pet_triage.eval.metrics import decision_curve_net_benefit
from pet_triage.models.poe_survival import PoESurvivalModel, hazards_to_risk


class PETPredictorNet(nn.Module):
    """Predicts PET expert distribution (mean, log_std) from Clinical + MRI embeddings."""

    def __init__(self, hidden_dim: int = 64, num_intervals: int = 6) -> None:
        super().__init__()
        # Input: clinical_emb (H) + mri_emb (H) + 2 availability flags
        in_dim = hidden_dim * 2 + 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hidden_dim, num_intervals)
        self.log_std_head = nn.Linear(hidden_dim, num_intervals)
        self.raw_tau_head = nn.Linear(hidden_dim, num_intervals)

    def forward(
        self,
        emb_clinical: torch.Tensor,
        emb_mri: torch.Tensor,
        has_clinical: torch.Tensor,
        has_mri: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return predicted (mu_pet_mean, std_pet, tau_pet_hat) [B, K]."""
        c_masked = emb_clinical * has_clinical.unsqueeze(1)
        m_masked = emb_mri * has_mri.unsqueeze(1)
        inp = torch.cat(
            [c_masked, m_masked, has_clinical.unsqueeze(1), has_mri.unsqueeze(1)],
            dim=1,
        )
        h = self.net(inp)
        mu_hat = self.mu_head(h)
        std_hat = torch.exp(self.log_std_head(h).clamp(-4.0, 2.0))
        tau_hat = F.softplus(self.raw_tau_head(h)) + 1e-3
        return mu_hat, std_hat, tau_hat


def train_pet_predictor(
    survival_model: PoESurvivalModel,
    train_loader: DataLoader,
    epochs: int = 30,
    lr: float = 1e-3,
    device: str = "cpu",
) -> PETPredictorNet:
    """Train PETPredictorNet on PET-present training patients using frozen expert outputs."""
    survival_model.eval()
    pet_net = PETPredictorNet(
        hidden_dim=survival_model.hidden_dim,
        num_intervals=survival_model.num_intervals,
    ).to(device)
    optimizer = torch.optim.AdamW(pet_net.parameters(), lr=lr, weight_decay=1e-4)

    # Extract frozen embeddings and target PET expert outputs once
    emb_c_list, emb_m_list, mask_list, target_mu_list, target_tau_list = [], [], [], [], []
    with torch.no_grad():
        for batch in train_loader:
            has_pet = batch["mask"][:, 2] > 0.5
            if not has_pet.any():
                continue
            out = survival_model(
                batch["clinical"].to(device),
                batch["mri"].to(device),
                batch["pet"].to(device),
                batch["mask"].to(device),
            )
            emb_c_list.append(out["emb_clinical"][has_pet])
            emb_m_list.append(out["emb_mri"][has_pet])
            mask_list.append(batch["mask"][has_pet, :2].to(device))
            target_mu_list.append(out["mu_pet"][has_pet])
            target_tau_list.append(out["tau_pet"][has_pet])

    if not emb_c_list:
        return pet_net

    ds = TensorDataset(
        torch.cat(emb_c_list),
        torch.cat(emb_m_list),
        torch.cat(mask_list),
        torch.cat(target_mu_list),
        torch.cat(target_tau_list),
    )
    loader = DataLoader(ds, batch_size=64, shuffle=True)

    pet_net.train()
    for _ in range(epochs):
        for ec, em, cm_mask, t_mu, t_tau in loader:
            # Randomly drop clinical or MRI during training so PET predictor handles {C}, {M}, or {C,M}
            drop = (torch.rand_like(cm_mask) > 0.25).float() * cm_mask
            empty = drop.sum(dim=1) == 0
            if empty.any():
                drop[empty] = cm_mask[empty]

            mu_hat, std_hat, tau_hat = pet_net(ec, em, drop[:, 0], drop[:, 1])
            nll = 0.5 * (torch.log(2 * math.pi * std_hat**2) + ((t_mu - mu_hat) / std_hat) ** 2)
            tau_loss = F.mse_loss(torch.log(tau_hat), torch.log(t_tau))
            loss = nll.mean() + 0.2 * tau_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    pet_net.eval()
    return pet_net


@torch.no_grad()
def simulate_pet_value(
    survival_model: PoESurvivalModel,
    pet_net: PETPredictorNet,
    x_clinical: torch.Tensor,
    x_mri: torch.Tensor,
    x_pet_dummy: torch.Tensor,
    pre_pet_mask: torch.Tensor,
    threshold: float = 0.25,
    n_mc_samples: int = 200,
    landmark_interval: int = 4,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Simulate plausible PET expert draws for patients currently lacking PET.

    Args:
        pre_pet_mask: [B, 3] where column 2 (PET) is 0.0.
    Returns dict with:
        pre_risk_24m, expected_post_risk_24m, post_risk_std,
        p_decision_flip, expected_net_benefit_gain, recommend_pet
    """
    survival_model.eval()
    pet_net.eval()

    out = survival_model(x_clinical, x_mri, x_pet_dummy, pre_pet_mask)
    pre_risk_24m = out["risk"][:, landmark_interval - 1]
    pre_decision = (pre_risk_24m >= threshold).float()

    prior_mu, prior_tau = survival_model.prior_expert(x_clinical.shape[0])
    tau_pre = prior_tau + out["tau_clinical"] * pre_pet_mask[:, 0:1] + out["tau_mri"] * pre_pet_mask[:, 1:2]
    wmu_pre = (
        prior_tau * prior_mu
        + out["tau_clinical"] * out["mu_clinical"] * pre_pet_mask[:, 0:1]
        + out["tau_mri"] * out["mu_mri"] * pre_pet_mask[:, 1:2]
    )

    mu_pet_hat, std_pet_hat, tau_pet_hat = pet_net(
        out["emb_clinical"],
        out["emb_mri"],
        pre_pet_mask[:, 0],
        pre_pet_mask[:, 1],
    )

    gen = torch.Generator(device=x_clinical.device).manual_seed(seed)
    eps = torch.randn(
        (n_mc_samples, *mu_pet_hat.shape),
        generator=gen,
        device=x_clinical.device,
        dtype=mu_pet_hat.dtype,
    )
    mu_draws = mu_pet_hat.unsqueeze(0) + std_pet_hat.unsqueeze(0) * eps  # [M, B, K]

    tau_post = tau_pre.unsqueeze(0) + tau_pet_hat.unsqueeze(0)
    mu_post = (wmu_pre.unsqueeze(0) + tau_pet_hat.unsqueeze(0) * mu_draws) / tau_post.clamp_min(1e-6)
    var_post = 1.0 / tau_post.clamp_min(1e-6)
    z_post = mu_post / torch.sqrt(1.0 + (math.pi / 8.0) * var_post)
    hazards_post = torch.sigmoid(z_post)
    risk_post_24m = hazards_to_risk(hazards_post)[:, :, landmark_interval - 1]  # [M, B]

    post_decision = (risk_post_24m >= threshold).float()
    p_flip = torch.abs(post_decision - pre_decision.unsqueeze(0)).mean(dim=0)

    # Expected Net Benefit Gain under posterior predictive outcome ~ post_risk_24m:
    # NB(treat if d=1) = p_event - (1 - p_event) * threshold / (1 - threshold)
    odds = threshold / max(1.0 - threshold, 1e-6)
    nb_pre = pre_decision.unsqueeze(0) * (risk_post_24m - (1.0 - risk_post_24m) * odds)
    nb_post = post_decision * (risk_post_24m - (1.0 - risk_post_24m) * odds)
    expected_nb_gain = (nb_post - nb_pre).mean(dim=0).clamp_min(0.0)

    return {
        "pre_risk_24m": pre_risk_24m.cpu().numpy(),
        "expected_post_risk_24m": risk_post_24m.mean(dim=0).cpu().numpy(),
        "post_risk_std": risk_post_24m.std(dim=0).cpu().numpy(),
        "p_decision_flip": p_flip.cpu().numpy(),
        "expected_net_benefit_gain": expected_nb_gain.cpu().numpy(),
        "pre_uncertainty_var": (1.0 / tau_pre[:, landmark_interval - 1].clamp_min(1e-6)).cpu().numpy(),
    }


def evaluate_pet_triage_curve(
    y_24m: np.ndarray,
    ipcw_24m: np.ndarray,
    known_24m: np.ndarray,
    pre_risk_24m: np.ndarray,
    true_full_risk_24m: np.ndarray,
    value_score: np.ndarray,
    uncertainty_score: np.ndarray,
    threshold: float = 0.25,
    fractions: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    seed: int = 42,
) -> dict[str, object]:
    """Compare PET-triage strategies on Cohort A by revealing true PET for top X%."""
    valid = (known_24m > 0.5) & (ipcw_24m > 0)
    y = y_24m[valid]
    w = ipcw_24m[valid]
    r_pre = pre_risk_24m[valid]
    r_full = true_full_risk_24m[valid]
    v_score = value_score[valid]
    u_score = uncertainty_score[valid]
    n = len(y)

    nb_none = decision_curve_net_benefit(y, r_pre, threshold, sample_weight=w)
    nb_all = decision_curve_net_benefit(y, r_full, threshold, sample_weight=w)
    total_gain = nb_all - nb_none

    order_policy = np.argsort(-v_score)
    order_uncert = np.argsort(-u_score)
    rng = np.random.default_rng(seed)
    order_random = rng.permutation(n)

    curve = []
    for frac in fractions:
        k = int(round(frac * n))
        row: dict[str, float] = {"scan_fraction": float(frac)}
        for name, order in (
            ("policy", order_policy),
            ("uncertainty", order_uncert),
            ("random", order_random),
        ):
            mixed = r_pre.copy()
            if k > 0:
                chosen = order[:k]
                mixed[chosen] = r_full[chosen]
            nb = decision_curve_net_benefit(y, mixed, threshold, sample_weight=w)
            rec = float((nb - nb_none) / total_gain) if abs(total_gain) > 1e-8 else 1.0
            row[f"nb_{name}"] = float(nb)
            row[f"recovery_{name}"] = float(np.clip(rec, -1.0, 1.5))
        curve.append(row)

    return {
        "threshold": float(threshold),
        "nb_scan_none": float(nb_none),
        "nb_scan_all": float(nb_all),
        "curve": curve,
    }
