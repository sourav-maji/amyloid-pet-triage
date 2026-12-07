"""All-7-pattern availability evaluator and worst-case summary metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from pet_triage.data.dataset import CohortPreprocessor, MultimodalSurvivalDataset, compute_ipcw_24m
from pet_triage.data.schema import ALL_PATTERNS, ModalityName
from pet_triage.data.survival_builder import discrete_targets_from_dataframe
from pet_triage.eval.metrics import (
    calibration_metrics_24m,
    decision_curve_net_benefit,
    integrated_brier_score,
    time_dependent_auc,
    unos_c_index,
)
from pet_triage.models.poe_survival import PoESurvivalModel

MOD_TO_IDX: dict[ModalityName, int] = {"clinical": 0, "mri": 1, "pet": 2}


@torch.no_grad()
def predict_pattern(
    model: PoESurvivalModel,
    dataset: MultimodalSurvivalDataset,
    active_modalities: tuple[ModalityName, ...],
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Run model inference under a simulated modality pattern on all rows."""
    model.eval()
    n = len(dataset)
    mask = torch.zeros((n, 3), dtype=torch.float32, device=device)
    for mod in active_modalities:
        mask[:, MOD_TO_IDX[mod]] = 1.0

    # Respect true missingness if a modality is genuinely missing in the row
    true_mask = torch.stack([dataset.has_clinical, dataset.has_mri, dataset.has_pet], dim=1).to(device)
    effective_mask = mask * true_mask

    out = model(
        dataset.x_clinical.to(device),
        dataset.x_mri.to(device),
        dataset.x_pet.to(device),
        effective_mask,
    )
    risk = out["risk"].cpu().numpy()
    tau = out["tau_fused"].cpu().numpy()
    return risk, tau


def evaluate_all_patterns(
    model: PoESurvivalModel,
    df: pd.DataFrame,
    preprocessor: CohortPreprocessor,
    g_surv: dict[int, float],
    threshold: float = 0.25,
    device: str = "cpu",
    num_intervals: int = 6,
) -> pd.DataFrame:
    """Evaluate all 7 simulated availability patterns on Cohort A (or any subset)."""
    dataset = MultimodalSurvivalDataset(df, preprocessor, g_surv=g_surv, num_intervals=num_intervals)
    last_interval, event = discrete_targets_from_dataframe(df, num_intervals=num_intervals)
    known_24m = df["known_24m"].to_numpy(dtype=np.float64)
    y_24m = df["y_24m"].to_numpy(dtype=np.float64)
    ipcw_24m = compute_ipcw_24m(last_interval, event, known_24m, y_24m, g_surv)

    rows: list[dict[str, float | str]] = []
    for pattern_label, modalities in ALL_PATTERNS:
        risk_matrix, _ = predict_pattern(model, dataset, modalities, device=device)
        risk_24m = risk_matrix[:, 3]  # k=4 (24 months)

        c_idx = unos_c_index(last_interval, event, risk_24m, g_surv=g_surv)
        auc_12 = time_dependent_auc(last_interval, event, risk_matrix[:, 1], 2, g_surv=g_surv)
        auc_24 = time_dependent_auc(last_interval, event, risk_24m, 4, g_surv=g_surv)
        auc_36 = time_dependent_auc(last_interval, event, risk_matrix[:, 5], 6, g_surv=g_surv)
        ibs = integrated_brier_score(last_interval, event, risk_matrix, g_surv=g_surv)
        cal = calibration_metrics_24m(y_24m, known_24m, ipcw_24m, risk_24m)

        valid_24 = (known_24m > 0.5) & (ipcw_24m > 0)
        nb_24 = (
            decision_curve_net_benefit(y_24m[valid_24], risk_24m[valid_24], threshold, sample_weight=ipcw_24m[valid_24])
            if valid_24.any()
            else 0.0
        )

        rows.append(
            {
                "pattern": pattern_label,
                "unos_c_index": round(c_idx, 4),
                "auc_12m": round(auc_12, 4),
                "auc_24m": round(auc_24, 4),
                "auc_36m": round(auc_36, 4),
                "ibs": round(ibs, 4),
                "brier_24m": round(cal["brier_24m"], 4),
                "ece_24m": round(cal["ece_24m"], 4),
                "cal_slope_24m": round(cal["cal_slope_24m"], 4),
                "cal_intercept_24m": round(cal["cal_intercept_24m"], 4),
                "net_benefit_24m": round(nb_24, 4),
            }
        )

    return pd.DataFrame(rows)


def summarize_pattern_table(pattern_df: pd.DataFrame) -> dict[str, float | str]:
    """Compute headline worst-pattern and calibration-gap metrics across the 7 patterns."""
    worst_c_row = pattern_df.loc[pattern_df["unos_c_index"].idxmin()]
    worst_auc_row = pattern_df.loc[pattern_df["auc_24m"].idxmin()]
    ece_gap = float(pattern_df["ece_24m"].max() - pattern_df["ece_24m"].min())

    return {
        "mean_c_index": round(float(pattern_df["unos_c_index"].mean()), 4),
        "worst_c_index": round(float(worst_c_row["unos_c_index"]), 4),
        "worst_c_pattern": str(worst_c_row["pattern"]),
        "worst_auc_24m": round(float(worst_auc_row["auc_24m"]), 4),
        "worst_auc_pattern": str(worst_auc_row["pattern"]),
        "calibration_gap_ece": round(ece_gap, 4),
        "max_ece_24m": round(float(pattern_df["ece_24m"].max()), 4),
        "full_pattern_c_index": round(
            float(pattern_df.loc[pattern_df["pattern"] == "Full (C+M+P)", "unos_c_index"].iloc[0]), 4
        ),
    }
