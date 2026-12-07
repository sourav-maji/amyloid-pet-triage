"""Survival discrimination, calibration, and decision-curve net benefit metrics."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def unos_c_index(
    last_interval: np.ndarray,
    event: np.ndarray,
    risk_score: np.ndarray,
    g_surv: dict[int, float] | None = None,
) -> float:
    """Compute Uno's IPCW concordance index for discrete-time survival."""
    n = len(last_interval)
    num = 0.0
    den = 0.0

    for i in range(n):
        if event[i] != 1:
            continue
        t_i = int(last_interval[i])
        g_i = g_surv.get(max(t_i - 1, 0), 1.0) if g_surv else 1.0
        w_i = 1.0 / max(g_i * g_i, 1e-3)

        for j in range(n):
            if last_interval[j] > t_i:
                den += w_i
                if risk_score[i] > risk_score[j]:
                    num += w_i
                elif risk_score[i] == risk_score[j]:
                    num += 0.5 * w_i

    return float(num / den) if den > 0 else 0.5


def time_dependent_auc(
    last_interval: np.ndarray,
    event: np.ndarray,
    risk_at_horizon: np.ndarray,
    horizon_interval: int,
    g_surv: dict[int, float] | None = None,
) -> float:
    """Compute cumulative/dynamic IPCW AUC at a discrete horizon interval k."""
    cases = (event == 1) & (last_interval <= horizon_interval)
    controls = (last_interval > horizon_interval) | (
        (last_interval == horizon_interval) & (event == 0)
    )
    valid = cases | controls
    if valid.sum() < 5 or cases[valid].sum() == 0 or controls[valid].sum() == 0:
        return 0.5

    y_bin = cases[valid].astype(int)
    scores = risk_at_horizon[valid]
    weights = np.ones(valid.sum(), dtype=np.float64)
    if g_surv is not None:
        idx_valid = np.where(valid)[0]
        for pos, orig_idx in enumerate(idx_valid):
            if cases[orig_idx]:
                g_val = g_surv.get(max(int(last_interval[orig_idx]) - 1, 0), 1.0)
            else:
                g_val = g_surv.get(horizon_interval, 1.0)
            weights[pos] = 1.0 / max(g_val, 0.05)

    return float(roc_auc_score(y_bin, scores, sample_weight=weights))


def integrated_brier_score(
    last_interval: np.ndarray,
    event: np.ndarray,
    risk_matrix: np.ndarray,
    g_surv: dict[int, float],
) -> float:
    """Compute IPCW Integrated Brier Score across all K discrete intervals."""
    num_intervals = risk_matrix.shape[1]
    brier_per_k: list[float] = []

    for k in range(1, num_intervals + 1):
        surv_pred = 1.0 - risk_matrix[:, k - 1]
        total_w = 0.0
        total_err = 0.0
        for i in range(len(last_interval)):
            t_i = int(last_interval[i])
            if t_i <= k and event[i] == 1:
                w = 1.0 / max(g_surv.get(max(t_i - 1, 0), 1.0), 0.05)
                err = (0.0 - surv_pred[i]) ** 2
                total_w += w
                total_err += w * err
            elif t_i > k or (t_i == k and event[i] == 0):
                w = 1.0 / max(g_surv.get(k, 1.0), 0.05)
                err = (1.0 - surv_pred[i]) ** 2
                total_w += w
                total_err += w * err
        brier_per_k.append(float(total_err / total_w) if total_w > 0 else 0.25)

    return float(np.mean(brier_per_k))


def calibration_metrics_24m(
    y_24m: np.ndarray,
    known_24m: np.ndarray,
    ipcw_24m: np.ndarray,
    pred_risk_24m: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute IPCW 24-month Brier score, ECE, calibration slope, and intercept."""
    valid = (known_24m > 0.5) & (ipcw_24m > 0)
    if valid.sum() < 10:
        return {"brier_24m": 0.25, "ece_24m": 0.0, "cal_slope_24m": 1.0, "cal_intercept_24m": 0.0}

    y = y_24m[valid].astype(np.float64)
    w = ipcw_24m[valid].astype(np.float64)
    p = np.clip(pred_risk_24m[valid].astype(np.float64), 1e-4, 1.0 - 1e-4)

    brier = float(np.sum(w * (p - y) ** 2) / np.sum(w))

    # Weighted Expected Calibration Error (ECE)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    w_sum = np.sum(w)
    for b in range(n_bins):
        in_bin = (p >= bins[b]) & (p < bins[b + 1] if b < n_bins - 1 else p <= bins[b + 1])
        if in_bin.any():
            wb = np.sum(w[in_bin])
            acc = np.sum(w[in_bin] * y[in_bin]) / wb
            conf = np.sum(w[in_bin] * p[in_bin]) / wb
            ece += (wb / w_sum) * abs(acc - conf)

    # Calibration slope & intercept via logistic recalibration on logit(p)
    cal_slope = 1.0
    cal_intercept = 0.0
    if len(np.unique(y)) > 1:
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        lr = LogisticRegression(C=1e4, max_iter=500)
        lr.fit(logits, y.astype(int), sample_weight=w)
        cal_slope = float(lr.coef_[0, 0])
        cal_intercept = float(lr.intercept_[0])

    return {
        "brier_24m": float(brier),
        "ece_24m": float(ece),
        "cal_slope_24m": cal_slope,
        "cal_intercept_24m": cal_intercept,
    }


def decision_curve_net_benefit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Compute Decision-Curve Analysis (DCA) Net Benefit at threshold p_t."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    n_w = float(np.sum(w))
    if n_w <= 0:
        return 0.0

    pred_pos = (p >= threshold).astype(np.float64)
    tp = float(np.sum(w * pred_pos * (y == 1)))
    fp = float(np.sum(w * pred_pos * (y == 0)))
    odds = threshold / max(1.0 - threshold, 1e-6)
    return float((tp / n_w) - (fp / n_w) * odds)
