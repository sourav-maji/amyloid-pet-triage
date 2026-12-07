"""Longitudinal visit-to-survival builder with +/-90-day visit windows and censoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

DAYS_PER_MONTH = 30.4375


def match_nearest_interval(
    days_from_index: float,
    interval_months: int = 6,
    num_intervals: int = 6,
    visit_window_days: int = 90,
) -> int:
    """Map follow-up duration in days to discrete interval k in {1..num_intervals}.

    Each scheduled visit is k * interval_months * DAYS_PER_MONTH. A +/-90-day window
    ensures conversions observed slightly after 24m or 36m are still captured in their
    nearest scheduled bin rather than dropped.
    """
    max_days = num_intervals * interval_months * DAYS_PER_MONTH + visit_window_days
    clamped = min(max(float(days_from_index), 1.0), max_days)
    scheduled_days = np.array(
        [k * interval_months * DAYS_PER_MONTH for k in range(1, num_intervals + 1)],
        dtype=np.float64,
    )
    nearest_idx = int(np.argmin(np.abs(scheduled_days - clamped)))
    return nearest_idx + 1


def build_survival_cohort(
    visits_df: pd.DataFrame,
    interval_months: int = 6,
    num_intervals: int = 6,
    visit_window_days: int = 90,
    landmark_months: int = 24,
) -> pd.DataFrame:
    """Convert raw longitudinal MCI visits into one row per patient with survival labels.

    Expected columns in `visits_df`:
      - patient_id: subject identifier
      - days_from_index: float/int days since index MCI visit (0 at index visit)
      - diagnosis: 'CN', 'MCI', or 'AD'
    Any baseline feature columns present on the index visit (days_from_index == 0) are kept.
    """
    required = {"patient_id", "days_from_index", "diagnosis"}
    missing = required - set(visits_df.columns)
    if missing:
        raise ValueError(f"Missing required visit columns: {sorted(missing)}")

    max_horizon_days = num_intervals * interval_months * DAYS_PER_MONTH + visit_window_days
    landmark_days = landmark_months * DAYS_PER_MONTH
    records: list[dict] = []

    for patient_id, grp in visits_df.groupby("patient_id", sort=False):
        grp_sorted = grp.sort_values("days_from_index").reset_index(drop=True)
        index_rows = grp_sorted[grp_sorted["days_from_index"] <= 0]
        if index_rows.empty:
            continue
        index_row = index_rows.iloc[-1]

        followups = grp_sorted[grp_sorted["days_from_index"] > 0]
        if followups.empty:
            # Patients with zero follow-up visits after index contribute nothing.
            continue

        reverted = int((followups["diagnosis"] == "CN").any())

        ad_visits = followups[
            (followups["diagnosis"] == "AD") & (followups["days_from_index"] <= max_horizon_days)
        ]
        if not ad_visits.empty:
            event_days = float(ad_visits.iloc[0]["days_from_index"])
            event = 1
            obs_days = event_days
        else:
            # Censored at last follow-up visit without AD (capped at horizon + window).
            non_ad = followups[followups["days_from_index"] <= max_horizon_days]
            if non_ad.empty:
                # Follow-up occurred beyond 36m+90d without prior AD -> censored at horizon.
                obs_days = max_horizon_days
            else:
                obs_days = float(non_ad.iloc[-1]["days_from_index"])
            event = 0

        last_interval = match_nearest_interval(
            obs_days,
            interval_months=interval_months,
            num_intervals=num_intervals,
            visit_window_days=visit_window_days,
        )
        time_months = obs_days / DAYS_PER_MONTH

        # 24-month binary landmark status (accounting for +/-90-day visit window)
        if event == 1 and obs_days <= landmark_days + visit_window_days:
            known_24m = 1
            y_24m = 1
        elif obs_days >= landmark_days - visit_window_days and (
            event == 0 or obs_days > landmark_days + visit_window_days
        ):
            known_24m = 1
            y_24m = 0
        else:
            known_24m = 0
            y_24m = 0

        row = index_row.to_dict()
        row.update(
            {
                "patient_id": patient_id,
                "time_months": round(time_months, 3),
                "event": event,
                "last_interval": last_interval,
                "reverted_to_cn": reverted,
                "known_24m": known_24m,
                "y_24m": y_24m,
            }
        )
        records.append(row)

    return pd.DataFrame(records)


def discrete_targets_from_dataframe(
    df: pd.DataFrame,
    num_intervals: int = 6,
    interval_months: int = 6,
    visit_window_days: int = 90,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (last_interval [1..K], event {0,1}) arrays from a cohort dataframe."""
    if "last_interval" in df.columns:
        last_interval = df["last_interval"].to_numpy(dtype=np.int64)
        last_interval = np.clip(last_interval, 1, num_intervals)
    elif "time_months" in df.columns:
        days = df["time_months"].to_numpy(dtype=np.float64) * DAYS_PER_MONTH
        last_interval = np.array(
            [
                match_nearest_interval(d, interval_months, num_intervals, visit_window_days)
                for d in days
            ],
            dtype=np.int64,
        )
    else:
        raise ValueError("DataFrame must include either 'last_interval' or 'time_months'.")

    event = df["event"].to_numpy(dtype=np.int64)
    return last_interval, event
