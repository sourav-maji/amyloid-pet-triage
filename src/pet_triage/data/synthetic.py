"""Synthetic Cohort A (709), Cohort B (1215), and external AIBL data generator.

Used for offline software testing and pipeline verification before connecting real
ADNI/AIBL CSV exports. Mimics real survival rates, missingness, and signal structure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pet_triage.data.schema import FREESURFER_VOLUME_COLS, MRI_ATROPHY_COL
from pet_triage.data.survival_builder import DAYS_PER_MONTH, match_nearest_interval


def _simulate_cohort(
    n_patients: int,
    cohort_name: str,
    pet_missing_prob: float,
    baseline_hazard_scale: float,
    seed: int,
    phases: tuple[str, ...],
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Latent Alzheimer's pathology & neurodegeneration factors
    amyloid_latent = rng.normal(0.0, 1.0, n_patients)
    neurodeg_latent = 0.45 * amyloid_latent + rng.normal(0.0, 0.9, n_patients)
    cognitive_latent = 0.55 * neurodeg_latent + 0.35 * amyloid_latent + rng.normal(0.0, 0.8, n_patients)

    age = np.clip(73.0 + 4.5 * neurodeg_latent + rng.normal(0, 6.0, n_patients), 55, 90)
    sex = rng.integers(0, 2, n_patients).astype(float)
    education = np.clip(16.0 - 0.5 * cognitive_latent + rng.normal(0, 2.5, n_patients), 8, 22)
    apoe4 = rng.choice([0.0, 1.0, 2.0], size=n_patients, p=[0.52, 0.37, 0.11])
    # Positive correlation between APOE4 and amyloid
    amyloid_latent = amyloid_latent + 0.45 * (apoe4 - 0.6)

    mmse = np.clip(27.5 - 1.3 * cognitive_latent + rng.normal(0, 1.3, n_patients), 18, 30)
    adas13 = np.clip(16.0 + 4.5 * cognitive_latent + rng.normal(0, 3.0, n_patients), 2, 45)
    cdrsb = np.clip(1.4 + 0.65 * cognitive_latent + rng.normal(0, 0.5, n_patients), 0.5, 6.0)
    faq = np.clip(3.2 + 2.5 * cognitive_latent + rng.normal(0, 2.0, n_patients), 0, 24)

    # Inject 7 missing APOE4 values per cohort
    apoe_missing_idx = rng.choice(n_patients, size=min(7, n_patients), replace=False)
    apoe4_obs = apoe4.copy()
    apoe4_obs[apoe_missing_idx] = np.nan

    # 14 ICV-normalized FreeSurfer volumes (hippocampus/entorhinal atrophy lowers values)
    fs_vols: dict[str, np.ndarray] = {}
    for i, col in enumerate(FREESURFER_VOLUME_COLS):
        weight = -0.35 if i < 6 else -0.15
        fs_vols[col] = rng.normal(0.0, 1.0, n_patients) + weight * neurodeg_latent

    atrophy_rate = -0.02 - 0.015 * neurodeg_latent + rng.normal(0, 0.01, n_patients)
    # Earlier MRI missing for ~25% of patients -> atrophy rate missing
    atrophy_missing = rng.random(n_patients) < 0.25
    atrophy_rate[atrophy_missing] = np.nan

    centiloid = np.clip(32.0 + 34.0 * amyloid_latent + rng.normal(0, 14.0, n_patients), -15, 150)
    tracer_code = rng.choice([0.0, 1.0], size=n_patients, p=[0.78, 0.22])

    # Missingness flags
    adni_phase = rng.choice(phases, size=n_patients)
    has_clinical = np.ones(n_patients, dtype=int)
    has_mri = np.ones(n_patients, dtype=int)
    if pet_missing_prob > 0:
        has_pet = np.where(adni_phase == "ADNI1", 0, (rng.random(n_patients) >= pet_missing_prob).astype(int))
    else:
        has_pet = np.ones(n_patients, dtype=int)

    centiloid_obs = np.where(has_pet == 1, centiloid, np.nan)
    tracer_obs = np.where(has_pet == 1, tracer_code, np.nan)

    # Simulate 6 discrete 6-month intervals + censoring
    lin_risk = 0.75 * amyloid_latent + 0.65 * neurodeg_latent + 0.55 * cognitive_latent
    base_probs = baseline_hazard_scale * (1.0 / (1.0 + np.exp(-lin_risk)))
    # Interval-specific hazard increases slightly over follow-up
    events = np.zeros(n_patients, dtype=int)
    last_intervals = np.zeros(n_patients, dtype=int)
    time_months = np.zeros(n_patients, dtype=float)
    known_24m = np.zeros(n_patients, dtype=int)
    y_24m = np.zeros(n_patients, dtype=int)

    # Censoring interval distribution (median ~35-36m)
    censor_intervals = rng.choice([1, 2, 3, 4, 5, 6], size=n_patients, p=[0.06, 0.09, 0.10, 0.15, 0.12, 0.48])

    for i in range(n_patients):
        c_int = int(censor_intervals[i])
        converted = False
        for k in range(1, c_int + 1):
            p_k = float(np.clip(base_probs[i] * (0.65 + 0.12 * k), 0.005, 0.55))
            if rng.random() < p_k:
                events[i] = 1
                last_intervals[i] = k
                jitter_days = rng.uniform(-25.0, 45.0)
                time_months[i] = max(1.0, k * 6.0 + jitter_days / DAYS_PER_MONTH)
                converted = True
                break
        if not converted:
            events[i] = 0
            last_intervals[i] = c_int
            jitter_days = rng.uniform(-25.0, 45.0)
            time_months[i] = max(1.0, c_int * 6.0 + jitter_days / DAYS_PER_MONTH)

        # Recompute matched interval & 24m status consistently with survival_builder
        obs_days = time_months[i] * DAYS_PER_MONTH
        last_intervals[i] = match_nearest_interval(obs_days, 6, 6, 90)
        if events[i] == 1 and obs_days <= 24 * DAYS_PER_MONTH + 90:
            known_24m[i] = 1
            y_24m[i] = 1
        elif obs_days >= 24 * DAYS_PER_MONTH - 90 and (events[i] == 0 or obs_days > 24 * DAYS_PER_MONTH + 90):
            known_24m[i] = 1
            y_24m[i] = 0

    reverted = (rng.random(n_patients) < 0.065).astype(int) * (1 - events)

    data: dict[str, np.ndarray | list[str]] = {
        "patient_id": [f"{cohort_name}_{i:04d}" for i in range(n_patients)],
        "cohort": np.array([cohort_name] * n_patients),
        "adni_phase": adni_phase,
        "time_months": np.round(time_months, 2),
        "event": events,
        "last_interval": last_intervals,
        "reverted_to_cn": reverted,
        "known_24m": known_24m,
        "y_24m": y_24m,
        "has_clinical": has_clinical,
        "has_mri": has_mri,
        "has_pet": has_pet,
        "age": np.round(age, 1),
        "sex": sex,
        "education": np.round(education, 1),
        "mmse": np.round(mmse, 1),
        "adas13": np.round(adas13, 2),
        "cdrsb": np.round(cdrsb, 2),
        "faq": np.round(faq, 1),
        "apoe4": apoe4_obs,
        MRI_ATROPHY_COL: np.round(atrophy_rate, 5),
        "centiloid": np.round(centiloid_obs, 2),
        "tracer_code": tracer_obs,
    }
    data.update({col: np.round(vals, 4) for col, vals in fs_vols.items()})
    return pd.DataFrame(data)


def generate_synthetic_adni_cohorts(
    seed: int = 42,
    n_cohort_a: int = 709,
    n_cohort_b: int = 1215,
    n_external_aibl: int = 240,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate synthetic Cohort A (all PET), Cohort B (mixed PET), and external AIBL."""
    cohort_a = _simulate_cohort(
        n_patients=n_cohort_a,
        cohort_name="A",
        pet_missing_prob=0.0,
        baseline_hazard_scale=0.11,
        seed=seed,
        phases=("ADNI2", "ADNI3", "ADNIGO"),
    )
    cohort_b = _simulate_cohort(
        n_patients=n_cohort_b,
        cohort_name="B",
        pet_missing_prob=0.15,
        baseline_hazard_scale=0.15,
        seed=seed + 101,
        phases=("ADNI1", "ADNI1", "ADNI2", "ADNI3"),
    )
    external_aibl = _simulate_cohort(
        n_patients=n_external_aibl,
        cohort_name="AIBL",
        pet_missing_prob=0.10,
        baseline_hazard_scale=0.12,
        seed=seed + 202,
        phases=("AIBL",),
    )
    return cohort_a, cohort_b, external_aibl
