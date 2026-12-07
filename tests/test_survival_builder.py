"""Tests for +/-90-day longitudinal survival builder and patient-level CV splits."""

import numpy as np
import pandas as pd

from pet_triage.data.dataset import make_patient_folds
from pet_triage.data.survival_builder import build_survival_cohort
from pet_triage.data.synthetic import generate_synthetic_adni_cohorts


def test_build_survival_cohort_windowing_censoring_and_reverters() -> None:
    visits = pd.DataFrame(
        [
            # Patient 1: converts slightly after 24m (+35 days -> within +/-90d -> interval 4)
            {"patient_id": "p1", "days_from_index": 0, "diagnosis": "MCI", "age": 72},
            {"patient_id": "p1", "days_from_index": 365, "diagnosis": "MCI", "age": 72},
            {"patient_id": "p1", "days_from_index": 765, "diagnosis": "AD", "age": 72},
            # Patient 2: reverts to CN at 12m, stays MCI/censored at 24m -> not an event, reverted=1
            {"patient_id": "p2", "days_from_index": 0, "diagnosis": "MCI", "age": 69},
            {"patient_id": "p2", "days_from_index": 365, "diagnosis": "CN", "age": 69},
            {"patient_id": "p2", "days_from_index": 730, "diagnosis": "MCI", "age": 69},
            # Patient 3: no follow-up after index -> excluded
            {"patient_id": "p3", "days_from_index": 0, "diagnosis": "MCI", "age": 75},
        ]
    )

    out = build_survival_cohort(visits)
    assert set(out["patient_id"]) == {"p1", "p2"}

    p1 = out[out["patient_id"] == "p1"].iloc[0]
    assert p1["event"] == 1
    assert p1["last_interval"] == 4
    assert p1["known_24m"] == 1 and p1["y_24m"] == 1

    p2 = out[out["patient_id"] == "p2"].iloc[0]
    assert p2["event"] == 0
    assert p2["reverted_to_cn"] == 1
    assert p2["last_interval"] == 4
    assert p2["known_24m"] == 1 and p2["y_24m"] == 0


def test_patient_folds_have_zero_patient_overlap() -> None:
    cohort_a, cohort_b, _ = generate_synthetic_adni_cohorts(seed=7, n_cohort_a=120, n_cohort_b=150, n_external_aibl=0)
    combined = pd.concat([cohort_a, cohort_b], ignore_index=True)
    # Duplicate some patients to confirm GroupKFold prevents leakage across cohorts/visits
    duplicated = pd.concat([combined, combined.iloc[:20]], ignore_index=True)
    folds = make_patient_folds(duplicated, n_splits=5, random_state=7)

    for tr_idx, te_idx in folds:
        tr_ids = set(duplicated.iloc[tr_idx]["patient_id"])
        te_ids = set(duplicated.iloc[te_idx]["patient_id"])
        assert tr_ids.isdisjoint(te_ids)
        assert not np.intersect1d(tr_idx, te_idx).size
