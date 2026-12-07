"""End-to-end smoke test for CV runner, 7-pattern metrics, baselines, and PET triage."""

from pathlib import Path

import numpy as np

from pet_triage.config import AppConfig
from pet_triage.data.synthetic import generate_synthetic_adni_cohorts
from pet_triage.eval.metrics import decision_curve_net_benefit, unos_c_index
from pet_triage.train.runner import run_pipeline


def test_metrics_sanity() -> None:
    li = np.array([1, 2, 3, 4, 5, 6])
    ev = np.array([1, 1, 0, 1, 0, 0])
    risk = np.array([0.9, 0.7, 0.5, 0.4, 0.2, 0.1])
    assert unos_c_index(li, ev, risk) > 0.9

    y = np.array([1, 1, 0, 0])
    p = np.array([0.8, 0.6, 0.1, 0.2])
    assert decision_curve_net_benefit(y, p, threshold=0.25) > 0.4


def test_full_pipeline_smoke_run(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.cv.n_splits = 2
    cfg.training.epochs = 3
    cfg.pet_policy.pet_epochs = 3
    cfg.pet_policy.n_mc_samples = 20

    cohort_a, cohort_b, ext = generate_synthetic_adni_cohorts(
        seed=11,
        n_cohort_a=100,
        n_cohort_b=80,
        n_external_aibl=50,
    )
    out_dir = tmp_path / "run"
    summary = run_pipeline(cfg, cohort_a, cohort_b, ext, output_dir=out_dir)

    assert "headline" in summary
    assert summary["headline"]["worst_c_index"] >= 0.0
    assert (out_dir / "pattern_metrics.csv").exists()
    import pandas as pd

    pat_df = pd.read_csv(out_dir / "pattern_metrics.csv")
    assert (pat_df["auc_36m"] > 0.5).any()
    assert (out_dir / "baseline_comparison.csv").exists()
    assert (out_dir / "pet_triage_curve.csv").exists()
    assert (out_dir / "external_aibl_patterns.csv").exists()
    assert (out_dir / "bundle.pt").exists()
    assert (out_dir / "preprocessor.joblib").exists()
