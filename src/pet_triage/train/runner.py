"""End-to-end 5-fold CV training, evaluation, PET policy simulation, and export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from pet_triage.config import AppConfig, load_config
from pet_triage.data.dataset import (
    CohortPreprocessor,
    MultimodalSurvivalDataset,
    compute_ipcw_24m,
    estimate_censoring_km,
    make_patient_folds,
)
from pet_triage.data.survival_builder import discrete_targets_from_dataframe
from pet_triage.data.synthetic import generate_synthetic_adni_cohorts
from pet_triage.eval.baselines import run_all_baselines
from pet_triage.eval.patterns import evaluate_all_patterns, predict_pattern, summarize_pattern_table
from pet_triage.models.losses import compute_total_loss
from pet_triage.models.pet_policy import evaluate_pet_triage_curve, simulate_pet_value, train_pet_predictor
from pet_triage.models.poe_survival import PoESurvivalModel


def _train_single_fold_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    preprocessor: CohortPreprocessor,
    g_surv: dict[int, float],
    cfg: AppConfig,
) -> PoESurvivalModel:
    dims = preprocessor.feature_dims
    model = PoESurvivalModel(
        clinical_dim=dims["clinical"],
        mri_dim=dims["mri"],
        pet_dim=dims["pet"],
        hidden_dim=cfg.model.hidden_dim,
        num_intervals=cfg.study.num_intervals,
        dropout=cfg.model.dropout,
        fusion_mode=cfg.model.fusion_mode,
    ).to(cfg.training.device)

    tr_ds = MultimodalSurvivalDataset(train_df, preprocessor, g_surv=g_surv, num_intervals=cfg.study.num_intervals)
    val_ds = MultimodalSurvivalDataset(val_df, preprocessor, g_surv=g_surv, num_intervals=cfg.study.num_intervals)
    tr_loader = DataLoader(tr_ds, batch_size=cfg.training.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )

    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(cfg.training.epochs):
        model.train()
        for batch in tr_loader:
            batch = {k: v.to(cfg.training.device) for k, v in batch.items()}
            loss, _ = compute_total_loss(
                model,
                batch,
                lambda_consistency=cfg.training.lambda_consistency,
                lambda_balance=cfg.training.lambda_balance,
                lambda_calibration=cfg.training.lambda_calibration,
                min_subsets_per_step=cfg.training.min_subsets_per_step,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        # Inner validation check
        model.eval()
        with torch.no_grad():
            val_batch = {
                "clinical": val_ds.x_clinical.to(cfg.training.device),
                "mri": val_ds.x_mri.to(cfg.training.device),
                "pet": val_ds.x_pet.to(cfg.training.device),
                "mask": torch.stack([val_ds.has_clinical, val_ds.has_mri, val_ds.has_pet], dim=1).to(
                    cfg.training.device
                ),
                "last_interval": val_ds.last_interval.to(cfg.training.device),
                "event": val_ds.event.to(cfg.training.device),
                "known_24m": val_ds.known_24m.to(cfg.training.device),
                "y_24m": val_ds.y_24m.to(cfg.training.device),
                "ipcw_24m": val_ds.ipcw_24m.to(cfg.training.device),
            }
            val_loss, _ = compute_total_loss(
                model,
                val_batch,
                lambda_consistency=cfg.training.lambda_consistency,
                lambda_balance=cfg.training.lambda_balance,
                lambda_calibration=cfg.training.lambda_calibration,
                min_subsets_per_step=1,
            )
            if float(val_loss.item()) < best_val_loss:
                best_val_loss = float(val_loss.item())
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


def run_pipeline(
    cfg: AppConfig,
    cohort_a: pd.DataFrame,
    cohort_b: pd.DataFrame | None = None,
    external_df: pd.DataFrame | None = None,
    output_dir: str | Path = "artifacts/latest",
) -> dict[str, object]:
    """Execute patient-level CV, 7-pattern evaluation, baselines, PET triage, and artifact export."""
    torch.manual_seed(cfg.cv.random_state)
    np.random.seed(cfg.cv.random_state)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df_all = cohort_a.copy() if cohort_b is None else pd.concat([cohort_a, cohort_b], ignore_index=True)
    if cfg.study.exclude_reverters and "reverted_to_cn" in df_all.columns:
        df_all = df_all[df_all["reverted_to_cn"] == 0].reset_index(drop=True)

    folds = make_patient_folds(df_all, n_splits=cfg.cv.n_splits, random_state=cfg.cv.random_state)

    fold_pattern_tables: list[pd.DataFrame] = []
    fold_baseline_tables: list[pd.DataFrame] = []
    cohort_a_oof_pre_risk: list[np.ndarray] = []
    cohort_a_oof_full_risk: list[np.ndarray] = []
    cohort_a_oof_value: list[np.ndarray] = []
    cohort_a_oof_uncert: list[np.ndarray] = []
    cohort_a_oof_frames: list[pd.DataFrame] = []

    last_model: PoESurvivalModel | None = None
    last_pet_net = None
    last_preproc: CohortPreprocessor | None = None
    last_g_surv: dict[int, float] | None = None

    for fold_idx, (tr_idx, te_idx) in enumerate(folds):
        tr_full = df_all.iloc[tr_idx].reset_index(drop=True)
        te_full = df_all.iloc[te_idx].reset_index(drop=True)

        # Patient-level inner validation split
        val_n = max(int(len(tr_full) * cfg.cv.val_fraction), 20)
        tr_sub = tr_full.iloc[:-val_n].reset_index(drop=True)
        val_sub = tr_full.iloc[-val_n:].reset_index(drop=True)

        preproc = CohortPreprocessor(
            exclude_cdrsb=cfg.study.exclude_cdrsb,
            reduced_clinical=cfg.study.reduced_clinical,
            use_atrophy_rate=cfg.model.use_atrophy_rate,
        ).fit(tr_sub)

        li_tr, ev_tr = discrete_targets_from_dataframe(tr_sub, num_intervals=cfg.study.num_intervals)
        g_surv = estimate_censoring_km(li_tr, ev_tr, num_intervals=cfg.study.num_intervals)

        model = _train_single_fold_model(tr_sub, val_sub, preproc, g_surv, cfg)

        # Evaluate all 7 availability patterns on Cohort A portion of the test fold
        te_a = te_full[te_full["cohort"] == "A"].reset_index(drop=True)
        if not te_a.empty:
            pat_df = evaluate_all_patterns(
                model,
                te_a,
                preproc,
                g_surv,
                threshold=cfg.pet_policy.default_threshold,
                device=cfg.training.device,
                num_intervals=cfg.study.num_intervals,
            )
            pat_df["fold"] = fold_idx
            fold_pattern_tables.append(pat_df)

            base_df = run_all_baselines(
                tr_sub,
                te_a,
                preproc,
                g_surv,
                epochs=max(15, cfg.training.epochs // 2),
                seed=cfg.cv.random_state + fold_idx,
            )
            base_df["fold"] = fold_idx
            fold_baseline_tables.append(base_df)

        # Train PET predictor on training fold and simulate Cohort A test fold without PET
        tr_ds = MultimodalSurvivalDataset(tr_sub, preproc, g_surv=g_surv, num_intervals=cfg.study.num_intervals)
        tr_loader = DataLoader(tr_ds, batch_size=cfg.training.batch_size, shuffle=True)
        pet_net = train_pet_predictor(
            model,
            tr_loader,
            epochs=cfg.pet_policy.pet_epochs,
            lr=cfg.pet_policy.pet_lr,
            device=cfg.training.device,
        )

        if not te_a.empty:
            te_a_ds = MultimodalSurvivalDataset(te_a, preproc, g_surv=g_surv, num_intervals=cfg.study.num_intervals)
            no_pet_mask = torch.tensor([[1.0, 1.0, 0.0]]).expand(len(te_a_ds), -1).to(cfg.training.device)
            sim = simulate_pet_value(
                model,
                pet_net,
                te_a_ds.x_clinical.to(cfg.training.device),
                te_a_ds.x_mri.to(cfg.training.device),
                torch.zeros_like(te_a_ds.x_pet).to(cfg.training.device),
                no_pet_mask,
                threshold=cfg.pet_policy.default_threshold,
                n_mc_samples=cfg.pet_policy.n_mc_samples,
                seed=cfg.cv.random_state + fold_idx,
            )
            full_risk_mat, _ = predict_pattern(model, te_a_ds, ("clinical", "mri", "pet"), device=cfg.training.device)
            cohort_a_oof_pre_risk.append(sim["pre_risk_24m"])
            cohort_a_oof_full_risk.append(full_risk_mat[:, 3])
            cohort_a_oof_value.append(sim["expected_net_benefit_gain"] + 0.05 * sim["p_decision_flip"])
            cohort_a_oof_uncert.append(sim["pre_uncertainty_var"])
            cohort_a_oof_frames.append(te_a)

        last_model = model
        last_pet_net = pet_net
        last_preproc = preproc
        last_g_surv = g_surv

    # Aggregate 7-pattern metrics across folds
    all_pat = pd.concat(fold_pattern_tables, ignore_index=True)
    mean_pat = (
        all_pat.groupby("pattern", as_index=False)
        .mean(numeric_only=True)
        .drop(columns=["fold"], errors="ignore")
    )
    headline = summarize_pattern_table(mean_pat)
    mean_pat.to_csv(out_path / "pattern_metrics.csv", index=False)

    # Aggregate baselines across folds
    all_base = pd.concat(fold_baseline_tables, ignore_index=True)
    mean_base = (
        all_base.groupby("baseline", as_index=False)
        .mean(numeric_only=True)
        .drop(columns=["fold"], errors="ignore")
    )
    mean_base.to_csv(out_path / "baseline_comparison.csv", index=False)

    # Evaluate Cohort A out-of-fold PET triage curve
    oof_df = pd.concat(cohort_a_oof_frames, ignore_index=True)
    li_oof, ev_oof = discrete_targets_from_dataframe(oof_df, num_intervals=cfg.study.num_intervals)
    g_oof = estimate_censoring_km(li_oof, ev_oof, num_intervals=cfg.study.num_intervals)
    known_24 = oof_df["known_24m"].to_numpy(dtype=np.float64)
    y_24 = oof_df["y_24m"].to_numpy(dtype=np.float64)
    ipcw_oof = compute_ipcw_24m(li_oof, ev_oof, known_24, y_24, g_oof)

    triage_res = evaluate_pet_triage_curve(
        y_24m=y_24,
        ipcw_24m=ipcw_oof,
        known_24m=known_24,
        pre_risk_24m=np.concatenate(cohort_a_oof_pre_risk),
        true_full_risk_24m=np.concatenate(cohort_a_oof_full_risk),
        value_score=np.concatenate(cohort_a_oof_value),
        uncertainty_score=np.concatenate(cohort_a_oof_uncert),
        threshold=cfg.pet_policy.default_threshold,
        seed=cfg.cv.random_state,
    )
    triage_df = pd.DataFrame(triage_res["curve"])
    triage_df.to_csv(out_path / "pet_triage_curve.csv", index=False)

    # Optional external validation on AIBL
    external_summary = None
    if external_df is not None and not external_df.empty and last_model and last_preproc and last_g_surv:
        ext_pat = evaluate_all_patterns(
            last_model,
            external_df,
            last_preproc,
            last_g_surv,
            threshold=cfg.pet_policy.default_threshold,
            device=cfg.training.device,
            num_intervals=cfg.study.num_intervals,
        )
        ext_pat.to_csv(out_path / "external_aibl_patterns.csv", index=False)
        external_summary = summarize_pattern_table(ext_pat)

    # Export final deployable inference bundle
    if last_model is not None and last_pet_net is not None and last_preproc is not None:
        joblib.dump(last_preproc, out_path / "preprocessor.joblib")
        torch.save(
            {
                "survival_state": last_model.state_dict(),
                "pet_net_state": last_pet_net.state_dict(),
                "feature_dims": last_preproc.feature_dims,
                "hidden_dim": cfg.model.hidden_dim,
                "num_intervals": cfg.study.num_intervals,
                "fusion_mode": cfg.model.fusion_mode,
                "headline_metrics": headline,
            },
            out_path / "bundle.pt",
        )

    summary = {
        "headline": headline,
        "pet_triage_nb_none": triage_res["nb_scan_none"],
        "pet_triage_nb_all": triage_res["nb_scan_all"],
        "external_aibl": external_summary,
    }
    (out_path / "summary_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate MCI-to-AD PoE Survival + PET Triage.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--mode", choices=["synthetic", "csv"], default="synthetic")
    parser.add_argument("--cohort-a-csv", type=str, default=None)
    parser.add_argument("--cohort-b-csv", type=str, default=None)
    parser.add_argument("--external-csv", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="artifacts/latest")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--n-splits", type=int, default=None)
    parser.add_argument("--exclude-reverters", action="store_true")
    parser.add_argument("--exclude-cdrsb", action="store_true")
    parser.add_argument("--reduced-clinical", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.n_splits is not None:
        cfg.cv.n_splits = args.n_splits
    if args.exclude_reverters:
        cfg.study.exclude_reverters = True
    if args.exclude_cdrsb:
        cfg.study.exclude_cdrsb = True
    if args.reduced_clinical:
        cfg.study.reduced_clinical = True

    if args.mode == "synthetic":
        cohort_a, cohort_b, ext = generate_synthetic_adni_cohorts(seed=cfg.cv.random_state)
    else:
        if not args.cohort_a_csv:
            raise ValueError("--cohort-a-csv is required when --mode csv is used.")
        cohort_a = pd.read_csv(args.cohort_a_csv)
        cohort_a["cohort"] = "A"
        cohort_b = pd.read_csv(args.cohort_b_csv) if args.cohort_b_csv else None
        if cohort_b is not None:
            cohort_b["cohort"] = "B"
        ext = pd.read_csv(args.external_csv) if args.external_csv else None

    summary = run_pipeline(cfg, cohort_a, cohort_b, ext, output_dir=args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
