"""Inference service loading trained PoE bundle, PII stripper, and Monte Carlo PET policy."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from pet_triage.data.dataset import CohortPreprocessor
from pet_triage.data.schema import CLINICAL_COLS, MRI_FREESURFER_COLS, PET_COLS
from pet_triage.models.pet_policy import PETPredictorNet, simulate_pet_value
from pet_triage.models.poe_survival import PoESurvivalModel

PII_BLOCKLIST: frozenset[str] = frozenset(
    {
        "name",
        "patient_name",
        "full_name",
        "email",
        "phone",
        "ssn",
        "dob",
        "date_of_birth",
        "address",
        "mrn",
    }
)


def strip_pii_fields(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Remove any identifiable PII keys from user input dictionaries in memory."""
    removed: list[str] = []
    cleaned: dict[str, Any] = {}
    for k, v in payload.items():
        if k.strip().lower() in PII_BLOCKLIST:
            removed.append(k)
        else:
            cleaned[k] = v
    return cleaned, removed


class TriageInferenceService:
    """Thread-safe inference wrapper for any-subset survival & PET triage predictions."""

    def __init__(
        self,
        model: PoESurvivalModel,
        pet_net: PETPredictorNet,
        preprocessor: CohortPreprocessor,
        headline_metrics: dict[str, Any] | None = None,
        model_version: str = "v0.1.0",
    ) -> None:
        self.model = model.eval()
        self.pet_net = pet_net.eval()
        self.preprocessor = preprocessor
        self.headline_metrics = headline_metrics or {}
        self.model_version = model_version

    @classmethod
    def from_artifact_dir(cls, artifact_dir: str | Path) -> "TriageInferenceService":
        """Load trained bundle.pt and preprocessor.joblib from disk."""
        root = Path(artifact_dir)
        bundle = torch.load(root / "bundle.pt", map_location="cpu", weights_only=False)
        preproc: CohortPreprocessor = joblib.load(root / "preprocessor.joblib")
        dims = bundle["feature_dims"]

        model = PoESurvivalModel(
            clinical_dim=dims["clinical"],
            mri_dim=dims["mri"],
            pet_dim=dims["pet"],
            hidden_dim=bundle["hidden_dim"],
            num_intervals=bundle["num_intervals"],
            fusion_mode=bundle.get("fusion_mode", "poe"),
        )
        model.load_state_dict(bundle["survival_state"])

        pet_net = PETPredictorNet(
            hidden_dim=bundle["hidden_dim"],
            num_intervals=bundle["num_intervals"],
        )
        pet_net.load_state_dict(bundle["pet_net_state"])

        return cls(
            model=model,
            pet_net=pet_net,
            preprocessor=preproc,
            headline_metrics=bundle.get("headline_metrics", {}),
            model_version=f"trained-{root.name}",
        )

    @classmethod
    def create_default_or_load(cls) -> "TriageInferenceService":
        """Load configured artifact directory or build an untrained baseline fallback for schema testing."""
        env_dir = os.environ.get("PET_TRIAGE_ARTIFACT_DIR")
        if env_dir and (Path(env_dir) / "bundle.pt").exists():
            return cls.from_artifact_dir(env_dir)

        default_dir = Path("artifacts/latest")
        if (default_dir / "bundle.pt").exists():
            return cls.from_artifact_dir(default_dir)

        # Fallback lightweight initialization using synthetic schema fit so API starts out-of-the-box
        from pet_triage.data.synthetic import generate_synthetic_adni_cohorts

        cohort_a, _, _ = generate_synthetic_adni_cohorts(seed=42, n_cohort_a=120, n_cohort_b=0, n_external_aibl=0)
        preproc = CohortPreprocessor().fit(cohort_a)
        dims = preproc.feature_dims
        model = PoESurvivalModel(dims["clinical"], dims["mri"], dims["pet"], hidden_dim=32)
        pet_net = PETPredictorNet(hidden_dim=32)
        return cls(
            model=model,
            pet_net=pet_net,
            preprocessor=preproc,
            headline_metrics={"note": "Demo fallback weights; run training runner for real ADNI weights."},
            model_version="demo-fallback",
        )

    @staticmethod
    def _has_any_valid_value(d: dict[str, Any] | None, allowed_cols: list[str]) -> bool:
        if not d:
            return False
        for col in allowed_cols:
            val = d.get(col)
            if val is not None and val != "" and not (isinstance(val, float) and np.isnan(val)):
                return True
        return False

    @torch.no_grad()
    def predict(
        self,
        clinical: dict[str, Any] | None = None,
        mri: dict[str, Any] | None = None,
        pet: dict[str, Any] | None = None,
        threshold: float = 0.25,
    ) -> dict[str, Any]:
        """Run availability-robust survival prediction & PET value estimation in memory."""
        c_clean, c_pii = strip_pii_fields(clinical or {})
        m_clean, m_pii = strip_pii_fields(mri or {})
        p_clean, p_pii = strip_pii_fields(pet or {})
        stripped_pii = sorted(set(c_pii + m_pii + p_pii))

        has_c = int(self._has_any_valid_value(c_clean, CLINICAL_COLS))
        has_m = int(self._has_any_valid_value(m_clean, MRI_FREESURFER_COLS))
        has_p = int(self._has_any_valid_value(p_clean, PET_COLS))

        if has_c + has_m + has_p == 0:
            raise ValueError("At least one modality (clinical, mri, or pet) must contain valid values.")

        merged: dict[str, Any] = {col: np.nan for col in CLINICAL_COLS + MRI_FREESURFER_COLS + PET_COLS}
        merged.update(c_clean)
        merged.update(m_clean)
        merged.update(p_clean)
        df_row = pd.DataFrame([merged])

        feats = self.preprocessor.transform_all(df_row)
        xc = torch.tensor(feats["clinical"], dtype=torch.float32)
        xm = torch.tensor(feats["mri"], dtype=torch.float32)
        xp = torch.tensor(feats["pet"], dtype=torch.float32)
        mask = torch.tensor([[float(has_c), float(has_m), float(has_p)]], dtype=torch.float32)

        out = self.model(xc, xm, xp, mask)
        risk_curve = [round(float(x), 4) for x in out["risk"][0].cpu().numpy()]
        risk_24m = risk_curve[3]

        # Normalized expert precision shares at 24m (interval index 3)
        tau_c = float(out["tau_clinical"][0, 3]) * has_c
        tau_m = float(out["tau_mri"][0, 3]) * has_m
        tau_p = float(out["tau_pet"][0, 3]) * has_p
        tau_sum = max(tau_c + tau_m + tau_p, 1e-6)

        present = [name for name, flag in (("Clinical", has_c), ("MRI", has_m), ("PET", has_p)) if flag]
        pattern_label = " + ".join(present)

        pet_triage = None
        if has_p == 0:
            sim = simulate_pet_value(
                self.model,
                self.pet_net,
                xc,
                xm,
                torch.zeros_like(xp),
                mask,
                threshold=threshold,
                n_mc_samples=200,
            )
            p_flip = float(sim["p_decision_flip"][0])
            nb_gain = float(sim["expected_net_benefit_gain"][0])
            if p_flip >= 0.25 or nb_gain >= 0.015:
                rec = "Amyloid PET Recommended (High Prognostic Value)"
            elif p_flip >= 0.12:
                rec = "Borderline — Consider Clinical Context"
            else:
                rec = "Low Added Value — Defer Amyloid PET"
            pet_triage = {
                "recommendation": rec,
                "p_decision_flip": round(p_flip, 4),
                "expected_net_benefit_gain": round(nb_gain, 5),
                "expected_post_pet_risk_24m": round(float(sim["expected_post_risk_24m"][0]), 4),
                "post_pet_risk_std": round(float(sim["post_risk_std"][0]), 4),
                "referral_threshold": threshold,
            }

        return {
            "model_version": self.model_version,
            "availability_pattern": pattern_label,
            "horizons_months": [6, 12, 18, 24, 30, 36],
            "cumulative_conversion_risk": risk_curve,
            "risk_24m": risk_24m,
            "expert_precision_share_24m": {
                "clinical": round(tau_c / tau_sum, 4),
                "mri": round(tau_m / tau_sum, 4),
                "pet": round(tau_p / tau_sum, 4),
            },
            "pet_triage": pet_triage,
            "pii_fields_stripped": stripped_pii,
            "disclaimer": (
                "Research & decision-support prototype only. Not an FDA/CE-cleared medical diagnosis. "
                "Consult a qualified neurologist before making clinical decisions."
            ),
        }
