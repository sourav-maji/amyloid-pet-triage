"""Patient-level cross-validation, train-fold preprocessing, and PyTorch Dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from pet_triage.data.schema import ModalityName, get_active_columns
from pet_triage.data.survival_builder import discrete_targets_from_dataframe


def make_patient_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create patient-level stratified group folds across combined Cohort A + B."""
    strat_key = df["cohort"].astype(str) + "_" + df["event"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(splitter.split(df, y=strat_key, groups=df["patient_id"]))


def estimate_censoring_km(
    last_interval: np.ndarray,
    event: np.ndarray,
    num_intervals: int = 6,
) -> dict[int, float]:
    """Fit Kaplan-Meier survival function G(t) = P(C > t) for censoring on training fold.

    Censoring events occur when event == 0 and last_interval < num_intervals (or at last_interval).
    Used strictly within training folds to compute IPCW weights for 24m Brier calibration
    and Uno's C-index.
    """
    g_surv: dict[int, float] = {0: 1.0}
    cur_g = 1.0
    for k in range(1, num_intervals + 1):
        at_risk = int(np.sum(last_interval >= k))
        # Censoring occurs at interval k when event == 0 and last_interval == k
        censored_k = int(np.sum((last_interval == k) & (event == 0)))
        if at_risk > 0:
            cur_g = cur_g * max(1.0 - censored_k / at_risk, 1e-4)
        g_surv[k] = float(np.clip(cur_g, 0.05, 1.0))
    return g_surv


def compute_ipcw_24m(
    last_interval: np.ndarray,
    event: np.ndarray,
    known_24m: np.ndarray,
    y_24m: np.ndarray,
    g_surv: dict[int, float],
    landmark_interval: int = 4,
) -> np.ndarray:
    """Compute stabilized IPCW weights for 24-month (k=4) Brier score calibration."""
    weights = np.zeros(len(last_interval), dtype=np.float32)
    for i in range(len(last_interval)):
        if known_24m[i] == 0:
            weights[i] = 0.0
            continue
        if y_24m[i] == 1:
            t_idx = min(int(last_interval[i]), landmark_interval)
            g_val = g_surv.get(max(t_idx - 1, 0), 1.0)
        else:
            g_val = g_surv.get(landmark_interval, 1.0)
        weights[i] = float(np.clip(1.0 / max(g_val, 0.05), 0.1, 10.0))

    positive_mask = weights > 0
    if positive_mask.any():
        weights[positive_mask] = weights[positive_mask] / np.mean(weights[positive_mask])
    return weights


@dataclass
class ModalityScaler:
    """Imputer + scaler + missing-flag specification fitted strictly on training data."""

    columns: list[str]
    imputer: SimpleImputer
    scaler: StandardScaler

    @property
    def output_dim(self) -> int:
        # Standardized feature values + binary missing-value indicators
        return len(self.columns) * 2


class CohortPreprocessor:
    """Leakage-free preprocessing for Clinical, MRI, and PET modalities."""

    def __init__(
        self,
        exclude_cdrsb: bool = False,
        reduced_clinical: bool = False,
        use_atrophy_rate: bool = True,
    ) -> None:
        self.active_cols = get_active_columns(
            exclude_cdrsb=exclude_cdrsb,
            reduced_clinical=reduced_clinical,
            use_atrophy_rate=use_atrophy_rate,
        )
        self.scalers: dict[ModalityName, ModalityScaler] = {}

    @property
    def feature_dims(self) -> dict[ModalityName, int]:
        return {m: len(cols) * 2 for m, cols in self.active_cols.items()}

    def fit(self, train_df: pd.DataFrame) -> "CohortPreprocessor":
        """Fit per-modality median imputer and standard scaler on observed train rows."""
        flag_map = {"clinical": "has_clinical", "mri": "has_mri", "pet": "has_pet"}
        for mod, cols in self.active_cols.items():
            sub_df = train_df
            flag_col = flag_map[mod]
            if flag_col in train_df.columns:
                observed = train_df[train_df[flag_col] == 1]
                if not observed.empty:
                    sub_df = observed

            raw = self._extract_raw(sub_df, cols)
            imputer = SimpleImputer(strategy="median")
            imputed = imputer.fit_transform(raw)
            scaler = StandardScaler()
            scaler.fit(imputed)
            self.scalers[mod] = ModalityScaler(columns=list(cols), imputer=imputer, scaler=scaler)
        return self

    def transform_modality(self, df: pd.DataFrame, mod: ModalityName) -> np.ndarray:
        """Transform a single modality into [scaled_features | missing_indicators]."""
        spec = self.scalers[mod]
        raw = self._extract_raw(df, spec.columns)
        missing_flags = np.isnan(raw).astype(np.float32)
        imputed = spec.imputer.transform(raw)
        scaled = spec.scaler.transform(imputed).astype(np.float32)
        return np.concatenate([scaled, missing_flags], axis=1)

    def transform_all(self, df: pd.DataFrame) -> dict[ModalityName, np.ndarray]:
        """Transform all three modalities."""
        return {mod: self.transform_modality(df, mod) for mod in ("clinical", "mri", "pet")}

    @staticmethod
    def _extract_raw(df: pd.DataFrame, cols: Iterable[str]) -> np.ndarray:
        out = np.full((len(df), len(list(cols))), np.nan, dtype=np.float64)
        for idx, col in enumerate(cols):
            if col in df.columns:
                out[:, idx] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        return out


class MultimodalSurvivalDataset(Dataset):
    """PyTorch dataset yielding per-modality tensors, availability masks, and survival targets."""

    def __init__(
        self,
        df: pd.DataFrame,
        preprocessor: CohortPreprocessor,
        g_surv: dict[int, float] | None = None,
        num_intervals: int = 6,
    ) -> None:
        features = preprocessor.transform_all(df)
        self.x_clinical = torch.tensor(features["clinical"], dtype=torch.float32)
        self.x_mri = torch.tensor(features["mri"], dtype=torch.float32)
        self.x_pet = torch.tensor(features["pet"], dtype=torch.float32)

        self.has_clinical = torch.tensor(
            df["has_clinical"].to_numpy(dtype=np.float32) if "has_clinical" in df else np.ones(len(df), dtype=np.float32)
        )
        self.has_mri = torch.tensor(
            df["has_mri"].to_numpy(dtype=np.float32) if "has_mri" in df else np.ones(len(df), dtype=np.float32)
        )
        self.has_pet = torch.tensor(
            df["has_pet"].to_numpy(dtype=np.float32) if "has_pet" in df else np.ones(len(df), dtype=np.float32)
        )

        last_interval, event = discrete_targets_from_dataframe(df, num_intervals=num_intervals)
        self.last_interval = torch.tensor(last_interval, dtype=torch.long)
        self.event = torch.tensor(event, dtype=torch.float32)

        known_24m = df["known_24m"].to_numpy(dtype=np.float32) if "known_24m" in df else np.zeros(len(df), dtype=np.float32)
        y_24m = df["y_24m"].to_numpy(dtype=np.float32) if "y_24m" in df else np.zeros(len(df), dtype=np.float32)
        self.known_24m = torch.tensor(known_24m, dtype=torch.float32)
        self.y_24m = torch.tensor(y_24m, dtype=torch.float32)

        if g_surv is not None:
            ipcw = compute_ipcw_24m(last_interval, event, known_24m, y_24m, g_surv)
        else:
            ipcw = known_24m.copy()
        self.ipcw_24m = torch.tensor(ipcw, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.last_interval)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "clinical": self.x_clinical[idx],
            "mri": self.x_mri[idx],
            "pet": self.x_pet[idx],
            "mask": torch.stack([self.has_clinical[idx], self.has_mri[idx], self.has_pet[idx]]),
            "last_interval": self.last_interval[idx],
            "event": self.event[idx],
            "known_24m": self.known_24m[idx],
            "y_24m": self.y_24m[idx],
            "ipcw_24m": self.ipcw_24m[idx],
        }
