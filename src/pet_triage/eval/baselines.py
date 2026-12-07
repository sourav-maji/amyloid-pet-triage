"""Comparable baseline models (B1, B2, B3, B4, B5, B8) on identical folds & survival outcome."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from pet_triage.data.dataset import CohortPreprocessor, MultimodalSurvivalDataset, compute_ipcw_24m
from pet_triage.data.survival_builder import discrete_targets_from_dataframe
from pet_triage.eval.metrics import calibration_metrics_24m, integrated_brier_score, time_dependent_auc, unos_c_index
from pet_triage.models.losses import discrete_survival_nll
from pet_triage.models.poe_survival import PoESurvivalModel, hazards_to_risk


class _DiscreteLinearSurvival(nn.Module):
    """Discrete-time proportional hazards / logistic-hazard linear benchmark (Cox-like)."""

    def __init__(self, in_dim: int, num_intervals: int = 6) -> None:
        super().__init__()
        self.baseline_logits = nn.Parameter(torch.full((1, num_intervals), -2.0))
        self.beta = nn.Linear(in_dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.baseline_logits + self.beta(x)
        return torch.sigmoid(logits)


class _ConcatDropoutSurvival(nn.Module):
    """B4 baseline: concatenated features + random modality dropout during training."""

    def __init__(self, total_dim: int, hidden_dim: int = 64, num_intervals: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(total_dim + 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_intervals),
        )

    def forward(self, x_c: torch.Tensor, x_m: torch.Tensor, x_p: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        xc = x_c * mask[:, 0:1]
        xm = x_m * mask[:, 1:2]
        xp = x_p * mask[:, 2:3]
        return torch.sigmoid(self.net(torch.cat([xc, xm, xp, mask], dim=1)))


class _SoftmaxAttentionSurvival(nn.Module):
    """B8 baseline: attention fusion with softmax gates (illustrates gate-collapse baseline)."""

    def __init__(self, dims: tuple[int, int, int], hidden_dim: int = 64, num_intervals: int = 6) -> None:
        super().__init__()
        self.encoders = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
                for d in dims
            ]
        )
        self.gate = nn.Linear(hidden_dim, 1)
        self.head = nn.Linear(hidden_dim, num_intervals)

    def forward(self, x_c: torch.Tensor, x_m: torch.Tensor, x_p: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        xs = (x_c, x_m, x_p)
        embs = torch.stack([enc(x) for enc, x in zip(self.encoders, xs)], dim=1)  # [B, 3, H]
        raw_scores = self.gate(embs).squeeze(-1)  # [B, 3]
        raw_scores = raw_scores.masked_fill(mask < 0.5, -1e9)
        attn = torch.softmax(raw_scores, dim=1).unsqueeze(-1)
        fused = (embs * attn).sum(dim=1)
        return torch.sigmoid(self.head(fused))


def _train_linear_survival(
    x_tr: np.ndarray,
    li_tr: np.ndarray,
    ev_tr: np.ndarray,
    x_te: np.ndarray,
    num_intervals: int = 6,
    epochs: int = 40,
    lr: float = 2e-2,
) -> np.ndarray:
    model = _DiscreteLinearSurvival(x_tr.shape[1], num_intervals=num_intervals)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    ds = TensorDataset(
        torch.tensor(x_tr, dtype=torch.float32),
        torch.tensor(li_tr, dtype=torch.long),
        torch.tensor(ev_tr, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, lib, evb in loader:
            h = model(xb)
            loss = discrete_survival_nll(h, lib, evb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        h_te = model(torch.tensor(x_te, dtype=torch.float32))
        return hazards_to_risk(h_te).numpy()


def _eval_risk_matrix(
    name: str,
    risk_matrix: np.ndarray,
    df_test: pd.DataFrame,
    g_surv: dict[int, float],
) -> dict[str, float | str]:
    li, ev = discrete_targets_from_dataframe(df_test, num_intervals=risk_matrix.shape[1])
    known_24 = df_test["known_24m"].to_numpy(dtype=np.float64)
    y_24 = df_test["y_24m"].to_numpy(dtype=np.float64)
    ipcw = compute_ipcw_24m(li, ev, known_24, y_24, g_surv)
    risk_24 = risk_matrix[:, 3]
    cal = calibration_metrics_24m(y_24, known_24, ipcw, risk_24)
    return {
        "baseline": name,
        "unos_c_index": round(unos_c_index(li, ev, risk_24, g_surv), 4),
        "auc_24m": round(time_dependent_auc(li, ev, risk_24, 4, g_surv), 4),
        "ibs": round(integrated_brier_score(li, ev, risk_matrix, g_surv), 4),
        "ece_24m": round(cal["ece_24m"], 4),
    }


def run_all_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preprocessor: CohortPreprocessor,
    g_surv: dict[int, float],
    epochs: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Train and evaluate B1, B2, B3, B4, B5, and B8 on Cohort A test fold (Full & No-PET)."""
    torch.manual_seed(seed)
    li_tr, ev_tr = discrete_targets_from_dataframe(train_df)
    tr_feats = preprocessor.transform_all(train_df)
    te_feats = preprocessor.transform_all(test_df)

    results: list[dict[str, float | str]] = []

    # B1: Clinical-only Cox-like discrete benchmark
    r_b1 = _train_linear_survival(tr_feats["clinical"], li_tr, ev_tr, te_feats["clinical"], epochs=epochs)
    results.append(_eval_risk_matrix("B1_Clinical_Cox (C)", r_b1, test_df, g_surv))

    # B2: Minimal strong model (MMSE, fs_vol_01, Centiloid, APOE4)
    minimal_cols = [c for c in ("mmse", "fs_vol_01", "centiloid", "apoe4") if c in train_df.columns]
    if minimal_cols:
        tr_min = train_df[minimal_cols].fillna(train_df[minimal_cols].median()).to_numpy(dtype=np.float32)
        te_min = test_df[minimal_cols].fillna(train_df[minimal_cols].median()).to_numpy(dtype=np.float32)
        mean = tr_min.mean(axis=0, keepdims=True)
        std = tr_min.std(axis=0, keepdims=True) + 1e-6
        r_b2 = _train_linear_survival((tr_min - mean) / std, li_tr, ev_tr, (te_min - mean) / std, epochs=epochs)
        results.append(_eval_risk_matrix("B2_Minimal_Strong (Full)", r_b2, test_df, g_surv))

    # B3: Median imputation + linear survival across all modalities
    x_tr_all = np.concatenate([tr_feats["clinical"], tr_feats["mri"], tr_feats["pet"]], axis=1)
    x_te_all = np.concatenate([te_feats["clinical"], te_feats["mri"], te_feats["pet"]], axis=1)
    r_b3 = _train_linear_survival(x_tr_all, li_tr, ev_tr, x_te_all, epochs=epochs)
    results.append(_eval_risk_matrix("B3_Imputation_Cox (Full)", r_b3, test_df, g_surv))

    # Shared PyTorch datasets for B4, B5, B8
    tr_ds = MultimodalSurvivalDataset(train_df, preprocessor, g_surv=g_surv)
    te_ds = MultimodalSurvivalDataset(test_df, preprocessor, g_surv=g_surv)
    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)

    dims = preprocessor.feature_dims
    # B4: Concatenation + modality dropout
    b4 = _ConcatDropoutSurvival(dims["clinical"] + dims["mri"] + dims["pet"])
    opt4 = torch.optim.AdamW(b4.parameters(), lr=1e-3)
    b4.train()
    for _ in range(epochs):
        for batch in tr_loader:
            m = batch["mask"]
            drop = (torch.rand_like(m) > 0.35).float() * m
            empty = drop.sum(dim=1) == 0
            if empty.any():
                drop[empty] = m[empty]
            h = b4(batch["clinical"], batch["mri"], batch["pet"], drop)
            loss = discrete_survival_nll(h, batch["last_interval"], batch["event"])
            opt4.zero_grad()
            loss.backward()
            opt4.step()
    b4.eval()
    with torch.no_grad():
        no_pet_mask = torch.tensor([[1.0, 1.0, 0.0]]).expand(len(te_ds), -1)
        r_b4_nopet = hazards_to_risk(b4(te_ds.x_clinical, te_ds.x_mri, te_ds.x_pet, no_pet_mask)).numpy()
        results.append(_eval_risk_matrix("B4_Concat_Dropout (No PET)", r_b4_nopet, test_df, g_surv))

    # B5: Unregularized PoE (survival loss only)
    b5 = PoESurvivalModel(dims["clinical"], dims["mri"], dims["pet"])
    opt5 = torch.optim.AdamW(b5.parameters(), lr=1e-3)
    b5.train()
    for _ in range(epochs):
        for batch in tr_loader:
            out = b5(batch["clinical"], batch["mri"], batch["pet"], batch["mask"])
            loss = discrete_survival_nll(out["hazards"], batch["last_interval"], batch["event"])
            opt5.zero_grad()
            loss.backward()
            opt5.step()
    b5.eval()
    with torch.no_grad():
        no_pet_mask = torch.tensor([[1.0, 1.0, 0.0]]).expand(len(te_ds), -1)
        r_b5_nopet = b5(te_ds.x_clinical, te_ds.x_mri, te_ds.x_pet, no_pet_mask)["risk"].numpy()
        results.append(_eval_risk_matrix("B5_Unreg_PoE (No PET)", r_b5_nopet, test_df, g_surv))

    # B8: Softmax attention gates
    b8 = _SoftmaxAttentionSurvival((dims["clinical"], dims["mri"], dims["pet"]))
    opt8 = torch.optim.AdamW(b8.parameters(), lr=1e-3)
    b8.train()
    for _ in range(epochs):
        for batch in tr_loader:
            h = b8(batch["clinical"], batch["mri"], batch["pet"], batch["mask"])
            loss = discrete_survival_nll(h, batch["last_interval"], batch["event"])
            opt8.zero_grad()
            loss.backward()
            opt8.step()
    b8.eval()
    with torch.no_grad():
        no_pet_mask = torch.tensor([[1.0, 1.0, 0.0]]).expand(len(te_ds), -1)
        r_b8_nopet = hazards_to_risk(b8(te_ds.x_clinical, te_ds.x_mri, te_ds.x_pet, no_pet_mask)).numpy()
        results.append(_eval_risk_matrix("B8_Softmax_Attn (No PET)", r_b8_nopet, test_df, g_surv))

    return pd.DataFrame(results)
