"""Typed configuration loader for study, model, training, and PET policy settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class StudyConfig:
    """Study design parameters for discrete-time MCI-to-AD survival."""

    name: str = "amyloid_pet_triage_v5"
    interval_months: int = 6
    num_intervals: int = 6
    visit_window_days: int = 90
    landmark_months: int = 24
    exclude_reverters: bool = False
    exclude_cdrsb: bool = False
    reduced_clinical: bool = False


@dataclass
class CVConfig:
    """Cross-validation splitting parameters."""

    n_splits: int = 5
    n_repeats: int = 1
    random_state: int = 42
    val_fraction: float = 0.15


@dataclass
class ModelConfig:
    """Architecture configuration for modality experts and fusion."""

    hidden_dim: int = 64
    dropout: float = 0.15
    fusion_mode: str = "poe"
    use_atrophy_rate: bool = True
    use_mri_image_embeddings: bool = False


@dataclass
class TrainingConfig:
    """Optimizer and multi-loss weighting parameters."""

    epochs: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lambda_consistency: float = 0.5
    lambda_balance: float = 0.3
    lambda_calibration: float = 1.0
    min_subsets_per_step: int = 2
    device: str = "cpu"


@dataclass
class PetPolicyConfig:
    """Monte Carlo simulation and decision-curve parameters for PET triage."""

    n_mc_samples: int = 200
    default_threshold: float = 0.25
    thresholds: list[float] = field(default_factory=lambda: [0.15, 0.20, 0.25, 0.30, 0.35])
    pet_epochs: int = 30
    pet_lr: float = 1e-3


@dataclass
class AppConfig:
    """Top-level configuration container."""

    study: StudyConfig = field(default_factory=StudyConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    pet_policy: PetPolicyConfig = field(default_factory=PetPolicyConfig)
    data_dir: str = "data"
    artifacts_dir: str = "artifacts"


def _merge_dataclass(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
    return cls(**valid)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load YAML configuration, falling back to defaults when omitted."""
    if path is None:
        return AppConfig()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    paths = data.get("paths", {})
    return AppConfig(
        study=_merge_dataclass(StudyConfig, data.get("study")),
        cv=_merge_dataclass(CVConfig, data.get("cv")),
        model=_merge_dataclass(ModelConfig, data.get("model")),
        training=_merge_dataclass(TrainingConfig, data.get("training")),
        pet_policy=_merge_dataclass(PetPolicyConfig, data.get("pet_policy")),
        data_dir=paths.get("data_dir", "data"),
        artifacts_dir=paths.get("artifacts_dir", "artifacts"),
    )
