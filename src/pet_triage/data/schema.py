"""Canonical feature schema and modality availability patterns."""

from __future__ import annotations

from typing import Literal

ModalityName = Literal["clinical", "mri", "pet"]

# 7 non-empty availability patterns across (Clinical, MRI, PET)
ALL_PATTERNS: list[tuple[str, tuple[ModalityName, ...]]] = [
    ("Full (C+M+P)", ("clinical", "mri", "pet")),
    ("No PET (C+M)", ("clinical", "mri")),
    ("Clinical + PET (C+P)", ("clinical", "pet")),
    ("Clinical only (C)", ("clinical",)),
    ("MRI only (M)", ("mri",)),
    ("MRI + PET (M+P)", ("mri", "pet")),
    ("PET only (P)", ("pet",)),
]

CLINICAL_COLS: list[str] = [
    "age",
    "sex",
    "education",
    "mmse",
    "adas13",
    "cdrsb",
    "faq",
    "apoe4",
]

CLINICAL_REDUCED_COLS: list[str] = [
    "age",
    "sex",
    "education",
    "mmse",
]

# 14 FreeSurfer regional volumes normalized by intracranial volume (ICV)
FREESURFER_VOLUME_COLS: list[str] = [f"fs_vol_{i:02d}" for i in range(1, 15)]
MRI_ATROPHY_COL: str = "hippocampal_atrophy_rate"
MRI_FREESURFER_COLS: list[str] = FREESURFER_VOLUME_COLS + [MRI_ATROPHY_COL]

# Amyloid PET Centiloid and tracer indicators (0=AV45, 1=FBB, 2=PIB or numeric code)
PET_COLS: list[str] = ["centiloid", "tracer_code"]

METADATA_COLS: list[str] = [
    "patient_id",
    "cohort",
    "adni_phase",
    "time_months",
    "event",
    "last_interval",
    "reverted_to_cn",
    "known_24m",
    "y_24m",
    "has_clinical",
    "has_mri",
    "has_pet",
]


def get_active_columns(
    exclude_cdrsb: bool = False,
    reduced_clinical: bool = False,
    use_atrophy_rate: bool = True,
) -> dict[ModalityName, list[str]]:
    """Return active feature column names per modality under study sensitivity flags."""
    if reduced_clinical:
        clin = list(CLINICAL_REDUCED_COLS)
    else:
        clin = [c for c in CLINICAL_COLS if not (exclude_cdrsb and c == "cdrsb")]

    mri = list(FREESURFER_VOLUME_COLS)
    if use_atrophy_rate:
        mri.append(MRI_ATROPHY_COL)

    return {
        "clinical": clin,
        "mri": mri,
        "pet": list(PET_COLS),
    }
