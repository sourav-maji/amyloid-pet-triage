"""FastAPI web server for availability-robust MCI-to-AD survival & PET triage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pet_triage.api.service import TriageInferenceService
from pet_triage.data.schema import FREESURFER_VOLUME_COLS

app = FastAPI(
    title="Amyloid PET Triage API",
    version="0.1.0",
    description="Availability-robust MCI-to-AD survival prediction and per-patient Value of Amyloid PET.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_service: TriageInferenceService | None = None


def get_service() -> TriageInferenceService:
    global _service
    if _service is None:
        _service = TriageInferenceService.create_default_or_load()
    return _service


class PredictRequest(BaseModel):
    clinical: dict[str, Any] | None = Field(default=None)
    mri: dict[str, Any] | None = Field(default=None)
    pet: dict[str, Any] | None = Field(default=None)
    threshold: float = Field(default=0.25, ge=0.05, le=0.95)


@app.get("/health")
def health() -> dict[str, Any]:
    svc = get_service()
    return {
        "status": "ok",
        "model_version": svc.model_version,
        "headline_metrics": svc.headline_metrics,
    }


@app.get("/sample")
def sample_patient() -> dict[str, Any]:
    """Return a de-identified sample MCI patient (borderline risk without PET)."""
    mri_sample = {col: -0.45 for col in FREESURFER_VOLUME_COLS}
    mri_sample["hippocampal_atrophy_rate"] = -0.028
    return {
        "clinical": {
            "age": 74.0,
            "sex": 1.0,
            "education": 16.0,
            "mmse": 26.0,
            "adas13": 19.5,
            "cdrsb": 1.5,
            "faq": 4.0,
            "apoe4": 1.0,
        },
        "mri": mri_sample,
        "pet": None,
        "threshold": 0.25,
    }


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    svc = get_service()
    try:
        return svc.predict(
            clinical=req.clinical,
            mri=req.mri,
            pet=req.pet,
            threshold=req.threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict/image-check")
async def check_uploaded_scan(file: UploadFile = File(...)) -> dict[str, Any]:
    """Validate an uploaded MRI scan in memory (zero disk retention) before Phase 2 3D encoding."""
    allowed_exts = {".png", ".jpg", ".jpeg", ".nii", ".gz", ".dcm"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{suffix}'. Allowed: {sorted(allowed_exts)}",
        )
    raw = await file.read()
    size_kb = round(len(raw) / 1024.0, 2)
    if len(raw) == 0 or len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File must be non-empty and <= 15 MB.")
    # Raw bytes go out of scope immediately (zero retention)
    return {
        "filename": file.filename,
        "size_kb": size_kb,
        "status": "validated_in_memory",
        "note": "Raw scan validated and discarded from memory; plug BrainMRI3DEncoder weights for direct raw-scan features.",
    }


WEB_DIR = Path(__file__).resolve().parents[3] / "web"
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(WEB_DIR / "index.html"))
