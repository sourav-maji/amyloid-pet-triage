"""Tests for FastAPI endpoints, subset predictions, and PII stripping."""

from fastapi.testclient import TestClient

from pet_triage.api.app import app

client = TestClient(app)


def test_health_and_sample() -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_sample = client.get("/sample")
    assert r_sample.status_code == 200
    payload = r_sample.json()
    assert "clinical" in payload and "mri" in payload


def test_predict_subsets_and_pii_stripping() -> None:
    sample = client.get("/sample").json()
    sample["clinical"]["patient_name"] = "John Doe"
    sample["clinical"]["email"] = "john@example.com"

    # 1. No-PET (C + M) -> triggers PET triage recommendation
    r_nopet = client.post("/predict", json=sample)
    assert r_nopet.status_code == 200
    d_nopet = r_nopet.json()
    assert d_nopet["availability_pattern"] == "Clinical + MRI"
    assert d_nopet["pet_triage"] is not None
    assert "recommendation" in d_nopet["pet_triage"]
    assert set(d_nopet["pii_fields_stripped"]) == {"email", "patient_name"}
    assert len(d_nopet["cumulative_conversion_risk"]) == 6

    # 2. Full (C + M + P) -> pet_triage should be None
    full_payload = dict(sample, pet={"centiloid": 68.0, "tracer_code": 0.0})
    r_full = client.post("/predict", json=full_payload)
    assert r_full.status_code == 200
    assert r_full.json()["availability_pattern"] == "Clinical + MRI + PET"
    assert r_full.json()["pet_triage"] is None

    # 3. Clinical only
    r_clin = client.post("/predict", json={"clinical": {"age": 74, "mmse": 26}})
    assert r_clin.status_code == 200
    assert r_clin.json()["availability_pattern"] == "Clinical"

    # 4. Empty request -> HTTP 400
    r_empty = client.post("/predict", json={})
    assert r_empty.status_code == 400
