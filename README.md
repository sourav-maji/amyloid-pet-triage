# Amyloid PET Triage: Availability-Robust MCI-to-AD Survival Platform

**"Who needs an amyloid PET? Availability-robust survival prediction of MCI-to-Alzheimer's conversion with a per-patient value of PET."**

Full specification: see [PRD.md](./PRD.md).

> **Disclaimer:** For academic research and decision-support prototyping only. Not a certified diagnostic medical device. Do **not** commit real ADNI/AIBL patient data or trained private data exports to GitHub (`data/` and `artifacts/` are git-ignored by default).

---

## Project Structure

```text
amyloid-pet-triage/
├── PRD.md                           # Full Product & Research Requirements Document
├── configs/study_config.yaml        # Cohort intervals, +/-90d window, loss weights, PET policy settings
├── src/pet_triage/
│   ├── data/                        # ADNI/AIBL schema, +/-90d survival builder, CV splits, synthetic generator
│   ├── models/                      # 3 modality experts, PoE/Evidential fusion, 4 losses, PET policy, 3D MRI hook
│   ├── eval/                        # Uno's C-index, td-AUC (12/24/36m), IBS, ECE, DCA Net Benefit, Baselines B1-B8
│   ├── train/runner.py              # 5-fold patient-level CV training + evaluation + bundle exporter
│   └── api/                         # FastAPI inference server + PII stripping + zero-retention scan check
├── web/                             # Free-hostable HTML/JS interactive UI
├── tests/                           # Pytest suite (9 automated tests)
└── Dockerfile                       # Ready for Hugging Face Spaces (16 GB RAM free tier)
```

---

## Step-by-Step Running Instructions

### 1. Create & Activate Python Environment (Python 3.10–3.12)

```bash
git clone https://github.com/<YOUR_USERNAME>/amyloid-pet-triage.git
cd amyloid-pet-triage

python3.12 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell

pip install -e ".[dev]"
```

### 2. Verify Everything Works (Run Automated Tests)

```bash
pytest -v
```
Expected output: `9 passed`.

### 3. Run End-to-End Pipeline on Synthetic Data (Sanity Check)

This generates synthetic Cohort A (`709` patients), Cohort B (`1,215` patients), and external AIBL (`240` patients), runs 5-fold patient-level CV, trains the 3-expert PoE survival model + 4 losses + Baselines + PET Value simulator, and saves outputs into `artifacts/synthetic_run/`:

```bash
python -m pet_triage.train.runner \
  --mode synthetic \
  --epochs 15 \
  --n-splits 5 \
  --output-dir artifacts/synthetic_run
```

Inspect the generated files:
- `artifacts/synthetic_run/summary_report.json` — headline worst-pattern C-index/AUC & ECE gap
- `artifacts/synthetic_run/pattern_metrics.csv` — all 7 modality availability patterns
- `artifacts/synthetic_run/baseline_comparison.csv` — `B1`, `B2`, `B3`, `B4`, `B5`, `B8`
- `artifacts/synthetic_run/pet_triage_curve.csv` — Net Benefit recovery across top 10%–100% scanned
- `artifacts/synthetic_run/bundle.pt` & `preprocessor.joblib` — deployable model bundle

### 4. Train on Your Real ADNI / AIBL Data

1. Export your prepared Cohort A and Cohort B tables (and optional AIBL external table) as CSVs containing:
   - **Required metadata/outcome:** `patient_id`, `time_months`, `event` (`1`=AD, `0`=censored), optional `last_interval`, `reverted_to_cn`, `known_24m`, `y_24m`, `has_clinical`, `has_mri`, `has_pet`
   - *(Or build directly from longitudinal visit rows using `pet_triage.data.survival_builder.build_survival_cohort`)*
   - **Clinical columns:** `age`, `sex`, `education`, `mmse`, `adas13`, `cdrsb`, `faq`, `apoe4`
   - **MRI columns:** `fs_vol_01` ... `fs_vol_14` (ICV-normalized FreeSurfer volumes) + `hippocampal_atrophy_rate`
   - **PET columns:** `centiloid`, `tracer_code`
2. Run real-data 5-fold CV training:
   ```bash
   python -m pet_triage.train.runner \
     --mode csv \
     --config configs/study_config.yaml \
     --cohort-a-csv data/cohort_a.csv \
     --cohort-b-csv data/cohort_b.csv \
     --external-csv data/aibl.csv \
     --output-dir artifacts/latest
   ```
3. Run sensitivity checks:
   ```bash
   # Exclude reverters to CN
   python -m pet_triage.train.runner --mode csv --cohort-a-csv data/cohort_a.csv --exclude-reverters --output-dir artifacts/no_reverters

   # Remove CDR-SB (criterion-contamination check)
   python -m pet_triage.train.runner --mode csv --cohort-a-csv data/cohort_a.csv --exclude-cdrsb --output-dir artifacts/no_cdrsb

   # Reduced primary-care clinical set (age, sex, education, MMSE only)
   python -m pet_triage.train.runner --mode csv --cohort-a-csv data/cohort_a.csv --reduced-clinical --output-dir artifacts/reduced_clinical
   ```

### 5. Launch the Web App Locally

Once `artifacts/latest/bundle.pt` exists (or using the built-in fallback weights), start the web server:

```bash
uvicorn pet_triage.api.app:app --reload --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser, click **Load Sample MCI Patient (No PET)**, and click **Run Survival & PET Triage** (API docs are also available at `http://127.0.0.1:8000/docs`).

---

## Free ($0/Month) Cloud Deployment

- **Hugging Face Spaces (Docker, 16 GB RAM Free):** Create a Docker Space, push this repository (without raw `data/`), and Hugging Face automatically builds `Dockerfile` and exposes the web app + API on port `7860`.
- **Vercel (Optional Separate Frontend):** Deploy `web/` to Vercel and set `API_BASE_URL` in `web/app.js` to your Hugging Face Space URL.
