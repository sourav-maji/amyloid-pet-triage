# Product & Research Requirements Document (PRD): Availability-Robust MCI-to-AD Survival & Amyloid PET Triage Platform

> **Working Title & Core Thesis**
> **"Who needs an amyloid PET? Availability-robust survival prediction of MCI-to-Alzheimer's conversion with a per-patient value of PET"**
>
> This PRD unifies two tracks:
> 1. **Research Core (Priority — Publishable Paper & Model):** A discrete-time MCI-to-AD survival model using 3 Product-of-Experts (PoE) modality encoders (`Clinical`, `MRI`, `Amyloid PET`), 4 specialized training losses, strict worst-pattern calibration reporting across all 7 availability patterns, and a Monte Carlo per-patient **Value of PET** triage policy.
> 2. **Product Layer ($0-Hosted Web App -> Commercial SaaS):** A beginner-friendly, free-hosted web platform (Vercel + Hugging Face Spaces + Supabase + Stripe) serving the exact same trained model so clinicians, trial teams, or users can input clinical data and/or MRI images (with optional PET) to view 36-month conversion trajectories and an actionable **"Should Order Amyloid PET?"** recommendation.

> **Academic Data License vs. Commercial SaaS Boundary**
> - **ADNI & AIBL** are governed by research Data Use Agreements (DUAs) that restrict commercial resale of raw data or models trained exclusively under non-commercial terms.
> - **Actionable Rule:** Use ADNI (and external AIBL) to build, benchmark, publish the paper, and host a **non-commercial research/educational web demo**. Before charging paying SaaS customers via Stripe, verify DUA permissions or retrain/fine-tune production weights on commercially licensed clinical cohorts or partner clinic data.

---

## 1. Data & Study Design (ADNI Release: 01 Dec 2026)

### 1.1 Cohorts & Splitting Rules
Splits are enforced **strictly at the patient level across both cohorts** so no patient ever appears in both training and test folds.

| Metric | Cohort A (Evaluation Set for All 7 Patterns) | Cohort B (Extra Training Data — PET Optional) |
| :--- | :--- | :--- |
| **Inclusion Rule** | First MCI visit with QC'd MRI + amyloid PET within ±90 days | MCI index visit with MRI; PET optional (adds truly PET-missing patients, mostly ADNI1) |
| **Patients with Follow-Up** | **709** *(grew from 503 in binary v4 design)* | **1,215** |
| **Conversions within 36 Months** | **134** | **322** |
| **Censored Patients** | **575** | **893** |
| **Median Follow-Up** | **36.1 months** | **35.4 months** |
| **Kaplan–Meier Conversion (12 / 24 / 36m)** | **8.7% / 17.7% / 23.9%** | **12.0% / 24.9% / 32.8%** |
| **24-Month Binary Label Known** | **548** (105 converters) | **972** (259 converters) |
| **Reverted to Normal at Some Point** | **47** | **79** |
| **APOE ε4 Missing** | **7** | **7** |
| **PET Present / Missing** | **709 / 0** (all present; patterns simulated by masking) | **627 / 588** (ADNI1 has no amyloid PET) |

- **Cohort B Reporting:** Reported stratified by **ADNI phase** (plus a held-out ADNI phase used as an internal distribution-shift test).
- **External Validation:** Frozen model evaluated on **AIBL** for every modality pattern available there.

### 1.2 Survival Outcome Definition
- **Time Zero:** Index MCI visit; **Event:** First AD diagnosis; **Censoring:** Last follow-up visit without AD. Patients with zero follow-up visits after index contribute nothing and are excluded.
- **Discrete-Time Grid:** $K = 6$ intervals of **6 months** each, up to **36 months** ($k \in \{1, \dots, 6\}$). The model predicts discrete hazard (probability of converting in interval $k$ given survival up to $k - 1$).
- **Visit Windowing:** Every time boundary uses a **±90-day visit window**; each event or censoring time is matched to the nearest scheduled 6-month visit (preventing missed conversions at slightly late 24- and 36-month visits).
- **Reverters:** Reversion to normal cognition is **not** treated as an event; patients stay at risk. A dedicated **sensitivity analysis** excludes all reverters (47 in Cohort A, 79 in Cohort B).
- **24-Month Risk Anchor:** Explicit 24-month cumulative risk is extracted for direct comparison with literature, v4 baselines, IPCW Brier calibration, and Decision-Curve Analysis.

### 1.3 Modality Inputs & Feature Readiness

| Modality | Features | Current Status & Planned Expansion |
| :--- | :--- | :--- |
| **Clinical (`C`)** | Age, sex, education, MMSE, ADAS-Cog 13, CDR-SB, FAQ, APOE ε4 count + missingness flags | Built in Notebook 04; APOE ε4 to be added. *Reduced-clinical subset* (`Age, sex, education, MMSE` only) also evaluated for primary care. *Sensitivity check:* remove CDR-SB (criterion contamination check). |
| **MRI (`M`)** | 14 FreeSurfer volumes divided by ICV + hippocampal atrophy rate (when prior MRI exists) | Volumes built; **Stage 2 extension:** embeddings from a pretrained 3D brain MRI encoder (using raw MRI images). |
| **Amyloid PET (`P`)** | Centiloid + tracer (+ regional values if available in Berkeley table) | Centiloid built. |

---

## 2. Proposed Architecture & Training Losses

The **same single trained model** serves all 7 availability patterns at inference time without retraining.

```mermaid
flowchart LR
    C["Clinical Features (C)"] --> EC["Clinical Expert -> mu_C, tau_C"]
    M["MRI Volumes / 3D Image (M)"] --> EM["MRI Expert -> mu_M, tau_M"]
    P["Amyloid PET (P - Optional)"] --> EP["PET Expert -> mu_P, tau_P"]
    PR["Learned Prior Expert -> mu_0, tau_0"] --> POE["Precision-Weighted PoE Fusion (Observed Set S)"]

    EC --> POE
    EM --> POE
    EP --> POE

    POE --> HZ["Probit Uncertainty-Aware Hazard (k = 1..6 months..36m)"]
    HZ --> SURV["36-Month Survival Curve & 24m Risk"]

    EC --> PETNET["PET-Predictor Network (from C + M)"]
    EM --> PETNET
    PETNET -->|"Monte Carlo Sampling"| SIM["Simulate Fused 24m Risk With vs. Without PET"]
    SIM --> DCA["Per-Patient Value of PET & Referral Decision"]
```

### 2.1 Modality Experts & Product-of-Experts (PoE) Fusion
- **Modality Experts:** For each modality $m \in \{\text{Clinical}, \text{MRI}, \text{PET}\}$ and time interval $k \in \{1, \dots, 6\}$, an encoder outputs a hazard logit $\mu_{m,k}$ and positive precision $\tau_{m,k} > 0$ (higher $\tau$ = higher confidence). A learned **prior expert** $(\mu_0, \tau_0)$ is always included so sparse inputs remain well-defined.
- **Precision-Weighted PoE Fusion:** Over the observed set $S$, experts combine via their own precisions (preventing softmax gate collapse where one modality dominates without being confident), with a **probit approximation** accounting for remaining posterior uncertainty so uncertain predictions are less extreme. *(Evidential Beta-evidence fusion is tested as an ablation alternative.)*

### 2.2 Four Training Losses
For patient $i$ with observed modalities $A_i$, survived intervals $R_i$, last observed interval $k_i$, and event indicator $\delta_i$:
1. **Discrete-Time Survival Likelihood (Unweighted):** Fits conversion times while keeping right-censored patients; **no class weights** (avoids distorting probability calibration).
2. **Subset Consistency Loss:** Predictions with masked modality subsets must stay close to the full-modality teacher prediction (using stop-gradient `sg` on full prediction; treats PET as privileged information).
3. **Modality Balance Loss:** Single-expert survival likelihoods force each modality encoder to predict accurately on its own so image/MRI experts are not ignored.
4. **Calibration Loss:** **IPCW Brier Score at 24 months** (weights $w_i$ estimated strictly inside training folds). Loss weights $\lambda$ are tuned **only** on inner validation folds.

---

## 3. Headline Contribution: "Who Should Get an Amyloid PET Scan?"

For any patient currently lacking an amyloid PET scan, the system quantifies how likely PET is to change clinical management:
1. **Predict the PET Expert Distribution:** A lightweight network trained on PET-present patients predicts the expected range (mean and spread) of the PET expert's output $(\hat{\mu}_{\text{PET}}, \hat{\sigma}_{\text{PET}})$ using only `{Clinical, MRI}`.
2. **Monte Carlo Scan Simulation:** Sample plausible PET-expert outputs from that predicted distribution and recompute the fused 24-month risk for each draw.
3. **Compute Per-Patient Value of PET:**
   - **Decision-Flip Probability:** Probability that adding PET shifts 24-month risk across the clinical referral threshold.
   - **Expected Net Benefit Gain:** Expected gain in decision-curve net benefit if PET were acquired.
4. **Direct Validation on Cohort A:** Because all 709 Cohort A patients actually have PET, hide PET, rank patients by predicted Value of PET, simulate scanning the **top 10%, 20%, …, 100%**, and compare against **random selection** and **uncertainty-only ranking**.
   - **Target Headline Result:** *"Scanning the X% of patients chosen by the model recovers Y% of the net benefit of scanning everyone."*

---

## 4. Baselines, Ablations & Rigorous Evaluation

### 4.1 Required Baselines (Identical Folds, Inputs & Survival Outcome)

| ID | Baseline | Purpose |
| :--- | :--- | :--- |
| **B1** | Cox model on clinical scores + APOE | Clinical benchmark (24m binary AUC = **0.889** in current data) |
| **B2** | Cox & Gradient-Boosted Survival on MMSE, hippocampal vol, Centiloid, APOE | Minimal "simple strong model" expected by clinical reviewers |
| **B3** | Mean / Multiple Imputation + Cox | Standard missing-data baseline |
| **B4** | Same backbone + concatenation + modality dropout | Tests if dropout alone gives subset robustness |
| **B5** | PoE without consistency, balance, and calibration losses | Isolates the exact gain from the 4-loss objective |
| **B6** | ShaSpec (shared + specific features) adapted to survival | Strong published missing-modality method |
| **B7** | Separate specialist model trained per pattern (7 models) | Upper-bound reference for single-pattern specialization |
| **B8** | Attention fusion with softmax gates (v4 design) | Demonstrates gate-collapse weakness vs. PoE |
| **B9** | Re-implementation of base paper on images *(time permitting)* | Direct link to prior imaging literature |

### 4.2 Required Ablations & Sensitivity Checks
- Remove each loss term individually (`consistency`, `balance`, `calibration`).
- Class-weighted loss vs. unweighted loss (demonstrates calibration damage).
- PoE vs. evidential (Beta-evidence) fusion vs. concatenation.
- Discrete-time survival vs. 24-month binary label on the exact same patients.
- FreeSurfer volumes vs. pretrained 3D MRI encoder; with and without hippocampal atrophy rate.
- Remove CDR-SB (criterion-contamination check) and exclude reverters (sensitivity check).
- Modality-balance terms vs. gradient modulation (`OGM-GE`).

### 4.3 Evaluation Patterns, Metrics & Explainability (TRIPOD+AI)
- **7 Simulated Availability Patterns on Cohort A** + **Reduced-Clinical** (`Age, sex, educ, MMSE`):
  `Full (C+M+P)`, `No PET (C+M)`, `C+P`, `C only`, `M only`, `M+P`, `P only`.
- **Metrics per Pattern:**
  - *Discrimination:* Uno's C-index; time-dependent AUC at **12, 24, and 36 months**.
  - *Calibration:* Integrated Brier Score (IBS); 24-month calibration slope, intercept, calibration curve, and ECE.
  - *Clinical Utility:* 24-month Decision-Curve Net Benefit.
  - *Headline Summary Metrics:* **Worst-pattern C-index**, **worst-pattern AUC**, and **calibration gap** ($\max \text{ECE} - \min \text{ECE}$ across the 7 patterns).
- **Statistics:** Repeated patient-level 5-fold CV (inner folds for hyperparameter tuning), 95% bootstrap CIs, paired comparisons vs. every baseline.
- **Explainability:** Verify expert precisions $\tau_{m,k}$ correlate with measured leave-one-modality-out C-index drops; SHAP for Clinical expert; Grad-CAM / occlusion maps for 3D MRI encoder; case studies of patients whose risk shifts most when PET is added.

---

## 5. Web Application & Free-Hosted ($0/Month) SaaS Plan

Once the survival model is trained on features (and upgraded with raw 3D MRI encoder embeddings), the **exact same Python model weights** power a clean web platform designed for a beginner developer to deploy for **$0/month**.

### 5.1 Web App Core Features
1. **Any-Subset Input Workspace:**
   - **Clinical Tab / CSV:** Enter clinical variables (or reduced primary-care mode) or upload a CSV row; automatic schema & range validation.
   - **Brain MRI Tab:** Upload brain MRI images (or extracted FreeSurfer volumes for instant testing).
   - **Amyloid PET Tab (Optional):** Optional Centiloid/PET input—left blank in memory-clinic triage mode.
   - **Try Sample Patient:** Preloaded de-identified synthetic/sample test profiles for zero-friction demoing.
2. **Interactive Prognosis & Triage Dashboard:**
   - **6-Interval Survival Curve (6–36 months)** + 24-month calibrated risk score + confidence band.
   - **Availability Badge:** Clearly indicates which pattern was evaluated (e.g., `Clinical + MRI [No PET]`) and displays that pattern's validated C-index & ECE.
   - **"Amyloid PET Value" Decision Card (when PET is absent):** Shows *Decision-Flip Probability*, *Expected Net Benefit Gain*, and a clear triage flag (*"PET Recommended"* vs. *"Low Added Value — Defer PET"*).
   - **Explainability Panel:** Precision weight breakdown across observed experts, SHAP feature drivers, and MRI Grad-CAM/occlusion heatmap (in image stage).
   - **Downloadable PDF Report & Zero-Retention Privacy:** Strips PII in memory, discards uploaded scans immediately after inference, and outputs a TRIPOD+AI-aligned PDF summary with medical/research disclaimers.
3. **Monetization Ready (Post-Research Validation Only):**
   - **Auth & Credits:** Supabase Auth (free up to 50k MAU) + Postgres usage log.
   - **Payments:** Stripe Checkout (0 fixed monthly fee) ready for credit packs or clinic subscriptions *only after* commercial dataset licensing is cleared.

### 5.2 Free-Hosted ($0/Month) MVP Stack

| Layer | Free Service | Role |
| :--- | :--- | :--- |
| **Training & Notebooks** | Google Colab / Kaggle / University GPU | Runs ADNI/AIBL CV experiments, baselines, and 3D MRI encoder training. |
| **Backend Inference API** | **Hugging Face Spaces (Docker, 16 GB RAM Free)** | Runs FastAPI + PyTorch/ONNX PoE survival model + Monte Carlo PET simulator + SHAP/Grad-CAM. |
| **Frontend Web App** | **Vercel (Free Tier — Next.js + Tailwind + Recharts)** | Displays survival curves, PET Net Benefit charts, upload UI, and PDF download. |
| **Auth, DB & Billing** | **Supabase (Free)** + **Stripe ($0 fixed)** | Manages user login, credit balance, non-PHI audit logs, and future paid plans. |

---

## 6. Fast-Track Roadmap (Features First -> Images -> Web App)

Because the feature tables (`Notebook 04`, `Notebook 05`) already exist and **three closely related preprints appeared recently**, execution is staged to eliminate scientific risk by **end of February**, then add raw MRI images and the web interface:

```mermaid
flowchart LR
    S1["Phase 1A (Now - Early Feb): Feature-Based PoE Survival + 4 Losses + Baselines B1-B8"] --> S2["Phase 1B (Mid-Late Feb): Worst-Pattern Calibration + PET Policy Simulation + AIBL External Eval"]
    S2 --> S3["Phase 2 (March): Integrate User MRI Images / Pretrained 3D MRI Encoder + Grad-CAM"]
    S3 --> S4["Phase 3: FastAPI + Next.js Free-Hosted Web App Demo for Paper & Pilot Users"]
```

1. **Phase 1A (Immediate — Feature-Based Core):** Implement data loader for Cohort A (709) & Cohort B (1,215), discrete-time 6-interval PoE survival model, the 4 losses, and Baselines B1–B8 on already-prepared Clinical + FreeSurfer + Centiloid tables.
2. **Phase 1B (End of Feb — Headline Results & External Validation):** Run 5-fold nested CV across all 7 patterns, compute worst-pattern C-index/ECE, implement Monte Carlo PET Value network + Decision-Curve Net Benefit curves, run sensitivity checks (no CDR-SB, no reverters, reduced-clinical), and freeze model for AIBL external validation.
3. **Phase 2 (Image Encoder Integration):** Plug your raw MRI images / pretrained 3D brain MRI encoder into the MRI expert (comparing FreeSurfer volumes vs. 3D CNN embeddings + atrophy rate) and add occlusion / Grad-CAM maps.
4. **Phase 3 (Free-Hosted Web App):** Wrap the frozen Python/ONNX model in FastAPI (Hugging Face Spaces) + Next.js UI (Vercel) so anyone (including paper reviewers and pilot clinicians) can test all availability patterns and the PET triage policy online.
