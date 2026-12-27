# CNC Machine Drift Detection Dashboard (Random Forest V4)

Industrial monitoring and diagnostic dashboard built on top of the frozen **Random Forest V4** physics-informed machine learning pipeline.

> **Important:** This dashboard is strictly **read-only** with respect to the existing CNC Drift Detection project. It does **not** retrain, overwrite, modify, or regenerate any model artifact, dataset, validation output, or project script.

---

## Project Integrity

All dashboard code lives inside `dashboard/` and reads canonical V4 artifacts from the parent project:

- **Model artifacts:** `../04_Version4_Final_Model/`
  - `cnc_fault_model_v4.pkl`
  - `cnc_baseline_models_v4.pkl`
  - `cnc_thermal_params_v4.pkl`
  - `cnc_residual_scales_v4.pkl`
  - `cnc_features_v4.pkl`
- **Built-in datasets (read-only replay):** `../01_Data/`
  - `cnc_multicondition_dataset.csv`
  - `cnc_stress_dataset_v4.csv`
- **Precomputed validation & error analysis:** `../05_Validation_Results/` and `../06_Error_Analysis/`

## Detected Operating Conditions

| Internal Model Class | Dashboard Display Label |
|---|---|
| `Healthy` | Healthy |
| `Thermal` | Thermal Drift |
| `Mechanical` | Mechanical Drift |
| `Servo` | Servo Drift |

## Pages

1. **Overview (`app.py`)** — System status banner, headline V4 validation KPIs, dataset scope, and synthetic-data transparency notice.
2. **Run Monitoring (`pages/1_Run_Monitoring.py`)** — Interactive telemetry replay across unseen test (`8–11`) and stress (`100–103`) profiles, operating-state shading, class probabilities, sustained predicted-fault alerts, and separate verified ground-truth metrics.
3. **Physics Residuals (`pages/2_Physics_Residuals.py`)** — Actual vs. baseline sensor estimates (first-order recursive thermal model + 4 linear baselines), MAD-normalized residuals, and all 22 rolling-window features.
4. **Upload & Predict (`pages/3_Upload_Predict.py`)** — Strict CSV schema validation, exact V4 inference on labelled or unlabelled uploads, separate operational alerts vs. ground-truth evaluation, downloadable CSV template, and exportable results.
5. **Validation Metrics (`pages/4_Validation_Metrics.py`)** — Precomputed confusion matrices, profile-wise accuracy & Healthy FAR, feature importance, detection delay, onset error analysis, and healthy false-alarm timing.
6. **Model Info (`pages/5_Model_Info.py`)** — Exact V4 training split documentation, hyperparameters, fitted thermal & scale parameters, canonical 22-feature order, live read-only SHA-256 artifact checks, and limitations.

## Alert Logic vs. Ground-Truth Metrics

- **Unlabelled mode** (no `label` column): Triggers a **Sustained Predicted Fault Alert** only after **3 consecutive feature windows** predict the **same non-`Healthy` fault class**. Single or 2-window detections are shown as **Transient Predictions**. No correctness, accuracy, recall, false-alarm, or verified detection-delay metrics are computed.
- **Labelled mode** (valid `label` column present): Shows predicted operational alerts **separately** from verified ground-truth metrics (accuracy, recall, Healthy FAR, confusion matrix, and detection delay reproducing `detection_delay_v4.py`).

## Required CSV Columns for Inference

`t_sec`, `state` (`warm_up` / `rapid` / `cutting`), `spindle_rpm`, `feed_rate`, `ambient_temp`, `spindle_temp`, `spindle_current`, `vib_rms`, `vib_hf_ratio`, `following_error`, `reversal_spike`

Optional metadata columns: `run_id` (recommended for multi-run files), `profile_id`, `split`, `fault_type`, `label`. Each run requires at least **31 samples** to produce valid rolling-window features (`WINDOW = 30`, plus `.diff()` for rolling slope).

## Setup & Usage (After Approval)

From the project root (`CNC_Drift_Detection`):

```powershell
# 1. Install dependencies into your chosen virtual environment
pip install -r dashboard/requirements.txt

# 2. Run read-only V4 parity & alert-logic verification
python dashboard/tests/verify_v4_parity.py

# 3. Launch Streamlit dashboard
streamlit run dashboard/app.py
```

## Limitations

- All bundled datasets and validation metrics are **synthetic**; real CNC machine sensor validation has not yet been performed.
- Fault transition regions near onset remain the primary source of classification lag (mean 22 s for Thermal Drift, 34 s for Mechanical Drift on synthetic stress profiles).
- Python / `scikit-learn` / `joblib` versions used to launch the dashboard should be compatible with the environment that originally serialized the V4 `.pkl` files.
