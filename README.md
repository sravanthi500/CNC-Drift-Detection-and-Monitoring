# CNC Machine Drift Detection & Monitoring (Random Forest V4)
## 🚀 Live Dashboard

Explore the deployed CNC Machine Drift Detection Dashboard:

**[Open Live Dashboard](https://cnc-drift-detection-and-monitoring-n7wqxdn4zcxxwjwdhqnwvz.streamlit.app/)**


A physics-informed machine learning framework and interactive **Streamlit monitoring dashboard** for detecting and classifying CNC machine drift conditions using operating-condition baselines, residual analysis, rolling-window features, and a frozen **Random Forest V4** classifier.

> **Important Limitation:** All datasets, unseen-profile evaluations, and stress-test results in this repository are based on **synthetic CNC simulations**. Real CNC machine sensor validation has not yet been performed.

---

## Detected Machine Conditions

| Internal Model Class | Dashboard Display Label | Primary Signal Signature |
|---|---|---|
| `Healthy` | **Healthy** | Baseline-consistent residuals across all channels |
| `Thermal` | **Thermal Drift** | Spindle temperature deviation vs. recursive thermal ODE |
| `Mechanical` | **Mechanical Drift** | Elevated spindle current, vibration RMS, and HF vibration ratio |
| `Servo` | **Servo Drift** | Following-error drift and raw reversal spikes |

---

## Final Model — Random Forest V4

- **Algorithm:** `RandomForestClassifier` (scikit-learn)
- **Hyperparameters:** `n_estimators=400`, `max_depth=18`, `min_samples_leaf=3`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1`
- **Physics & Baseline Layer:**
  - Recursive first-order thermal ODE model for `spindle_temp` (fitted via `scipy.optimize.least_squares`)
  - 4 operating-condition `LinearRegression` baselines (`spindle_current`, `vib_rms`, `vib_hf_ratio`, `following_error`)
  - Robust residual scaling (`1.4826 × MAD`) on 5 channels (`thermal`, `mechanical`, `vibration`, `hf`, `servo`); raw `reversal_spike` is **unscaled**
- **Features:** 22 rolling-window features (`WINDOW = 30`, `min_periods = 30`, `mean`, `std`, `slope`, `abs_mean` for 5 normalized channels + `reversal_mean`, `reversal_max`)
- **Saved Artifacts (`04_Version4_Final_Model/`):**
  - `cnc_fault_model_v4.pkl`
  - `cnc_baseline_models_v4.pkl`
  - `cnc_thermal_params_v4.pkl`
  - `cnc_residual_scales_v4.pkl`
  - `cnc_features_v4.pkl`

---

## Validation Results (Synthetic Data)

### Overall Performance

| Evaluation Split | Feature Windows | Accuracy | Healthy FAR | Healthy Recall | Mechanical Recall | Servo Recall | Thermal Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Unseen Profiles (8–11)** | 37,920 | **99.25%** | 0.04% | 99.96% | 96.33% | 99.79% | 98.10% |
| **Independent Stress (100–103)** | 37,920 | **99.23%** | 0.272% | 99.73% | 97.10% | 99.98% | 98.17% |

### Profile-Wise Stress Performance (`100–103`)

| Profile | Accuracy | Healthy False Alarm Rate |
|---|---:|---:|
| 100 | 98.78% | 0.88% |
| 101 | 99.38% | 0.00% |
| 102 | 99.51% | 0.00% |
| 103 | 99.25% | 0.20% |

### Mean Fault Detection Delay (Stress Test)

Defined as **3 consecutive correct predictions** matching the true fault class at or after fault onset (`05_Validation_Results/detection_delay_v4.py`):

| Fault Type | Mean Delay | Median Delay | Max Delay |
|---|---:|---:|---:|
| **Servo Drift** | 0.0 s | 0.0 s | 0 s |
| **Thermal Drift** | 22.0 s | 22.5 s | 24 s |
| **Mechanical Drift** | 34.0 s | 33.0 s | 41 s |

Errors are concentrated near fault onset transitions; accuracy after onset (`> 1260 s`) is **100.00%** across all three fault classes in the synthetic stress runs.

### Top Features by Gini Importance

`thermal_mean` (19.42%) · `servo_mean` (17.54%) · `thermal_abs_mean` (10.77%) · `servo_abs_mean` (10.77%) · `vibration_mean` (8.36%) · `hf_mean` (7.41%)

### Validation Plots

| Unseen Profiles (8–11) | Independent Stress Test (100–103) |
|---|---|
| ![Unseen Profile Confusion Matrix](05_Validation_Results/confusion_matrix_v4.png) | ![Stress Test Confusion Matrix](05_Validation_Results/stress_confusion_matrix_v4.png) |

---

## Streamlit Monitoring Dashboard (`dashboard/`)

The dashboard runs strictly **read-only** inference using the frozen V4 artifacts and includes:

1. **Overview (`app.py`)** — Model integrity status banner, headline KPIs, condition cards, and synthetic-data disclaimer.
2. **Run Monitoring (`pages/1_Run_Monitoring.py`)** — Interactive replay across stress (`100–103`), unseen test (`8–11`), and reference train (`0–7`) runs with operating-state shading, class probabilities, sustained alerts, and separate verified evaluation.
3. **Physics Residuals (`pages/2_Physics_Residuals.py`)** — Thermal ODE and linear baseline estimates, normalized residuals, and all 22 rolling-window features.
4. **Upload & Predict (`pages/3_Upload_Predict.py`)** — Strict CSV schema validation, downloadable 35-row template, exact V4 inference on labelled or unlabelled uploads, and CSV export.
5. **Validation Metrics (`pages/4_Validation_Metrics.py`)** — Interactive confusion matrices, profile-wise accuracy/FAR, feature importance, detection delay, and onset error analysis.
6. **Model Info (`pages/5_Model_Info.py`)** — Hyperparameters, verified training split audit, canonical 22-feature order, and SHA-256 artifact checks.

### Alert Logic vs. Ground-Truth Metrics

- **Unlabelled uploads (no `label` column):** Triggers a **Sustained Predicted Fault Alert** only after **3 consecutive windows** predict the **same non-`Healthy` fault class**. Single or 2-window detections are shown as **Transient Predictions**. Accuracy, recall, false-alarm rate, and verified detection delay are not shown without ground truth.
- **Labelled data (valid `label` column present):** Operational predicted alerts and verified ground-truth metrics are displayed in separate sections.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/sravanthi500/CNC-Drift-Detection-and-Monitoring.git
cd CNC-Drift-Detection-and-Monitoring

# 2. Install dashboard dependencies
pip install -r dashboard/requirements.txt

# 3. Launch the Streamlit dashboard
streamlit run dashboard/app.py
```

### Optional Read-Only Parity Check

```bash
python dashboard/tests/verify_v4_parity.py
```

### Required CSV Columns for Upload

`t_sec`, `state` (`warm_up`, `rapid`, or `cutting`), `spindle_rpm`, `feed_rate`, `ambient_temp`, `spindle_temp`, `spindle_current`, `vib_rms`, `vib_hf_ratio`, `following_error`, `reversal_spike`

Optional: `run_id` (recommended for multi-run files), `profile_id`, `split`, `fault_type`, `label`. Minimum **31 rows per run** (`WINDOW = 30` plus rolling slope `.diff()`).

---

## Repository Structure

```text
CNC-Drift-Detection-and-Monitoring/
├── README.md
├── .gitignore
├── 01_Data/                      # Canonical V4 synthetic train/test & stress CSVs
├── 02_Physics_Residuals/         # Initial physics residual script and plots
├── 03_Model_Development/         # V4 synthetic dataset generator scripts
├── 04_Version4_Final_Model/      # Frozen V4 .pkl artifacts + train_model_v4.py
├── 05_Validation_Results/        # Unseen & stress metrics, CSVs, plots & scripts
├── 06_Error_Analysis/            # Onset, delay & false-alarm error analysis
├── 07_Documentation/             # Detailed project report & results summary
└── dashboard/                    # Read-only Streamlit monitoring dashboard
```

---

## Tech Stack

Python · Streamlit · Pandas · NumPy · SciPy · Plotly · Scikit-learn · Joblib

---

## Documentation

- [Project Report](07_Documentation/PROJECT_REPORT.md)
- [Results Summary](07_Documentation/RESULTS_SUMMARY.md)
- [Dashboard Guide](dashboard/README.md)
