"""CNC Machine Drift Detection Dashboard — Overview (Entry Point).

Launch (after approval):
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

DASHBOARD_ROOT = Path(__file__).resolve().parent
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from src.config import (  # noqa: E402
    CLASS_COLORS,
    SUSTAINED_CONSECUTIVE_WINDOWS,
    WINDOW,
)
from src.data_loader import (  # noqa: E402
    get_artifact_integrity_table,
    get_v4_bundle,
    load_validation_table,
)
from src.ui_theme import (  # noqa: E402
    apply_industrial_theme,
    render_kpi_card,
    render_section_header,
    render_sidebar_footer,
    render_status_banner,
    render_synthetic_notice,
)

st.set_page_config(
    page_title="CNC Drift Detection — V4 Dashboard",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_industrial_theme()
render_sidebar_footer()

# Header
st.title("CNC Machine Drift Detection Dashboard")
st.caption(
    "Physics-Informed Random Forest V4  |  Monitoring: Healthy · Thermal Drift · Mechanical Drift · Servo Drift"
)

render_synthetic_notice()

# Load frozen model & verify integrity read-only
try:
    bundle = get_v4_bundle()
    integrity_df = get_artifact_integrity_table()
    all_ok = bool(integrity_df["integrity_ok"].all())
except Exception as exc:
    st.error(f"Failed to load frozen Random Forest V4 artifacts: {exc}")
    st.stop()

if all_ok:
    render_status_banner(
        title="Random Forest V4 Ready — All 5 Artifacts Verified (Read-Only)",
        description=(
            f"Loaded {len(bundle.feature_columns)} canonical features | "
            f"Window: {WINDOW} samples | Sustained alert threshold: "
            f"{SUSTAINED_CONSECUTIVE_WINDOWS} consecutive same-fault windows"
        ),
        badge_text="INTEGRITY OK",
        accent_color="#10B981",
    )
else:
    render_status_banner(
        title="Artifact Integrity Warning",
        description="One or more V4 artifacts failed SHA-256 verification. Inspect the Model Info page.",
        badge_text="CHECK ARTIFACTS",
        accent_color="#F59E0B",
    )

# Precomputed Stress Validation KPIs
try:
    stress_summary = load_validation_table("stress_summary")
    summary_map = dict(zip(stress_summary["Metric"], stress_summary["Value"]))
    stress_acc = float(summary_map.get("Stress Accuracy", 0.0))
    stress_far = float(summary_map.get("Healthy False Alarm Rate", 0.0))
    stress_samples = int(summary_map.get("Total Evaluated Samples", 0))
    stress_profiles = int(summary_map.get("Number of Stress Profiles", 0))
except Exception as exc:
    st.warning(f"Could not read precomputed stress summary: {exc}")
    stress_acc, stress_far, stress_samples, stress_profiles = 0.0, 0.0, 0, 0

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card(
        label="Final Model",
        value="RF V4",
        subtitle="400 trees · depth 18 · balanced",
        accent_color="#38BDF8",
    )
with c2:
    render_kpi_card(
        label="Stress Validation Accuracy",
        value=f"{stress_acc:.2f}%",
        subtitle=f"{stress_samples:,} windows across {stress_profiles} profiles",
        accent_color="#10B981",
    )
with c3:
    render_kpi_card(
        label="Healthy False Alarm Rate",
        value=f"{stress_far:.3f}%",
        subtitle="Synthetic stress profiles 100–103",
        accent_color="#F59E0B",
    )
with c4:
    render_kpi_card(
        label="Input Feature Vector",
        value=f"{len(bundle.feature_columns)} features",
        subtitle="5 MAD-scaled channels + raw reversal",
        accent_color="#A78BFA",
    )

st.markdown("")

# Detected Operating Conditions Cards
render_section_header(
    tag_text="Monitoring Scope",
    title="Detected CNC Machine Conditions",
    tag_kind="pred",
)

dc1, dc2, dc3, dc4 = st.columns(4)
with dc1:
    render_kpi_card(
        label="Normal Operation",
        value="Healthy",
        subtitle="Baseline-consistent residuals across all channels.",
        accent_color=CLASS_COLORS["Healthy"],
    )
with dc2:
    render_kpi_card(
        label="Thermal Fault",
        value="Thermal Drift",
        subtitle="Abnormal spindle temp deviation vs. recursive ODE.",
        accent_color=CLASS_COLORS["Thermal"],
    )
with dc3:
    render_kpi_card(
        label="Mechanical Fault",
        value="Mechanical Drift",
        subtitle="Elevated current, vibration RMS & HF ratio residuals.",
        accent_color=CLASS_COLORS["Mechanical"],
    )
with dc4:
    render_kpi_card(
        label="Servo Fault",
        value="Servo Drift",
        subtitle="Following-error drift & raw reversal spikes.",
        accent_color=CLASS_COLORS["Servo"],
    )

st.markdown("")

# Navigation & Architecture Summary
left, right = st.columns([1.25, 1.0])
with left:
    render_section_header(
        tag_text="Dashboard Navigation",
        title="Available Modules",
        tag_kind="pred",
    )
    st.markdown(
        """
        - **Run Monitoring** — Inspect unseen test (`8–11`) and independent stress (`100–103`) runs with interactive time-window replay, sensor telemetry, class probabilities, sustained predicted-fault alerts, and separate verified evaluation.
        - **Physics Residuals** — Compare measured sensors against the V4 thermal ODE and linear baselines, inspect MAD-normalized residuals, and explore all 22 rolling-window features.
        - **Upload & Predict** — Upload labelled or unlabelled CSV sensor logs with strict schema validation, run exact V4 inference, review predicted alerts, and export CSV results.
        - **Validation Metrics** — Review saved unseen-profile & stress-test confusion matrices, profile-wise accuracy/FAR, feature importance, detection delay, and onset error analysis.
        - **Model Info** — View exact V4 training splits, hyperparameters, fitted thermal/scale parameters, canonical feature order, and live SHA-256 artifact checks.
        """
    )

with right:
    render_section_header(
        tag_text="Methodology Safeguards",
        title="Alert & Label Separation",
        tag_kind="eval",
    )
    st.markdown(
        """
        - **Unlabelled Data (Operational Mode):** Sustained fault alerts require **3 consecutive windows** predicting the **same non-`Healthy` fault class**. Transient 1–2 window predictions are flagged separately without claiming correctness or delay.
        - **Labelled Data (Evaluation Mode):** Predicted operational alerts are shown **separately** from verified ground-truth metrics (accuracy, recall, Healthy FAR, confusion matrix, and detection delay matching `detection_delay_v4.py`).
        - **Strict Read-Only Lock:** Existing V4 model files, datasets, validation CSVs, scripts, and documentation are never modified.
        """
    )
