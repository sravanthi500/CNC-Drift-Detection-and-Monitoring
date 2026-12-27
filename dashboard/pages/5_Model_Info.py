"""Page 5 — V4 Model Info, Verified Training Split & Artifact Integrity."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from src.config import (  # noqa: E402
    BASELINE_INPUTS,
    STATE_MAPPING,
    SUSTAINED_CONSECUTIVE_WINDOWS,
    TARGET_COLUMNS,
    WINDOW,
)
from src.data_loader import get_artifact_integrity_table, get_v4_bundle  # noqa: E402
from src.ui_theme import (  # noqa: E402
    apply_industrial_theme,
    render_section_header,
    render_sidebar_footer,
    render_synthetic_notice,
)

st.set_page_config(page_title="Model Info — CNC V4", page_icon="ℹ️", layout="wide")
apply_industrial_theme()
render_sidebar_footer()

st.title("Model Information & Pipeline Audit")
st.caption(
    "Exact verified specification of Random Forest V4, its training split, preprocessing rules, "
    "and read-only artifact SHA-256 verification."
)
render_synthetic_notice()

bundle = get_v4_bundle()
integrity_df = get_artifact_integrity_table()

# 1. Artifact Integrity Table
render_section_header(
    tag_text="Read-Only Lock",
    title="Canonical V4 Artifacts (04_Version4_Final_Model/)",
    tag_kind="pred",
)
st.dataframe(
    integrity_df[["artifact", "filename", "size_bytes", "integrity_ok", "actual_sha256"]],
    use_container_width=True,
    hide_index=True,
)

# 2. Classifier Hyperparameters
st.markdown("---")
render_section_header(
    tag_text="Frozen Classifier",
    title="Random Forest V4 Configuration",
    tag_kind="pred",
)
params = bundle.classifier.get_params()
key_params = {
    "Algorithm": type(bundle.classifier).__name__,
    "Classes": ", ".join(bundle.classes),
    "n_estimators": params.get("n_estimators"),
    "max_depth": params.get("max_depth"),
    "min_samples_leaf": params.get("min_samples_leaf"),
    "class_weight": params.get("class_weight"),
    "random_state": params.get("random_state"),
    "n_jobs": params.get("n_jobs"),
    "n_features_in_": getattr(bundle.classifier, "n_features_in_", len(bundle.feature_columns)),
}
st.dataframe(
    pd.DataFrame(list(key_params.items()), columns=["Parameter", "Value"]),
    use_container_width=True,
    hide_index=True,
)

# 3. Exact Verified Training Split Documentation
st.markdown("---")
render_section_header(
    tag_text="Verified Code Audit",
    title="Exact Training, Calibration & Evaluation Split",
    tag_kind="eval",
    caption="Verified directly against 04_Version4_Final_Model/train_model_v4.py and 01_Data CSVs.",
)
split_table = pd.DataFrame(
    [
        {
            "Stage": "1. Baseline Fitting",
            "split": "train",
            "profile_id": "0, 1, 2, 3, 4, 5",
            "fault_type": "All 4 (Healthy, Mechanical, Servo, Thermal)",
            "Runs": "24",
            "Row Filter": "label == 'Healthy'",
            "Raw Rows": "36,000",
            "Effective Samples": "36,000 (linear) / 35,976 (thermal [1:])",
        },
        {
            "Stage": "2. Residual Scale Calibration",
            "split": "train",
            "profile_id": "6, 7",
            "fault_type": "All 4 (Healthy, Mechanical, Servo, Thermal)",
            "Runs": "8",
            "Row Filter": "label == 'Healthy'",
            "Raw Rows": "12,000",
            "Effective Samples": "11,760 per channel (values[30:])",
        },
        {
            "Stage": "3. Random Forest Training",
            "split": "train",
            "profile_id": "0, 1, 2, 3, 4, 5, 6, 7",
            "fault_type": "All 4 (Healthy, Mechanical, Servo, Thermal)",
            "Runs": "32",
            "Row Filter": "None (all labels)",
            "Raw Rows": "76,800",
            "Effective Samples": "75,840 feature windows",
        },
        {
            "Stage": "4. Unseen-Profile Testing",
            "split": "test",
            "profile_id": "8, 9, 10, 11",
            "fault_type": "All 4 (Healthy, Mechanical, Servo, Thermal)",
            "Runs": "16",
            "Row Filter": "None (all labels)",
            "Raw Rows": "38,400",
            "Effective Samples": "37,920 feature windows",
        },
        {
            "Stage": "5. Independent Stress Test",
            "split": "stress",
            "profile_id": "100, 101, 102, 103",
            "fault_type": "All 4 (Healthy, Mechanical, Servo, Thermal)",
            "Runs": "16",
            "Row Filter": "None (all labels)",
            "Raw Rows": "38,400",
            "Effective Samples": "37,920 feature windows",
        },
    ]
)
st.dataframe(split_table, use_container_width=True, hide_index=True)
st.caption(
    "Note: Random Forest training (Stage 3) uses profiles 0–7, which overlap with the healthy "
    "segments used in baseline fitting (0–5) and scale calibration (6–7). "
    "Profiles 8–11 and 100–103 are strictly disjoint and unseen."
)

# 4. Preprocessing Rules & Feature Ordering
st.markdown("---")
col_l, col_r = st.columns([1.0, 1.15])
with col_l:
    st.subheader("Baseline Models & Encoding")
    st.markdown(f"- **State encoding:** `{STATE_MAPPING}`")
    st.markdown(f"- **Rolling window:** `WINDOW = {WINDOW}`, `min_periods = {WINDOW}`, pandas `std(ddof=1)`, `slope = rolling.mean().diff()`")
    st.markdown(f"- **Sustained alert threshold:** `{SUSTAINED_CONSECUTIVE_WINDOWS}` consecutive same-fault windows")
    st.markdown("- **Reversal spike rule:** Raw `reversal_spike` is used **without** baseline subtraction or MAD scale division.")
    bl_rows = [
        {"Residual": name, "Target Sensor": TARGET_COLUMNS[name], "Predictors": ", ".join(cols)}
        for name, cols in BASELINE_INPUTS.items()
    ]
    bl_rows.insert(
        0,
        {
            "Residual": "thermal",
            "Target Sensor": "spindle_temp",
            "Predictors": "Recursive ODE: ambient_temp, spindle_rpm, spindle_current²",
        },
    )
    st.dataframe(pd.DataFrame(bl_rows), use_container_width=True, hide_index=True)

with col_r:
    st.subheader("Canonical 22-Feature Order (`cnc_features_v4.pkl`)")
    feat_rows = [
        {
            "Index": idx,
            "Feature": feat,
            "Normalized?": "No (raw spike)" if feat.startswith("reversal_") else "Yes (z-MAD)",
        }
        for idx, feat in enumerate(bundle.feature_columns, start=1)
    ]
    st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)

# 5. Known Limitations
st.markdown("---")
render_section_header(
    tag_text="Transparency",
    title="Known Project Limitations",
    tag_kind="warn",
)
st.markdown(
    """
    - All training, unseen-test, and stress datasets are **synthetic**; real CNC machine sensor trials are still required.
    - Early fault transitions near onset show elevated misclassification (Mechanical Drift mean delay 34 s, Thermal Drift mean delay 22 s on synthetic stress runs).
    - Pre-onset healthy segments are identical across all 4 fault runs within a synthetic profile, so healthy false alarms on Profiles 100 and 103 repeat across their 4 runs.
    - Reusing existing `.pkl` artifacts requires compatible Python, `scikit-learn`, `numpy`, and `joblib` versions.
    """
)
