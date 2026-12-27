"""Page 2 — Physics Residuals & 22-Feature Inspector."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from src.alerts import has_valid_ground_truth_labels  # noqa: E402
from src.charts import plot_feature_timeseries, plot_residuals_grid  # noqa: E402
from src.config import CHANNEL_DISPLAY_NAMES, NORMALIZED_RESIDUAL_CHANNELS  # noqa: E402
from src.data_loader import (  # noqa: E402
    get_dataset_summary_options,
    get_v4_bundle,
    load_dataset_by_key,
)
from src.ui_theme import (  # noqa: E402
    apply_industrial_theme,
    render_kpi_card,
    render_section_header,
    render_sidebar_footer,
    render_synthetic_notice,
)
from src.v4_inference import run_inference  # noqa: E402

st.set_page_config(page_title="Physics Residuals — CNC V4", page_icon="🔬", layout="wide")
apply_industrial_theme()
render_sidebar_footer()

st.title("Physics Residuals & Feature Inspector")
st.caption(
    "Inspect the recursive thermal ODE residuals, operating-condition linear baseline residuals, "
    "MAD scaling factors, and all 22 rolling-window V4 features."
)
render_synthetic_notice()

bundle = get_v4_bundle()
dataset_options = get_dataset_summary_options()

with st.sidebar:
    st.subheader("Run Selection")
    dataset_key = st.selectbox(
        "Dataset Split",
        options=list(dataset_options.keys()),
        format_func=lambda k: dataset_options[k],
        index=0,
    )
    raw_dataset = load_dataset_by_key(dataset_key)
    profiles = sorted(raw_dataset["profile_id"].unique().tolist())
    selected_profile = st.selectbox("Operating Profile", options=profiles, format_func=lambda p: f"Profile {p}")
    profile_df = raw_dataset[raw_dataset["profile_id"] == selected_profile]
    selected_run = st.selectbox("Run ID", options=list(profile_df["run_id"].unique()))
    norm_mode = st.radio(
        "Residual Display Scale",
        options=["Normalized (z-MAD; reversal raw)", "Raw Physical Units"],
        index=0,
    )

run_raw = profile_df[profile_df["run_id"] == selected_run].copy()
result = run_inference(run_raw, bundle, include_diagnostics=True)
diag_df = result.diagnostics
features_df = result.features
t_sec = result.metadata["t_sec"]

onset_t = None
if diag_df is not None and has_valid_ground_truth_labels(diag_df):
    fault_rows = diag_df[diag_df["label"] != "Healthy"]
    if not fault_rows.empty:
        onset_t = float(fault_rows["t_sec"].iloc[0])

# Show fitted physics parameters & calibration scales
render_section_header(
    tag_text="Frozen V4 Parameters",
    title="Thermal Dynamic Model & Residual Calibration Scales",
    tag_kind="pred",
)

alpha, b1, b2 = bundle.thermal_params
p1, p2, p3 = st.columns(3)
with p1:
    render_kpi_card("Thermal Alpha (α)", f"{alpha:.6f}", "First-order response rate", "#F59E0B")
with p2:
    render_kpi_card("RPM Coefficient (b₁)", f"{b1:.6f}", "Target temp per RPM", "#F59E0B")
with p3:
    render_kpi_card("Current² Coefficient (b₂)", f"{b2:.6f}", "Target temp per A²", "#F59E0B")

scale_rows = []
for ch in ["thermal", "mechanical", "vibration", "hf", "servo", "reversal"]:
    scale_rows.append(
        {
            "Channel": CHANNEL_DISPLAY_NAMES.get(ch, ch),
            "Key": ch,
            "Saved Calibration Scale (1.4826×MAD)": bundle.residual_scales.get(ch, None),
            "Applied Before Rolling Window?": "Yes (residual / scale)" if ch in NORMALIZED_RESIDUAL_CHANNELS else "No — raw reversal_spike used",
        }
    )
st.dataframe(pd.DataFrame(scale_rows), use_container_width=True, hide_index=True)

st.markdown("---")
if diag_df is not None:
    render_section_header(
        tag_text="Residuals",
        title=f"All 6 Residual Channels — {selected_run}",
        tag_kind="pred",
        caption="Dotted reference lines at ±3.0 σ-MAD on normalized channels. Reversal spike is never scaled.",
    )
    st.plotly_chart(
        plot_residuals_grid(
            diag_df,
            normalized=norm_mode.startswith("Normalized"),
            onset_t_sec=onset_t,
            height=600,
        ),
        use_container_width=True,
    )

st.markdown("---")
render_section_header(
    tag_text="22 Rolling Features",
    title="Explore Canonical V4 Feature Trajectories",
    tag_kind="pred",
)

default_feats = [
    f for f in ["thermal_mean", "servo_mean", "vibration_mean", "hf_mean", "mechanical_mean"]
    if f in bundle.feature_columns
]
selected_feats = st.multiselect(
    "Select feature(s) to plot (ordered by cnc_features_v4.pkl)",
    options=bundle.feature_columns,
    default=default_feats,
)
if selected_feats:
    st.plotly_chart(
        plot_feature_timeseries(features_df, t_sec=t_sec, selected_features=selected_feats, height=390),
        use_container_width=True,
    )

st.markdown("**Feature Summary Statistics (Selected Run)**")
stats = features_df.describe().T[["min", "mean", "std", "50%", "max"]].rename(columns={"50%": "median"})
stats.index.name = "Feature (Exact V4 Order)"
st.dataframe(stats.round(5), use_container_width=True)
