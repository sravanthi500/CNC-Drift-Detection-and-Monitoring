"""Page 4 — Precomputed V4 Validation & Error Analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from src.alerts import compute_classification_metrics  # noqa: E402
from src.charts import (  # noqa: E402
    plot_confusion_matrix,
    plot_detection_delay,
    plot_feature_importance,
    plot_onset_accuracy,
    plot_profile_metrics,
)
from src.data_loader import load_error_analysis_table, load_validation_table  # noqa: E402
from src.ui_theme import (  # noqa: E402
    apply_industrial_theme,
    render_kpi_card,
    render_section_header,
    render_sidebar_footer,
    render_synthetic_notice,
)

st.set_page_config(page_title="Validation Metrics — CNC V4", page_icon="📊", layout="wide")
apply_industrial_theme()
render_sidebar_footer()

st.title("Model Validation & Error Analysis")
st.caption(
    "Read-only display of saved Random Forest V4 results from 05_Validation_Results/ "
    "and 06_Error_Analysis/."
)
render_synthetic_notice(
    "Unseen-profile and stress metrics reflect simulated operating profiles, not real CNC trials."
)

# Load saved tables read-only
test_preds = load_validation_table("test_predictions")
stress_preds = load_validation_table("stress_predictions")
stress_profiles = load_validation_table("stress_profile_results")
feat_imp = load_validation_table("feature_importance")
delay_run = load_validation_table("delay_by_run")
delay_summary = load_validation_table("delay_summary")
onset_df = load_error_analysis_table("refined_onset")
healthy_timing = load_error_analysis_table("healthy_false_alarm_timing")
run_errors = load_error_analysis_table("run_error_summary")

test_metrics = compute_classification_metrics(test_preds["label"], test_preds["predicted_label"])
stress_metrics = compute_classification_metrics(stress_preds["label"], stress_preds["predicted_label"])

# Headline KPIs
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "Unseen Test Accuracy (8–11)",
        f"{test_metrics['accuracy'] * 100:.2f}%",
        f"{test_metrics['correct_samples']:,} / {test_metrics['total_samples']:,} windows",
        "#38BDF8",
    )
with k2:
    render_kpi_card(
        "Unseen Test Healthy FAR",
        f"{test_metrics['healthy_far'] * 100:.3f}%",
        f"{test_metrics['healthy_false_alarms']} / {test_metrics['healthy_total']} healthy",
        "#10B981",
    )
with k3:
    render_kpi_card(
        "Stress Test Accuracy (100–103)",
        f"{stress_metrics['accuracy'] * 100:.2f}%",
        f"{stress_metrics['correct_samples']:,} / {stress_metrics['total_samples']:,} windows",
        "#10B981",
    )
with k4:
    render_kpi_card(
        "Stress Test Healthy FAR",
        f"{stress_metrics['healthy_far'] * 100:.3f}%",
        f"{stress_metrics['healthy_false_alarms']} / {stress_metrics['healthy_total']} healthy",
        "#F59E0B",
    )

st.markdown("---")
norm_cm = st.checkbox("Normalize confusion matrices by true class (row %)", value=False)

cm_l, cm_r = st.columns(2)
with cm_l:
    st.plotly_chart(
        plot_confusion_matrix(
            test_metrics["confusion_matrix"],
            title="Unseen Profile Test (Profiles 8–11)",
            normalize_rows=norm_cm,
            height=400,
        ),
        use_container_width=True,
    )
with cm_r:
    st.plotly_chart(
        plot_confusion_matrix(
            stress_metrics["confusion_matrix"],
            title="Independent Stress Test (Profiles 100–103)",
            normalize_rows=norm_cm,
            height=400,
        ),
        use_container_width=True,
    )

st.markdown("---")
render_section_header(
    tag_text="Stress Test Breakdown",
    title="Profile-Wise Performance & Feature Importance",
    tag_kind="eval",
)

p_col, f_col = st.columns([1.0, 1.25])
with p_col:
    st.plotly_chart(plot_profile_metrics(stress_profiles, height=350), use_container_width=True)
    st.dataframe(stress_profiles, use_container_width=True, hide_index=True)
with f_col:
    st.plotly_chart(plot_feature_importance(feat_imp, height=520), use_container_width=True)

st.markdown("---")
render_section_header(
    tag_text="Verified Detection Delay",
    title="Onset Detection Delay & Error Concentration (Stress Profiles 100–103)",
    tag_kind="eval",
    caption=(
        "Stable detection is defined in detection_delay_v4.py as 3 consecutive correct "
        "predictions matching the true fault class at or after fault onset."
    ),
)

d_col, o_col = st.columns(2)
with d_col:
    st.plotly_chart(plot_detection_delay(delay_run, height=360), use_container_width=True)
with o_col:
    st.plotly_chart(plot_onset_accuracy(onset_df, height=360), use_container_width=True)

st.markdown("**Fault-Class Detection Delay Summary**")
st.dataframe(delay_summary, use_container_width=True, hide_index=True)
st.caption(
    "Note: `pre_onset_false_alarms` totals 16 per fault class (13 in Profile 100 + 3 in Profile 103) "
    "because all four runs within a synthetic profile share the same healthy pre-onset baseline (0–1199 s)."
)

with st.expander("Detailed Run-Wise Error Summary & Healthy False-Alarm Timing", expanded=False):
    st.markdown("**Healthy False Alarms by Run Position**")
    st.dataframe(healthy_timing, use_container_width=True, hide_index=True)
    st.markdown("**Runs With Errors (Stress Test)**")
    st.dataframe(run_errors[run_errors["errors"] > 0], use_container_width=True, hide_index=True)
