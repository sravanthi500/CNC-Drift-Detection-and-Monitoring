"""Page 3 — Upload CSV & Run Exact V4 Inference."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from src.alerts import (  # noqa: E402
    compute_classification_metrics,
    compute_detection_delay_v4,
    compute_sustained_predicted_alerts,
    has_valid_ground_truth_labels,
    summarize_predicted_alerts,
)
from src.charts import (  # noqa: E402
    plot_confusion_matrix,
    plot_predicted_class_distribution,
    plot_prediction_and_alert_timeline,
    plot_residuals_grid,
)
from src.config import (  # noqa: E402
    MIN_ROWS_PER_RUN,
    OPTIONAL_METADATA_COLUMNS,
    REQUIRED_SENSOR_COLUMNS,
    SUSTAINED_CONSECUTIVE_WINDOWS,
)
from src.data_loader import get_v4_bundle  # noqa: E402
from src.ui_theme import (  # noqa: E402
    apply_industrial_theme,
    get_class_color,
    get_class_display,
    render_kpi_card,
    render_section_header,
    render_sidebar_footer,
    render_synthetic_notice,
)
from src.v4_inference import InputValidationError, run_inference  # noqa: E402

st.set_page_config(page_title="Upload & Predict — CNC V4", page_icon="📤", layout="wide")
apply_industrial_theme()
render_sidebar_footer()

st.title("Batch CSV Upload & V4 Inference")
st.caption(
    "Upload a raw CNC sensor CSV file (labelled or unlabelled) to run the exact frozen "
    "Random Forest V4 preprocessing and prediction pipeline."
)
render_synthetic_notice(
    "Predictions on real CNC machine data require separate field validation and baseline verification."
)

bundle = get_v4_bundle()

# Schema Reference & Downloadable Template
with st.expander("Required CSV Schema & Downloadable Template", expanded=False):
    st.markdown(f"**Required columns ({len(REQUIRED_SENSOR_COLUMNS)}):** `{', '.join(REQUIRED_SENSOR_COLUMNS)}`")
    st.markdown(f"**Optional metadata columns:** `{', '.join(OPTIONAL_METADATA_COLUMNS)}`")
    st.markdown(
        f"- Allowed `state` values: `warm_up`, `rapid`, `cutting`\n"
        f"- Minimum rows per run: **{MIN_ROWS_PER_RUN}** (`WINDOW=30` + 1 sample for rolling slope `.diff()`)\n"
        f"- Include `run_id` if uploading multiple runs so the recursive thermal model and rolling windows stay isolated."
    )
    template_df = pd.DataFrame(
        [
            {
                "run_id": "sample_run_1",
                "t_sec": t,
                "state": "warm_up" if t < 5 else "cutting",
                "spindle_rpm": 800 if t < 5 else 1500,
                "feed_rate": 0 if t < 5 else 400,
                "ambient_temp": 25.0,
                "spindle_temp": 25.0,
                "spindle_current": 1.0 if t < 5 else 2.9,
                "vib_rms": 0.35 if t < 5 else 0.49,
                "vib_hf_ratio": 0.14 if t < 5 else 0.16,
                "following_error": 0.04 if t < 5 else 0.056,
                "reversal_spike": 0.0,
            }
            for t in range(35)
        ]
    )
    st.download_button(
        label="Download 35-Row CSV Template",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="cnc_v4_upload_template.csv",
        mime="text/csv",
    )

uploaded_file = st.file_uploader("Upload CNC Sensor CSV", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file above to validate its schema and execute read-only Random Forest V4 inference.")
    st.stop()

try:
    raw_df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not parse CSV file: {exc}")
    st.stop()

st.markdown(f"**Loaded file:** `{uploaded_file.name}` — `{len(raw_df):,}` rows × `{len(raw_df.columns)}` columns")

try:
    result = run_inference(raw_df, bundle, include_diagnostics=True)
except InputValidationError as exc:
    st.error(f"Schema validation failed:\n\n{exc}")
    st.stop()
except Exception as exc:
    st.error(f"Inference failed: {exc}")
    st.stop()

for warn in result.warnings:
    st.warning(warn)

alert_df = compute_sustained_predicted_alerts(
    result.results_df,
    consecutive_required=SUSTAINED_CONSECUTIVE_WINDOWS,
)
run_alert_summary, alert_events = summarize_predicted_alerts(
    alert_df,
    consecutive_required=SUSTAINED_CONSECUTIVE_WINDOWS,
)

labelled_mode = has_valid_ground_truth_labels(alert_df)
if labelled_mode:
    st.success(
        "Ground-truth `label` column detected. Showing **Predicted Operational Alerts** "
        "separately from **Verified Ground-Truth Evaluation** below."
    )
else:
    st.info(
        "No valid ground-truth `label` column detected — running in **Unlabelled Operational Mode**. "
        "Only predicted classes, probabilities, and sustained predicted-fault alerts "
        "(3 consecutive windows of the same fault class) are shown. "
        "Accuracy, recall, false-alarm rate, and verified detection delay are intentionally suppressed."
    )

# ---------------------------------------------------------------------------
# SECTION 1: LABEL-INDEPENDENT PREDICTED ALERTS
# ---------------------------------------------------------------------------
render_section_header(
    tag_text="Model Output · Label-Independent",
    title="Predicted Fault Alerts Summary",
    tag_kind="pred",
    caption=(
        f"Sustained predicted alerts trigger only after {SUSTAINED_CONSECUTIVE_WINDOWS} "
        "consecutive windows predict the same non-Healthy fault class."
    ),
)

total_windows = len(alert_df)
sustained_windows = int(alert_df["sustained_alert_active"].sum())
transient_windows = int((alert_df["alert_status"] == "Transient Prediction").sum())
total_episodes = int(len(alert_events))
dominant_pred = str(alert_df["predicted_label"].value_counts().index[0])

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Evaluated Windows", f"{total_windows:,}", f"Across {len(run_alert_summary)} run(s)", "#38BDF8")
with c2:
    render_kpi_card(
        "Dominant Predicted State",
        get_class_display(dominant_pred),
        "Most frequent model prediction",
        get_class_color(dominant_pred),
    )
with c3:
    render_kpi_card(
        "Sustained Alert Windows",
        f"{sustained_windows:,}",
        f"{total_episodes} alert episode(s)",
        "#EF4444" if sustained_windows > 0 else "#10B981",
    )
with c4:
    render_kpi_card(
        "Transient Windows (1–2)",
        f"{transient_windows:,}",
        "Unconfirmed single/double spikes",
        "#EAB308",
    )

st.markdown("**Per-Run Predicted Alert Summary**")
st.dataframe(run_alert_summary, use_container_width=True, hide_index=True)

if not alert_events.empty:
    st.markdown("**Sustained Predicted Alert Episodes (3+ Consecutive Same-Fault Windows)**")
    st.dataframe(alert_events, use_container_width=True, hide_index=True)
else:
    st.info("No sustained predicted-fault alerts triggered.")

# Run-level interactive chart
available_runs = list(alert_df["run_id"].unique())
selected_run = st.selectbox("Inspect Run Timeline", options=available_runs)
run_alert_view = alert_df[alert_df["run_id"] == selected_run].copy()
run_diag_view = (
    result.diagnostics[result.diagnostics["run_id"] == selected_run].copy()
    if result.diagnostics is not None
    else None
)

tl_col, dist_col = st.columns([2.2, 1.0])
with tl_col:
    st.plotly_chart(
        plot_prediction_and_alert_timeline(
            run_alert_view,
            classes=bundle.classes,
            show_true_labels=labelled_mode,
            height=430,
        ),
        use_container_width=True,
    )
with dist_col:
    st.plotly_chart(
        plot_predicted_class_distribution(run_alert_view, height=340),
        use_container_width=True,
    )

if run_diag_view is not None:
    with st.expander("View Physics Residuals for Selected Run", expanded=False):
        st.plotly_chart(
            plot_residuals_grid(run_diag_view, normalized=True, height=540),
            use_container_width=True,
        )

# ---------------------------------------------------------------------------
# SECTION 2: VERIFIED GROUND-TRUTH EVALUATION (ONLY WHEN LABELS ARE VALID)
# ---------------------------------------------------------------------------
if labelled_mode:
    st.markdown("---")
    render_section_header(
        tag_text="Ground-Truth Evaluation · Labels Present",
        title="Verified Classification & Detection-Delay Metrics",
        tag_kind="eval",
        caption=(
            "Separate from predicted operational alerts above. Uses the uploaded `label` column "
            "and reproduces validate_stress_v4.py & detection_delay_v4.py."
        ),
    )

    metrics = compute_classification_metrics(alert_df["label"], alert_df["predicted_label"])
    m1, m2, m3 = st.columns(3)
    with m1:
        render_kpi_card(
            "Verified Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%",
            f"{metrics['correct_samples']:,} / {metrics['total_samples']:,} windows",
            "#10B981",
        )
    with m2:
        far = metrics["healthy_far"]
        render_kpi_card(
            "Healthy False Alarm Rate",
            f"{far * 100:.3f}%" if far is not None else "N/A",
            f"{metrics['healthy_false_alarms']} / {metrics['healthy_total']} healthy windows",
            "#F59E0B",
        )
    with m3:
        render_kpi_card(
            "Misclassified Windows",
            f"{metrics['error_samples']:,}",
            "Across uploaded file",
            "#F97316" if metrics["error_samples"] > 0 else "#10B981",
        )

    cm_col, pc_col = st.columns([1.15, 1.0])
    with cm_col:
        st.plotly_chart(
            plot_confusion_matrix(
                metrics["confusion_matrix"],
                title="Uploaded Dataset Confusion Matrix (Ground-Truth Labels)",
                height=380,
            ),
            use_container_width=True,
        )
    with pc_col:
        pc_df = metrics["per_class"].copy()
        pc_df["precision"] = (pc_df["precision"] * 100).round(2)
        pc_df["recall"] = (pc_df["recall"] * 100).round(2)
        pc_df["f1_score"] = (pc_df["f1_score"] * 100).round(2)
        st.dataframe(pc_df, use_container_width=True, hide_index=True)

    delay_runs, delay_summary = compute_detection_delay_v4(alert_df)
    if not delay_runs.empty:
        st.markdown("**Verified Detection Delay (Reproducing `detection_delay_v4.py`)**")
        st.dataframe(delay_runs, use_container_width=True, hide_index=True)
        st.dataframe(delay_summary, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# EXPORT RESULTS
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Export Inference Results")

export_preds = alert_df.copy()
export_full = pd.concat([alert_df.reset_index(drop=True), result.features.reset_index(drop=True)], axis=1)

dl1, dl2 = st.columns(2)
with dl1:
    st.download_button(
        label="Download Predictions & Alerts (CSV)",
        data=export_preds.to_csv(index=False).encode("utf-8"),
        file_name="cnc_v4_predictions_and_alerts.csv",
        mime="text/csv",
    )
with dl2:
    st.download_button(
        label="Download Predictions + 22 Features (CSV)",
        data=export_full.to_csv(index=False).encode("utf-8"),
        file_name="cnc_v4_predictions_and_features.csv",
        mime="text/csv",
    )
