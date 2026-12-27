"""Page 1 — Run Monitoring & Simulated Replay."""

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
    plot_sensor_telemetry,
)
from src.config import (  # noqa: E402
    CLASS_DISPLAY_NAMES,
    SENSOR_METADATA,
    SUSTAINED_CONSECUTIVE_WINDOWS,
)
from src.data_loader import (  # noqa: E402
    get_dataset_summary_options,
    get_v4_bundle,
    load_dataset_by_key,
)
from src.ui_theme import (  # noqa: E402
    apply_industrial_theme,
    get_alert_color,
    get_class_color,
    get_class_display,
    render_kpi_card,
    render_section_header,
    render_sidebar_footer,
    render_status_banner,
    render_synthetic_notice,
)
from src.v4_inference import run_inference  # noqa: E402

st.set_page_config(page_title="Run Monitoring — CNC V4", page_icon="📡", layout="wide")
apply_industrial_theme()
render_sidebar_footer()

st.title("Run Monitoring & Telemetry Replay")
st.caption("Exact read-only Random Forest V4 inference on built-in synthetic CNC runs.")
render_synthetic_notice(
    "Select unseen test (8–11) or stress (100–103) profiles for out-of-sample monitoring."
)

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
    run_ids = list(profile_df["run_id"].unique())
    selected_run = st.selectbox("Run ID", options=run_ids)

    show_state_bands = st.checkbox("Shade operating states (warm-up / rapid / cutting)", value=True)
    show_true_overlay = st.checkbox("Overlay ground-truth label on timeline", value=False)

if dataset_key == "train":
    st.warning(
        "Reference-only split: Profiles 0–7 were used during V4 model training "
        "(and healthy segments for baseline/scale fitting). Do not treat these metrics as unseen validation."
    )

run_raw = profile_df[profile_df["run_id"] == selected_run].copy()
result = run_inference(run_raw, bundle, include_diagnostics=True)
alert_df = compute_sustained_predicted_alerts(
    result.results_df,
    consecutive_required=SUSTAINED_CONSECUTIVE_WINDOWS,
)
diag_df = result.diagnostics

# Interactive time-window replay filter
t_min = int(alert_df["t_sec"].min())
t_max = int(alert_df["t_sec"].max())
playback_end = st.slider(
    "Simulated Replay End Time (seconds)",
    min_value=t_min,
    max_value=t_max,
    value=t_max,
    step=1,
    help="Scrub along the run to simulate live monitoring up to the selected timestamp.",
)

alert_view = alert_df[alert_df["t_sec"] <= playback_end].copy()
diag_view = diag_df[diag_df["t_sec"] <= playback_end].copy() if diag_df is not None else None

latest_row = alert_view.iloc[-1]
latest_pred = str(latest_row["predicted_label"])
latest_conf = float(latest_row["confidence"])
latest_status = str(latest_row["alert_status"])
latest_streak = int(latest_row["consecutive_fault_count"])

# ---------------------------------------------------------------------------
# SECTION 1: LABEL-INDEPENDENT PREDICTED ALERTS
# ---------------------------------------------------------------------------
render_section_header(
    tag_text="Model Output · Label-Independent",
    title="Operational Status & Predicted Fault Alerts",
    tag_kind="pred",
    caption=(
        f"Sustained alert requires {SUSTAINED_CONSECUTIVE_WINDOWS} consecutive windows "
        "predicting the same non-Healthy fault class. No ground-truth labels are used here."
    ),
)

if latest_status == "Sustained Predicted Alert":
    banner_title = f"Sustained Predicted Alert: {get_class_display(latest_pred)}"
    banner_desc = (
        f"At t = {playback_end} s · Consecutive fault streak: {latest_streak} windows · "
        f"Class probability: {latest_conf * 100:.1f}%"
    )
    banner_badge = "SUSTAINED ALERT"
elif latest_status == "Transient Prediction":
    banner_title = f"Transient Prediction: {get_class_display(latest_pred)} (Unconfirmed)"
    banner_desc = (
        f"At t = {playback_end} s · Streak: {latest_streak}/{SUSTAINED_CONSECUTIVE_WINDOWS} "
        f"required windows · Class probability: {latest_conf * 100:.1f}%"
    )
    banner_badge = "TRANSIENT"
else:
    banner_title = "Predicted State: Healthy"
    banner_desc = f"At t = {playback_end} s · Model confidence: {latest_conf * 100:.1f}%"
    banner_badge = "HEALTHY"

render_status_banner(
    title=banner_title,
    description=banner_desc,
    badge_text=banner_badge,
    accent_color=get_alert_color(latest_status),
)

run_alert_summary, alert_events = summarize_predicted_alerts(
    alert_view,
    consecutive_required=SUSTAINED_CONSECUTIVE_WINDOWS,
)
s_row = run_alert_summary.iloc[0]

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        label="Latest Predicted State",
        value=get_class_display(latest_pred),
        subtitle=f"Confidence: {latest_conf * 100:.1f}%",
        accent_color=get_class_color(latest_pred),
    )
with k2:
    render_kpi_card(
        label="Sustained Alert Windows",
        value=f"{int(s_row['sustained_alert_windows']):,}",
        subtitle=f"{int(s_row['sustained_alert_episodes'])} episode(s)",
        accent_color="#EF4444" if int(s_row["sustained_alert_windows"]) > 0 else "#10B981",
    )
with k3:
    render_kpi_card(
        label="Transient Windows (1–2)",
        value=f"{int(s_row['transient_windows']):,}",
        subtitle="Below 3-window confirmation rule",
        accent_color="#EAB308",
    )
with k4:
    first_t = s_row["first_sustained_alert_t_sec"]
    first_cls = s_row["first_sustained_alert_class"]
    render_kpi_card(
        label="First Sustained Alert",
        value=f"t = {int(first_t)} s" if pd.notna(first_t) else "None",
        subtitle=get_class_display(str(first_cls)) if pd.notna(first_cls) else "No sustained alert in view",
        accent_color=get_class_color(str(first_cls)) if pd.notna(first_cls) else "#10B981",
    )

# Synchronized probability & predicted state timeline
st.plotly_chart(
    plot_prediction_and_alert_timeline(
        alert_view,
        classes=bundle.classes,
        show_true_labels=show_true_overlay,
        height=450,
    ),
    use_container_width=True,
)

ev_col, dist_col = st.columns([1.4, 1.0])
with ev_col:
    st.markdown("**Predicted Sustained Alert Episodes**")
    if alert_events.empty:
        st.info("No sustained predicted-fault alert episodes in the selected time window.")
    else:
        st.dataframe(
            alert_events[
                [
                    "predicted_fault_label",
                    "episode_start_t_sec",
                    "trigger_t_sec",
                    "episode_end_t_sec",
                    "sustained_windows",
                ]
            ].rename(
                columns={
                    "predicted_fault_label": "Predicted Fault",
                    "episode_start_t_sec": "Streak Start (s)",
                    "trigger_t_sec": "Alert Trigger (s)",
                    "episode_end_t_sec": "Episode End (s)",
                    "sustained_windows": "Alert Windows",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

with dist_col:
    st.plotly_chart(
        plot_predicted_class_distribution(alert_view, height=280),
        use_container_width=True,
    )

# Raw Sensor Telemetry Grid
if diag_view is not None:
    st.markdown("---")
    render_section_header(
        tag_text="Telemetry",
        title="Sensor Streams & Baseline Estimates",
        tag_kind="pred",
    )
    onset_t = None
    if has_valid_ground_truth_labels(diag_view):
        fault_rows = diag_view[diag_view["label"] != "Healthy"]
        if not fault_rows.empty:
            onset_t = float(fault_rows["t_sec"].iloc[0])

    sensor_specs = [
        ("spindle_temp", "baseline_thermal"),
        ("spindle_current", "baseline_mechanical"),
        ("vib_rms", "baseline_vibration"),
        ("vib_hf_ratio", "baseline_hf"),
        ("following_error", "baseline_servo"),
        ("reversal_spike", None),
    ]
    for i in range(0, len(sensor_specs), 2):
        col_l, col_r = st.columns(2)
        for col_obj, (s_col, b_col) in zip((col_l, col_r), sensor_specs[i : i + 2]):
            meta = SENSOR_METADATA[s_col]
            with col_obj:
                st.plotly_chart(
                    plot_sensor_telemetry(
                        diag_view,
                        sensor_col=s_col,
                        label=meta["label"],
                        unit=meta["unit"],
                        baseline_col=b_col,
                        onset_t_sec=onset_t,
                        show_states=show_state_bands,
                        height=285,
                    ),
                    use_container_width=True,
                )

# ---------------------------------------------------------------------------
# SECTION 2: VERIFIED GROUND-TRUTH EVALUATION (LABELS PRESENT ONLY)
# ---------------------------------------------------------------------------
if has_valid_ground_truth_labels(alert_view):
    st.markdown("---")
    render_section_header(
        tag_text="Ground-Truth Evaluation · Labels Present",
        title="Verified Evaluation Metrics (Exact V4 Methodology)",
        tag_kind="eval",
        caption=(
            "Computed strictly against the dataset's ground-truth `label` column, "
            "reproducing validate_stress_v4.py and detection_delay_v4.py."
        ),
    )

    metrics = compute_classification_metrics(
        alert_view["label"],
        alert_view["predicted_label"],
    )
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card(
            label="Verified Accuracy",
            value=f"{metrics['accuracy'] * 100:.2f}%",
            subtitle=f"{metrics['correct_samples']:,} / {metrics['total_samples']:,} windows",
            accent_color="#10B981",
        )
    with m2:
        far = metrics["healthy_far"]
        render_kpi_card(
            label="Healthy False Alarm Rate",
            value=f"{far * 100:.3f}%" if far is not None else "N/A",
            subtitle=f"{metrics['healthy_false_alarms']} / {metrics['healthy_total']} healthy windows",
            accent_color="#F59E0B",
        )
    with m3:
        render_kpi_card(
            label="Misclassified Windows",
            value=f"{metrics['error_samples']:,}",
            subtitle="Across selected replay range",
            accent_color="#F97316" if metrics["error_samples"] > 0 else "#10B981",
        )
    with m4:
        delay_run_df, _ = compute_detection_delay_v4(alert_view)
        if not delay_run_df.empty:
            d_val = delay_run_df["detection_delay_seconds"].iloc[0]
            render_kpi_card(
                label="Verified Detection Delay",
                value=f"{int(d_val)} s" if pd.notna(d_val) else "Not Detected",
                subtitle="3 consecutive correct fault predictions",
                accent_color="#A78BFA",
            )
        else:
            render_kpi_card(
                label="Verified Detection Delay",
                value="N/A",
                subtitle="No fault labels in current view",
                accent_color="#94A3B8",
            )

    eval_l, eval_r = st.columns([1.15, 1.0])
    with eval_l:
        st.plotly_chart(
            plot_confusion_matrix(
                metrics["confusion_matrix"],
                title=f"Confusion Matrix — {selected_run}",
                normalize_rows=False,
                height=360,
            ),
            use_container_width=True,
        )
    with eval_r:
        st.markdown("**Per-Class Metrics**")
        pc_display = metrics["per_class"].copy()
        pc_display["precision"] = (pc_display["precision"] * 100).round(2)
        pc_display["recall"] = (pc_display["recall"] * 100).round(2)
        pc_display["f1_score"] = (pc_display["f1_score"] * 100).round(2)
        st.dataframe(
            pc_display[["display_name", "precision", "recall", "f1_score", "support"]].rename(
                columns={
                    "display_name": "Class",
                    "precision": "Precision (%)",
                    "recall": "Recall (%)",
                    "f1_score": "F1 (%)",
                    "support": "Windows",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        if not delay_run_df.empty:
            st.markdown("**Detection Delay Detail (`detection_delay_v4.py` Alignment)**")
            st.dataframe(delay_run_df, use_container_width=True, hide_index=True)
