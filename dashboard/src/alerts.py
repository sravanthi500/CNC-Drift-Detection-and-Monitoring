"""Separated alert & evaluation logic for unlabelled vs. labelled datasets.

Strict separation:
  1. Unlabelled operational alerts (label-independent):
     - Triggers a Sustained Predicted Fault Alert only after 3 consecutive
       windows predict the SAME non-Healthy fault class.
     - Single or 2-window fault predictions are marked as Transient Predictions.
     - Never references ground-truth labels and never reports correctness,
       accuracy, recall, false-alarm rate, or verified detection delay.

  2. Labelled ground-truth evaluation (requires valid 'label' column):
     - Preserves the exact evaluation & detection-delay methodology from:
       05_Validation_Results/validate_stress_v4.py
       05_Validation_Results/detection_delay_v4.py
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from .config import (
    CLASS_DISPLAY_NAMES,
    MODEL_CLASSES_SORTED,
    SUSTAINED_CONSECUTIVE_WINDOWS,
    VALID_CLASSES,
    WINDOW,
)


# ---------------------------------------------------------------------------
# 1. LABEL-INDEPENDENT OPERATIONAL ALERT PIPELINE
# ---------------------------------------------------------------------------

def compute_sustained_predicted_alerts(
    results_df: pd.DataFrame,
    consecutive_required: int = SUSTAINED_CONSECUTIVE_WINDOWS,
) -> pd.DataFrame:
    """Compute sustained predicted-fault alerts purely from model predictions.

    A sustained alert activates only when `consecutive_required` (default 3)
    consecutive feature windows within the same `run_id` predict the exact
    same non-Healthy fault class. Any change in predicted class or return to
    Healthy immediately resets the streak counter.

    This function deliberately ignores any `label` column.
    """
    if consecutive_required < 1:
        raise ValueError("consecutive_required must be >= 1.")

    df = results_df.copy()
    has_run = "run_id" in df.columns
    group_key = df["run_id"] if has_run else pd.Series("run_0", index=df.index)

    streaks = np.zeros(len(df), dtype=int)
    statuses: List[str] = ["Healthy"] * len(df)
    alert_active = np.zeros(len(df), dtype=bool)
    alert_class: List[Optional[str]] = [None] * len(df)

    # Track global positions via iloc indices
    pos_series = pd.Series(np.arange(len(df)), index=df.index)

    for _, idx_group in pos_series.groupby(group_key, sort=False):
        positions = idx_group.to_numpy()
        preds = df["predicted_label"].iloc[positions].to_numpy()

        # Ensure chronological evaluation if t_sec is available
        if "t_sec" in df.columns:
            t_vals = df["t_sec"].iloc[positions].to_numpy()
            order = np.argsort(t_vals, kind="mergesort")
            positions = positions[order]
            preds = preds[order]

        prev_fault: Optional[str] = None
        current_streak = 0

        for pos, pred in zip(positions, preds):
            pred_str = str(pred)
            if pred_str == "Healthy":
                prev_fault = None
                current_streak = 0
                streaks[pos] = 0
                statuses[pos] = "Healthy"
                alert_active[pos] = False
                alert_class[pos] = None
            else:
                if pred_str == prev_fault:
                    current_streak += 1
                else:
                    prev_fault = pred_str
                    current_streak = 1

                streaks[pos] = current_streak
                if current_streak >= consecutive_required:
                    statuses[pos] = "Sustained Predicted Alert"
                    alert_active[pos] = True
                    alert_class[pos] = pred_str
                else:
                    statuses[pos] = "Transient Prediction"
                    alert_active[pos] = False
                    alert_class[pos] = None

    df["consecutive_fault_count"] = streaks
    df["alert_status"] = statuses
    df["sustained_alert_active"] = alert_active
    df["sustained_alert_class"] = alert_class
    return df


def summarize_predicted_alerts(
    alert_df: pd.DataFrame,
    consecutive_required: int = SUSTAINED_CONSECUTIVE_WINDOWS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize label-independent predicted alerts by run and event.

    Returns:
      - run_summary: one row per run with predicted distributions & alert counts
      - events_df: one row per contiguous sustained predicted-alert episode
    """
    has_run = "run_id" in alert_df.columns
    run_series = alert_df["run_id"] if has_run else pd.Series("run_0", index=alert_df.index)

    run_rows: List[Dict[str, object]] = []
    event_rows: List[Dict[str, object]] = []

    for run_id, group in alert_df.groupby(run_series, sort=False):
        if "t_sec" in group.columns:
            group = group.sort_values("t_sec", kind="mergesort").reset_index(drop=True)
        else:
            group = group.reset_index(drop=True)

        total = len(group)
        healthy_n = int((group["alert_status"] == "Healthy").sum())
        transient_n = int((group["alert_status"] == "Transient Prediction").sum())
        sustained_n = int((group["alert_status"] == "Sustained Predicted Alert").sum())

        pred_counts = group["predicted_label"].value_counts()
        dominant_pred = str(pred_counts.index[0]) if not pred_counts.empty else "N/A"

        # Identify contiguous sustained alert episodes for this run
        episode_count = 0
        first_alert_t = None
        first_alert_cls = None

        active_arr = group["sustained_alert_active"].to_numpy(dtype=bool)
        cls_arr = group["sustained_alert_class"].to_numpy()
        t_arr = group["t_sec"].to_numpy() if "t_sec" in group.columns else np.arange(total)

        i = 0
        while i < total:
            if not active_arr[i]:
                i += 1
                continue

            ep_cls = str(cls_arr[i])
            trigger_idx = i
            start_idx = max(0, i - consecutive_required + 1)
            j = i
            while j + 1 < total and active_arr[j + 1] and str(cls_arr[j + 1]) == ep_cls:
                j += 1
            end_idx = j

            episode_count += 1
            if first_alert_t is None:
                first_alert_t = t_arr[trigger_idx]
                first_alert_cls = ep_cls

            event_rows.append(
                {
                    "run_id": str(run_id),
                    "predicted_fault_class": ep_cls,
                    "predicted_fault_label": CLASS_DISPLAY_NAMES.get(ep_cls, ep_cls),
                    "episode_start_t_sec": t_arr[start_idx],
                    "trigger_t_sec": t_arr[trigger_idx],
                    "episode_end_t_sec": t_arr[end_idx],
                    "trigger_window_idx": int(trigger_idx),
                    "sustained_windows": int(end_idx - trigger_idx + 1),
                    "total_episode_windows": int(end_idx - start_idx + 1),
                }
            )
            i = j + 1

        run_rows.append(
            {
                "run_id": str(run_id),
                "total_windows": total,
                "dominant_predicted_class": dominant_pred,
                "healthy_predicted_windows": healthy_n,
                "transient_windows": transient_n,
                "sustained_alert_windows": sustained_n,
                "sustained_alert_episodes": episode_count,
                "first_sustained_alert_class": first_alert_cls,
                "first_sustained_alert_t_sec": first_alert_t,
            }
        )

    run_summary = pd.DataFrame(run_rows)
    events_df = pd.DataFrame(
        event_rows,
        columns=[
            "run_id",
            "predicted_fault_class",
            "predicted_fault_label",
            "episode_start_t_sec",
            "trigger_t_sec",
            "episode_end_t_sec",
            "trigger_window_idx",
            "sustained_windows",
            "total_episode_windows",
        ],
    )
    return run_summary, events_df


# ---------------------------------------------------------------------------
# 2. LABELLED GROUND-TRUTH EVALUATION PIPELINE (EXACT V4 METHODOLOGY)
# ---------------------------------------------------------------------------

def has_valid_ground_truth_labels(df: pd.DataFrame) -> bool:
    """Return True only when a non-null 'label' column containing valid V4 classes exists."""
    if "label" not in df.columns or df["label"].isna().any():
        return False
    values = set(df["label"].astype(str).unique())
    return len(values) > 0 and values.issubset(VALID_CLASSES)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    classes: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Compute verified classification metrics (ONLY for labelled datasets)."""
    labels = classes or MODEL_CLASSES_SORTED
    y_true_arr = np.asarray(y_true, dtype=str)
    y_pred_arr = np.asarray(y_pred, dtype=str)

    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    per_class_rows = []
    for cls in labels:
        entry = report_dict.get(cls, {})
        per_class_rows.append(
            {
                "class": cls,
                "display_name": CLASS_DISPLAY_NAMES.get(cls, cls),
                "precision": float(entry.get("precision", 0.0)),
                "recall": float(entry.get("recall", 0.0)),
                "f1_score": float(entry.get("f1-score", 0.0)),
                "support": int(entry.get("support", 0)),
            }
        )
    per_class_df = pd.DataFrame(per_class_rows)

    healthy_total = int(np.sum(y_true_arr == "Healthy"))
    if healthy_total > 0 and "Healthy" in labels:
        h_idx = labels.index("Healthy")
        healthy_correct = int(cm[h_idx, h_idx])
        healthy_false_alarms = healthy_total - healthy_correct
        healthy_far = healthy_false_alarms / healthy_total
        healthy_recall = healthy_correct / healthy_total
    else:
        healthy_correct = 0
        healthy_false_alarms = 0
        healthy_far = None
        healthy_recall = None

    total_samples = int(len(y_true_arr))
    correct_samples = int(np.sum(y_true_arr == y_pred_arr))

    return {
        "total_samples": total_samples,
        "correct_samples": correct_samples,
        "error_samples": total_samples - correct_samples,
        "accuracy": accuracy,
        "healthy_total": healthy_total,
        "healthy_correct": healthy_correct,
        "healthy_false_alarms": healthy_false_alarms,
        "healthy_far": healthy_far,
        "healthy_recall": healthy_recall,
        "confusion_matrix": cm_df,
        "per_class": per_class_df,
        "classes": labels,
    }


def compute_detection_delay_v4(
    results_df: pd.DataFrame,
    window: int = WINDOW,
    sustained_windows: int = SUSTAINED_CONSECUTIVE_WINDOWS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Exact reproduction of 05_Validation_Results/detection_delay_v4.py.

    Requires ground-truth `label` column. Defines stable detection as the first
    three consecutive CORRECT predictions matching the true `fault_class` at or
    after `onset_index`. Uses `approx_time = np.arange(len(group)) + window`
    for onset timestamp alignment, matching the existing validation script.
    """
    if not has_valid_ground_truth_labels(results_df):
        raise ValueError(
            "compute_detection_delay_v4 requires a valid ground-truth 'label' column."
        )

    has_run = "run_id" in results_df.columns
    run_series = results_df["run_id"] if has_run else pd.Series("run_0", index=results_df.index)

    results: List[Dict[str, object]] = []

    for run_id, group in results_df.groupby(run_series, sort=False):
        group = group.reset_index(drop=True)

        fault_classes = [x for x in group["label"].unique() if x != "Healthy"]
        if not fault_classes:
            continue

        fault_class = fault_classes[0]

        # Exact timestamp alignment used in detection_delay_v4.py
        group["approx_time"] = np.arange(len(group)) + window

        fault_positions = np.where(group["label"].to_numpy() == fault_class)[0]
        if len(fault_positions) == 0:
            continue

        onset_index = int(fault_positions[0])
        onset_time = int(group.loc[onset_index, "approx_time"])

        predictions = group["predicted_label"].to_numpy()

        # False alarms before actual fault onset
        pre_onset = group.iloc[:onset_index]
        false_alarms = int((pre_onset["predicted_label"] != "Healthy").sum())

        # First `sustained_windows` consecutive CORRECT fault predictions
        detection_index: Optional[int] = None
        for i in range(onset_index, len(group) - sustained_windows + 1):
            window_predictions = predictions[i : i + sustained_windows]
            if np.all(window_predictions == fault_class):
                detection_index = i
                break

        if detection_index is not None:
            detection_time: Optional[int] = int(group.loc[detection_index, "approx_time"])
            delay: Optional[int] = detection_time - onset_time
            detection_status = "Detected"
        else:
            detection_time = None
            delay = None
            detection_status = "Not detected"

        row: Dict[str, object] = {
            "profile_id": group["profile_id"].iloc[0] if "profile_id" in group.columns else None,
            "run_id": run_id,
            "fault_class": fault_class,
            "onset_time_seconds": onset_time,
            "first_stable_detection_seconds": detection_time,
            "detection_delay_seconds": delay,
            "pre_onset_false_alarms": false_alarms,
            "status": detection_status,
        }
        results.append(row)

    run_df = pd.DataFrame(
        results,
        columns=[
            "profile_id",
            "run_id",
            "fault_class",
            "onset_time_seconds",
            "first_stable_detection_seconds",
            "detection_delay_seconds",
            "pre_onset_false_alarms",
            "status",
        ],
    )

    if run_df.empty:
        summary_df = pd.DataFrame(
            columns=[
                "fault_class",
                "total_runs",
                "detected_runs",
                "mean_delay_seconds",
                "median_delay_seconds",
                "maximum_delay_seconds",
                "pre_onset_false_alarms",
            ]
        )
    else:
        summary_df = (
            run_df.groupby("fault_class")
            .agg(
                total_runs=("run_id", "count"),
                detected_runs=("detection_delay_seconds", "count"),
                mean_delay_seconds=("detection_delay_seconds", "mean"),
                median_delay_seconds=("detection_delay_seconds", "median"),
                maximum_delay_seconds=("detection_delay_seconds", "max"),
                pre_onset_false_alarms=("pre_onset_false_alarms", "sum"),
            )
            .reset_index()
        )

    return run_df, summary_df