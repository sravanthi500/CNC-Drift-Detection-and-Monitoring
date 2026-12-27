"""Reusable Plotly industrial charts for the CNC Drift Detection Dashboard."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import (
    ALERT_COLORS,
    CLASS_COLORS,
    CLASS_DISPLAY_NAMES,
    STATE_COLORS,
    STATE_DISPLAY_NAMES,
)

BASE_LAYOUT: Dict[str, object] = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(19, 28, 43, 0.72)",
    plot_bgcolor="rgba(11, 17, 27, 0.85)",
    font=dict(family="Inter, Segoe UI, sans-serif", color="#E2E8F0", size=12),
    margin=dict(l=52, r=24, t=48, b=46),
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1.0,
        bgcolor="rgba(0,0,0,0)",
    ),
)


def _apply_base(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    fig.update_layout(**BASE_LAYOUT, title=dict(text=title, x=0.02, font=dict(size=14)), height=height)
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.25)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.25)")
    return fig


def _add_state_bands(fig: go.Figure, df: pd.DataFrame, max_bands: int = 120) -> None:
    """Add faint background shading for CNC operating states (warm_up, rapid, cutting)."""
    if "state" not in df.columns or "t_sec" not in df.columns or df.empty:
        return

    states = df["state"].to_numpy()
    times = df["t_sec"].to_numpy()

    segments = []
    start_idx = 0
    for i in range(1, len(states)):
        if states[i] != states[start_idx]:
            segments.append((states[start_idx], times[start_idx], times[i - 1]))
            start_idx = i
    segments.append((states[start_idx], times[start_idx], times[-1]))

    if len(segments) > max_bands:
        return

    for state_name, x0, x1 in segments:
        color = STATE_COLORS.get(str(state_name))
        if color:
            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor=color,
                line_width=0,
                layer="below",
            )


def plot_sensor_telemetry(
    diag_df: pd.DataFrame,
    sensor_col: str,
    label: str,
    unit: str,
    baseline_col: Optional[str] = None,
    onset_t_sec: Optional[float] = None,
    show_states: bool = True,
    height: int = 300,
) -> go.Figure:
    """Plot a single raw sensor series with optional baseline & operating-state shading."""
    fig = go.Figure()
    if show_states:
        _add_state_bands(fig, diag_df)

    fig.add_trace(
        go.Scatter(
            x=diag_df["t_sec"],
            y=diag_df[sensor_col],
            mode="lines",
            name=f"Measured {label}",
            line=dict(color="#38BDF8", width=1.6),
        )
    )

    if baseline_col and baseline_col in diag_df.columns:
        fig.add_trace(
            go.Scatter(
                x=diag_df["t_sec"],
                y=diag_df[baseline_col],
                mode="lines",
                name="V4 Baseline Estimate",
                line=dict(color="#94A3B8", width=1.5, dash="dash"),
            )
        )

    if onset_t_sec is not None:
        fig.add_vline(
            x=onset_t_sec,
            line_dash="dot",
            line_color="#F87171",
            line_width=1.5,
            annotation_text="Labeled onset",
            annotation_position="top right",
            annotation_font_color="#FCA5A5",
        )

    _apply_base(fig, f"{label} ({unit})", height=height)
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text=unit)
    return fig


def plot_prediction_and_alert_timeline(
    alert_df: pd.DataFrame,
    classes: List[str],
    show_true_labels: bool = False,
    height: int = 440,
) -> go.Figure:
    """Synchronized two-panel chart: predicted class probabilities + alert state timeline."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.62, 0.38],
        subplot_titles=(
            "Model Output — Class Probabilities (predict_proba)",
            "Predicted State & Sustained Alert Status (3 Consecutive Same-Fault Windows)",
        ),
    )

    t = alert_df["t_sec"]
    for cls in classes:
        prob_col = f"prob_{cls}"
        if prob_col in alert_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=alert_df[prob_col],
                    mode="lines",
                    name=CLASS_DISPLAY_NAMES.get(cls, cls),
                    line=dict(color=CLASS_COLORS.get(cls, "#94A3B8"), width=1.8),
                ),
                row=1,
                col=1,
            )

    # Numeric encoding for predicted class step line
    cls_to_num = {c: idx for idx, c in enumerate(["Healthy", "Thermal", "Mechanical", "Servo"])}
    pred_num = alert_df["predicted_label"].map(cls_to_num)

    fig.add_trace(
        go.Scatter(
            x=t,
            y=pred_num,
            mode="lines",
            name="Predicted Class",
            line=dict(color="#E2E8F0", width=1.5, shape="hv"),
            showlegend=False,
            customdata=[CLASS_DISPLAY_NAMES.get(str(x), str(x)) for x in alert_df["predicted_label"]],
            hovertemplate="t=%{x}s<br>Predicted: %{customdata}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    # Highlight transient & sustained alert markers
    for status, color in [
        ("Transient Prediction", ALERT_COLORS["Transient Prediction"]),
        ("Sustained Predicted Alert", ALERT_COLORS["Sustained Predicted Alert"]),
    ]:
        sub = alert_df[alert_df["alert_status"] == status]
        if not sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=sub["t_sec"],
                    y=sub["predicted_label"].map(cls_to_num),
                    mode="markers",
                    name=status,
                    marker=dict(color=color, size=5 if status.startswith("Sustained") else 6, opacity=0.85),
                ),
                row=2,
                col=1,
            )

    if show_true_labels and "label" in alert_df.columns:
        fig.add_trace(
            go.Scatter(
                x=t,
                y=alert_df["label"].map(cls_to_num),
                mode="lines",
                name="Ground-Truth Label",
                line=dict(color="#A78BFA", width=1.8, dash="dot", shape="hv"),
                customdata=[CLASS_DISPLAY_NAMES.get(str(x), str(x)) for x in alert_df["label"]],
                hovertemplate="t=%{x}s<br>True Label: %{customdata}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        **BASE_LAYOUT,
        height=height,
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)")
    fig.update_yaxes(title_text="Probability", range=[-0.03, 1.05], row=1, col=1)
    fig.update_yaxes(
        tickmode="array",
        tickvals=[0, 1, 2, 3],
        ticktext=["Healthy", "Thermal Drift", "Mechanical Drift", "Servo Drift"],
        range=[-0.4, 3.4],
        row=2,
        col=1,
    )
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    return fig


def plot_residuals_grid(
    diag_df: pd.DataFrame,
    normalized: bool = True,
    onset_t_sec: Optional[float] = None,
    height: int = 580,
) -> go.Figure:
    """3×2 grid of all 6 V4 residual channels (5 normalized + raw reversal_spike)."""
    channels = [
        ("thermal", "Thermal Residual", "#F59E0B"),
        ("mechanical", "Mechanical (Current) Residual", "#F97316"),
        ("vibration", "Vibration RMS Residual", "#FB7185"),
        ("hf", "HF Vibration Ratio Residual", "#C084FC"),
        ("servo", "Servo Following Error Residual", "#38BDF8"),
        ("reversal", "Reversal Spike (Raw — Unscaled)", "#2DD4BF"),
    ]

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=[title for _, title, _ in channels],
        shared_xaxes=True,
        vertical_spacing=0.10,
        horizontal_spacing=0.07,
    )

    for idx, (ch, title, color) in enumerate(channels):
        row = idx // 2 + 1
        col = idx % 2 + 1
        col_name = f"norm_residual_{ch}" if normalized else f"residual_{ch}"

        fig.add_trace(
            go.Scatter(
                x=diag_df["t_sec"],
                y=diag_df[col_name],
                mode="lines",
                name=title,
                line=dict(color=color, width=1.2),
                showlegend=False,
            ),
            row=row,
            col=col,
        )

        if normalized and ch != "reversal":
            for bound in (-3.0, 3.0):
                fig.add_hline(
                    y=bound,
                    line_dash="dot",
                    line_color="rgba(148, 163, 184, 0.35)",
                    line_width=1,
                    row=row,
                    col=col,
                )

        if onset_t_sec is not None:
            fig.add_vline(
                x=onset_t_sec,
                line_dash="dot",
                line_color="rgba(248, 113, 113, 0.7)",
                line_width=1,
                row=row,
                col=col,
            )

    mode_label = "Normalized (z-MAD; reversal raw)" if normalized else "Raw Physical Units"
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=f"Physics-Informed Residuals — {mode_label}", x=0.02, font=dict(size=14)),
        height=height,
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)")
    fig.update_xaxes(title_text="Time (s)", row=3, col=1)
    fig.update_xaxes(title_text="Time (s)", row=3, col=2)
    return fig


def plot_feature_timeseries(
    features_df: pd.DataFrame,
    t_sec: pd.Series | np.ndarray,
    selected_features: List[str],
    height: int = 380,
) -> go.Figure:
    """Plot selected rolling-window features over time."""
    palette = ["#38BDF8", "#F59E0B", "#10B981", "#F97316", "#A78BFA", "#FB7185"]
    fig = go.Figure()
    for i, feat in enumerate(selected_features):
        if feat in features_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=t_sec,
                    y=features_df[feat],
                    mode="lines",
                    name=feat,
                    line=dict(color=palette[i % len(palette)], width=1.6),
                )
            )
    _apply_base(fig, "Rolling-Window Feature Trajectories (WINDOW = 30)", height=height)
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Feature Value")
    return fig


def plot_confusion_matrix(
    cm_df: pd.DataFrame,
    title: str,
    normalize_rows: bool = False,
    height: int = 400,
) -> go.Figure:
    """Render an annotated Plotly confusion matrix heatmap."""
    display_labels = [CLASS_DISPLAY_NAMES.get(c, c) for c in cm_df.columns]
    matrix = cm_df.to_numpy(dtype=float)

    if normalize_rows:
        row_sums = matrix.sum(axis=1, keepdims=True)
        z = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0) * 100.0
        text = [[f"{val:.2f}%<br>({int(raw):,})" for val, raw in zip(rz, rraw)] for rz, rraw in zip(z, matrix)]
        colorbar_title = "Row %"
        hover = "True: %{y}<br>Predicted: %{x}<br>Share: %{z:.2f}%<extra></extra>"
    else:
        z = matrix
        text = [[f"{int(v):,}" for v in row] for row in matrix]
        colorbar_title = "Windows"
        hover = "True: %{y}<br>Predicted: %{x}<br>Count: %{z:,.0f}<extra></extra>"

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=display_labels,
            y=display_labels,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=12, color="#F8FAFC"),
            colorscale=[
                [0.0, "#0F172A"],
                [0.35, "#1E3A5F"],
                [0.7, "#0284C7"],
                [1.0, "#38BDF8"],
            ],
            colorbar=dict(title=colorbar_title),
            hovertemplate=hover,
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(19, 28, 43, 0.72)",
        plot_bgcolor="rgba(11, 17, 27, 0.85)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#E2E8F0", size=12),
        title=dict(text=title, x=0.02, font=dict(size=14)),
        xaxis=dict(title="Predicted Class", side="bottom"),
        yaxis=dict(title="True Class", autorange="reversed"),
        margin=dict(l=90, r=30, t=54, b=64),
        height=height,
    )
    return fig


def plot_feature_importance(imp_df: pd.DataFrame, height: int = 520) -> go.Figure:
    """Horizontal bar chart of all 22 V4 Random Forest feature importances."""
    ordered = imp_df.sort_values("Importance", ascending=True).copy()

    def _bar_color(name: str) -> str:
        if name.startswith("thermal"):
            return CLASS_COLORS["Thermal"]
        if name.startswith("servo") or name.startswith("reversal"):
            return CLASS_COLORS["Servo"]
        if name.startswith("mechanical") or name.startswith("vibration") or name.startswith("hf"):
            return CLASS_COLORS["Mechanical"]
        return "#94A3B8"

    fig = go.Figure(
        go.Bar(
            x=ordered["Importance"] * 100.0,
            y=ordered["Feature"],
            orientation="h",
            marker_color=[_bar_color(f) for f in ordered["Feature"]],
            text=[f"{v * 100:.2f}%" for v in ordered["Importance"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:.3f}%<extra></extra>",
        )
    )
    _apply_base(fig, "Random Forest V4 — Gini Feature Importance (All 22 Features)", height=height)
    fig.update_layout(margin=dict(l=155, r=60, t=48, b=46), hovermode="closest")
    fig.update_xaxes(title_text="Importance (%)")
    return fig


def plot_profile_metrics(profile_df: pd.DataFrame, height: int = 340) -> go.Figure:
    """Dual-axis profile accuracy & Healthy FAR chart."""
    profiles = [f"Profile {p}" for p in profile_df["profile_id"]]
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=profiles,
            y=profile_df["accuracy_percent"],
            name="Accuracy (%)",
            marker_color="#10B981",
            text=[f"{v:.2f}%" for v in profile_df["accuracy_percent"]],
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=profiles,
            y=profile_df["healthy_false_alarm_percent"],
            name="Healthy FAR (%)",
            mode="lines+markers",
            line=dict(color="#F59E0B", width=2.2),
            marker=dict(size=8),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Profile-Wise Accuracy vs. Healthy False Alarm Rate", x=0.02, font=dict(size=14)),
        height=height,
    )
    fig.update_yaxes(title_text="Accuracy (%)", range=[95, 101], secondary_y=False, gridcolor="rgba(148,163,184,0.12)")
    fig.update_yaxes(title_text="Healthy FAR (%)", range=[0, max(1.5, float(profile_df["healthy_false_alarm_percent"].max()) * 1.4)], secondary_y=True)
    return fig


def plot_detection_delay(delay_run_df: pd.DataFrame, height: int = 360) -> go.Figure:
    """Run-wise verified detection delay grouped by profile and fault class."""
    fig = go.Figure()
    for fault in ["Thermal", "Mechanical", "Servo"]:
        sub = delay_run_df[delay_run_df["fault_class"] == fault]
        if not sub.empty:
            fig.add_trace(
                go.Bar(
                    x=[f"Profile {p}" for p in sub["profile_id"]],
                    y=sub["detection_delay_seconds"],
                    name=CLASS_DISPLAY_NAMES.get(fault, fault),
                    marker_color=CLASS_COLORS.get(fault, "#94A3B8"),
                    text=[f"{v:.0f}s" if pd.notna(v) else "N/A" for v in sub["detection_delay_seconds"]],
                    textposition="outside",
                )
            )
    _apply_base(fig, "Verified Detection Delay by Profile (3 Consecutive Correct Windows)", height=height)
    fig.update_layout(barmode="group", hovermode="closest")
    fig.update_yaxes(title_text="Detection Delay (seconds)")
    return fig


def plot_onset_accuracy(onset_df: pd.DataFrame, height: int = 340) -> go.Figure:
    """Compare fault classification accuracy Near Onset vs. After Onset."""
    fig = go.Figure()
    for region, color in [("Near onset", "#F59E0B"), ("After onset", "#10B981")]:
        sub = onset_df[onset_df["onset_region"] == region]
        if not sub.empty:
            fig.add_trace(
                go.Bar(
                    x=[CLASS_DISPLAY_NAMES.get(c, c) for c in sub["label"]],
                    y=sub["accuracy"],
                    name=region,
                    marker_color=color,
                    text=[f"{v:.2f}%" for v in sub["accuracy"]],
                    textposition="outside",
                )
            )
    _apply_base(fig, "Fault Accuracy by Region Around Onset (±60 s)", height=height)
    fig.update_layout(barmode="group", hovermode="closest")
    fig.update_yaxes(title_text="Accuracy (%)", range=[0, 112])
    return fig


def plot_predicted_class_distribution(results_df: pd.DataFrame, height: int = 300) -> go.Figure:
    """Donut chart showing predicted operating-state window distribution."""
    counts = results_df["predicted_label"].value_counts()
    labels = [CLASS_DISPLAY_NAMES.get(str(c), str(c)) for c in counts.index]
    colors = [CLASS_COLORS.get(str(c), "#94A3B8") for c in counts.index]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=counts.to_numpy(),
                hole=0.58,
                marker=dict(colors=colors, line=dict(color="#0B111B", width=2)),
                textinfo="label+percent",
                hovertemplate="%{label}: %{value:,} windows (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(19, 28, 43, 0.72)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#E2E8F0", size=12),
        title=dict(text="Predicted Class Distribution", x=0.02, font=dict(size=14)),
        margin=dict(l=20, r=20, t=48, b=20),
        height=height,
        showlegend=False,
    )
    return fig
