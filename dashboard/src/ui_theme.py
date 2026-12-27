"""Shared industrial dark control-room styling and UI helpers for Streamlit."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from .config import (
    ALERT_COLORS,
    CLASS_COLORS,
    CLASS_DISPLAY_NAMES,
    SYNTHETIC_DATA_NOTICE,
)

INDUSTRIAL_CSS = """
<style>
    /* Global spacing & typography */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1440px;
    }

    h1, h2, h3 {
        letter-spacing: -0.015em;
    }

    /* Sidebar polish */
    [data-testid="stSidebar"] {
        border-right: 1px solid #1E293B;
    }

    /* Industrial KPI Card */
    .cnc-card {
        background: linear-gradient(145deg, #131C2B 0%, #0F1724 100%);
        border: 1px solid #223047;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .cnc-card-accent {
        border-left: 4px solid var(--accent, #38BDF8);
    }
    .cnc-kpi-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }
    .cnc-kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
    }
    .cnc-kpi-sub {
        font-size: 0.78rem;
        color: #94A3B8;
        margin-top: 0.3rem;
    }

    /* Status Banner */
    .cnc-banner {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        background: #131C2B;
        border: 1px solid #223047;
        border-left: 5px solid var(--accent, #10B981);
        border-radius: 10px;
        padding: 0.95rem 1.25rem;
        margin-bottom: 1rem;
    }
    .cnc-banner-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .cnc-banner-desc {
        font-size: 0.85rem;
        color: #CBD5E1;
        margin-top: 0.15rem;
    }
    .cnc-pill {
        display: inline-block;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        border: 1px solid currentColor;
        background: rgba(15, 23, 36, 0.75);
    }

    /* Section divider badge */
    .cnc-section-tag {
        display: inline-block;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.18rem 0.55rem;
        border-radius: 4px;
        margin-bottom: 0.35rem;
    }
    .cnc-tag-pred {
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .cnc-tag-eval {
        color: #A78BFA;
        background: rgba(167, 139, 250, 0.12);
        border: 1px solid rgba(167, 139, 250, 0.35);
    }
    .cnc-tag-warn {
        color: #FBBF24;
        background: rgba(251, 191, 36, 0.12);
        border: 1px solid rgba(251, 191, 36, 0.35);
    }

    /* Subtle notice box */
    .cnc-notice {
        background: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, 0.32);
        border-radius: 8px;
        padding: 0.65rem 0.95rem;
        font-size: 0.82rem;
        color: #FDE68A;
        margin: 0.6rem 0 1.0rem 0;
    }

    /* Read-only badge in sidebar */
    .cnc-ro-badge {
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 8px;
        padding: 0.55rem 0.75rem;
        font-size: 0.75rem;
        color: #6EE7B7;
        margin-top: 0.75rem;
    }
</style>
"""


def apply_industrial_theme() -> None:
    """Inject consistent industrial control-room CSS into the active page."""
    st.markdown(INDUSTRIAL_CSS, unsafe_allow_html=True)


def render_sidebar_footer() -> None:
    """Display read-only model lock indicator in the sidebar."""
    with st.sidebar:
        st.markdown("---")
        st.markdown(
            """
            <div class="cnc-ro-badge">
                <strong>MODEL LOCK: RANDOM FOREST V4</strong><br/>
                Read-only inference mode.<br/>
                No retraining or artifact writes.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent_color: str = "#38BDF8",
) -> None:
    """Render a compact dark KPI card."""
    sub_html = f'<div class="cnc-kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="cnc-card cnc-card-accent" style="--accent: {accent_color};">
            <div class="cnc-kpi-label">{label}</div>
            <div class="cnc-kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_banner(
    title: str,
    description: str,
    badge_text: str,
    accent_color: Optional[str] = None,
) -> None:
    """Render a horizontal machine status banner."""
    color = accent_color or "#10B981"
    st.markdown(
        f"""
        <div class="cnc-banner" style="--accent: {color};">
            <div>
                <div class="cnc-banner-title">{title}</div>
                <div class="cnc-banner-desc">{description}</div>
            </div>
            <span class="cnc-pill" style="color: {color};">{badge_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(
    tag_text: str,
    title: str,
    tag_kind: str = "pred",
    caption: Optional[str] = None,
) -> None:
    """Render a visually tagged section header ('pred', 'eval', or 'warn')."""
    cls_map = {
        "pred": "cnc-tag-pred",
        "eval": "cnc-tag-eval",
        "warn": "cnc-tag-warn",
    }
    tag_cls = cls_map.get(tag_kind, "cnc-tag-pred")
    st.markdown(
        f'<span class="cnc-section-tag {tag_cls}">{tag_text}</span>',
        unsafe_allow_html=True,
    )
    st.subheader(title)
    if caption:
        st.caption(caption)


def render_synthetic_notice(extra: Optional[str] = None) -> None:
    """Render clear synthetic-data transparency banner."""
    text = f"<strong>Synthetic Data Notice:</strong> {SYNTHETIC_DATA_NOTICE}"
    if extra:
        text += f" {extra}"
    st.markdown(f'<div class="cnc-notice">{text}</div>', unsafe_allow_html=True)


def get_class_color(cls_name: str) -> str:
    return CLASS_COLORS.get(cls_name, "#94A3B8")


def get_class_display(cls_name: str) -> str:
    return CLASS_DISPLAY_NAMES.get(cls_name, cls_name)


def get_alert_color(status: str) -> str:
    return ALERT_COLORS.get(status, "#94A3B8")
