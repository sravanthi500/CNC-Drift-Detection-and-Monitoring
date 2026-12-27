"""Read-only, Streamlit-cached loaders for V4 artifacts, datasets, and validation CSVs."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import streamlit as st

from .config import (
    ERROR_ANALYSIS_FILES,
    MULTICONDITION_DATASET_PATH,
    STRESS_DATASET_PATH,
    VALIDATION_FILES,
)
from .v4_inference import V4ModelBundle, load_v4_bundle, verify_artifact_integrity


@st.cache_resource(show_spinner="Loading frozen Random Forest V4 artifacts...")
def get_v4_bundle() -> V4ModelBundle:
    """Load the five read-only V4 artifacts once per Streamlit server process."""
    return load_v4_bundle()


@st.cache_data(show_spinner="Loading multi-condition dataset...")
def load_multicondition_dataset() -> pd.DataFrame:
    """Load 01_Data/cnc_multicondition_dataset.csv read-only."""
    return pd.read_csv(MULTICONDITION_DATASET_PATH)


@st.cache_data(show_spinner="Loading independent stress dataset...")
def load_stress_dataset() -> pd.DataFrame:
    """Load 01_Data/cnc_stress_dataset_v4.csv read-only."""
    return pd.read_csv(STRESS_DATASET_PATH)


@st.cache_data(show_spinner=False)
def load_dataset_by_key(dataset_key: str) -> pd.DataFrame:
    """Return a built-in read-only dataset subset for monitoring/replay.

    Supported keys:
      - 'stress': Independent stress profiles 100-103
      - 'test': Unseen test profiles 8-11
      - 'train': Training profiles 0-7 (reference only; seen during V4 training)
    """
    if dataset_key == "stress":
        return load_stress_dataset().copy()
    if dataset_key == "test":
        df = load_multicondition_dataset()
        return df[df["split"] == "test"].copy()
    if dataset_key == "train":
        df = load_multicondition_dataset()
        return df[df["split"] == "train"].copy()
    raise ValueError(f"Unknown dataset key: {dataset_key}")


@st.cache_data(show_spinner=False)
def load_validation_table(key: str) -> pd.DataFrame:
    """Load a precomputed CSV from 05_Validation_Results/ read-only."""
    if key not in VALIDATION_FILES:
        raise KeyError(f"Unknown validation file key: {key}")
    return pd.read_csv(VALIDATION_FILES[key])


@st.cache_data(show_spinner=False)
def load_error_analysis_table(key: str) -> pd.DataFrame:
    """Load a precomputed CSV from 06_Error_Analysis/ read-only."""
    if key not in ERROR_ANALYSIS_FILES:
        raise KeyError(f"Unknown error analysis file key: {key}")
    return pd.read_csv(ERROR_ANALYSIS_FILES[key])


@st.cache_data(show_spinner=False)
def get_artifact_integrity_table() -> pd.DataFrame:
    """Compute read-only SHA-256 verification table for all five V4 artifacts."""
    return verify_artifact_integrity()


def get_dataset_summary_options() -> Dict[str, str]:
    """Human-readable selector labels for built-in datasets."""
    return {
        "stress": "Independent Stress Test (Profiles 100–103 — Unseen)",
        "test": "Unseen Profile Evaluation (Profiles 8–11 — Unseen)",
        "train": "Training Profiles (Profiles 0–7 — Reference Only)",
    }
