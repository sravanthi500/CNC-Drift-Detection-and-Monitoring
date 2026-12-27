"""Pure, read-only Random Forest V4 inference and preprocessing pipeline.

Replicates the exact feature engineering, baseline prediction, residual
normalization, feature ordering, and per-run sorting verified in:
  - 04_Version4_Final_Model/train_model_v4.py
  - 05_Validation_Results/validate_stress_v4.py

This module intentionally has zero Streamlit dependency so it can be verified
directly by dashboard/tests/verify_v4_parity.py.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from .config import (
    BASELINE_INPUTS,
    CANONICAL_FEATURE_ORDER,
    EXPECTED_ARTIFACT_SHA256,
    EXPECTED_FEATURE_COUNT,
    MIN_ROWS_PER_RUN,
    NORMALIZED_RESIDUAL_CHANNELS,
    OPTIONAL_METADATA_COLUMNS,
    REQUIRED_NUMERIC_COLUMNS,
    REQUIRED_SENSOR_COLUMNS,
    STATE_MAPPING,
    TARGET_COLUMNS,
    V4_MODEL_FILES,
    WINDOW,
)


class InputValidationError(ValueError):
    """Raised when an input DataFrame violates the V4 inference schema."""


@dataclass(frozen=True)
class V4ModelBundle:
    """Container for the five frozen, read-only V4 artifacts."""

    classifier: Any
    baseline_models: Dict[str, Any]
    thermal_params: np.ndarray
    residual_scales: Dict[str, float]
    feature_columns: List[str]
    artifact_paths: Dict[str, Path] = field(default_factory=dict)

    @property
    def classes(self) -> List[str]:
        return [str(c) for c in self.classifier.classes_]


@dataclass
class InferenceResult:
    """Structured output of exact V4 inference."""

    features: pd.DataFrame
    metadata: pd.DataFrame
    predictions: np.ndarray
    probabilities: pd.DataFrame
    confidence: np.ndarray
    results_df: pd.DataFrame
    warnings: List[str] = field(default_factory=list)
    diagnostics: Optional[pd.DataFrame] = None


# ---------------------------------------------------------------------------
# Artifact Loading & Integrity Verification (Read-Only)
# ---------------------------------------------------------------------------

def compute_sha256(path: Path) -> str:
    """Compute uppercase SHA-256 hex digest of a file without modifying it."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def verify_artifact_integrity(
    model_files: Optional[Dict[str, Path]] = None,
    expected_hashes: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Verify read-only SHA-256 digests of all five V4 model artifacts."""
    files = model_files or V4_MODEL_FILES
    expected = expected_hashes or EXPECTED_ARTIFACT_SHA256

    rows = []
    for key, path in files.items():
        exists = path.exists()
        actual_hash = compute_sha256(path) if exists else None
        size_bytes = path.stat().st_size if exists else None
        expected_hash = expected.get(key)
        matches = (actual_hash == expected_hash) if (actual_hash and expected_hash) else False
        rows.append(
            {
                "artifact": key,
                "filename": path.name,
                "path": str(path),
                "exists": exists,
                "size_bytes": size_bytes,
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
                "integrity_ok": bool(matches),
            }
        )
    return pd.DataFrame(rows)


def load_v4_bundle(model_files: Optional[Dict[str, Path]] = None) -> V4ModelBundle:
    """Load the five existing V4 pickle artifacts read-only."""
    files = model_files or V4_MODEL_FILES

    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required V4 model artifact(s) missing:\n" + "\n".join(missing)
        )

    classifier = joblib.load(files["classifier"])
    baseline_models = joblib.load(files["baseline_models"])
    thermal_params = np.asarray(joblib.load(files["thermal_params"]), dtype=float)
    residual_scales = dict(joblib.load(files["residual_scales"]))
    feature_columns = list(joblib.load(files["feature_columns"]))

    if len(feature_columns) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Loaded feature_columns count is {len(feature_columns)}; "
            f"expected {EXPECTED_FEATURE_COUNT}."
        )

    if feature_columns != CANONICAL_FEATURE_ORDER:
        raise ValueError(
            "Loaded feature_columns names or order do not match "
            "CANONICAL_FEATURE_ORDER.\n"
            f"Loaded:   {feature_columns}\n"
            f"Expected: {CANONICAL_FEATURE_ORDER}"
        )

    if thermal_params.shape != (3,):
        raise ValueError(
            f"Loaded thermal_params shape is {thermal_params.shape}; expected (3,)."
        )

    missing_baselines = set(BASELINE_INPUTS.keys()) - set(baseline_models.keys())
    if missing_baselines:
        raise ValueError(f"Missing baseline model(s): {sorted(missing_baselines)}")

    missing_scales = set(NORMALIZED_RESIDUAL_CHANNELS) - set(residual_scales.keys())
    if missing_scales:
        raise ValueError(f"Missing residual scale(s): {sorted(missing_scales)}")

    return V4ModelBundle(
        classifier=classifier,
        baseline_models=baseline_models,
        thermal_params=thermal_params,
        residual_scales=residual_scales,
        feature_columns=feature_columns,
        artifact_paths=dict(files),
    )


# ---------------------------------------------------------------------------
# Schema Validation
# ---------------------------------------------------------------------------

def validate_input_dataframe(
    df: pd.DataFrame,
    require_min_rows: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """Validate and copy input sensor data without mutating the caller's frame.

    Raises InputValidationError on any blocking schema issue.
    Returns (validated_copy, warnings).
    """
    if df is None or df.empty:
        raise InputValidationError("Input dataset is empty.")

    warnings: List[str] = []
    errors: List[str] = []

    missing_cols = [c for c in REQUIRED_SENSOR_COLUMNS if c not in df.columns]
    if missing_cols:
        raise InputValidationError(
            f"Missing required sensor column(s): {', '.join(missing_cols)}"
        )

    clean = df.copy()

    # Validate numeric columns strictly
    for col in REQUIRED_NUMERIC_COLUMNS:
        numeric = pd.to_numeric(clean[col], errors="coerce")
        invalid_count = int(numeric.isna().sum())
        if invalid_count > 0:
            errors.append(
                f"Column '{col}' contains {invalid_count} missing or non-numeric value(s)."
            )
        elif not np.isfinite(numeric.to_numpy(dtype=float)).all():
            errors.append(f"Column '{col}' contains infinite value(s).")
        else:
            clean[col] = numeric

    # Validate operating state encoding
    if clean["state"].isna().any():
        errors.append(
            f"Column 'state' contains {int(clean['state'].isna().sum())} missing value(s)."
        )
    else:
        state_str = clean["state"].astype(str).str.strip()
        unknown_states = sorted(set(state_str.unique()) - set(STATE_MAPPING.keys()))
        if unknown_states:
            errors.append(
                f"Unknown machine operating state(s): {', '.join(unknown_states)}. "
                f"Allowed values: {', '.join(STATE_MAPPING.keys())}."
            )
        else:
            clean["state"] = state_str
            clean["state_code"] = state_str.map(STATE_MAPPING).astype(int)

    # Check run_id presence & row counts
    if "run_id" not in clean.columns:
        clean["_internal_run_id"] = "uploaded_run_0"
        run_col = "_internal_run_id"
        warnings.append(
            "Column 'run_id' not provided; treating all rows as a single continuous run. "
            "If this file combines multiple runs, add a 'run_id' column so the recursive "
            "thermal model and rolling windows do not carry state across runs."
        )
    else:
        if clean["run_id"].isna().any():
            errors.append(
                f"Column 'run_id' contains {int(clean['run_id'].isna().sum())} missing value(s)."
            )
        run_col = "run_id"

    if errors:
        raise InputValidationError(" | ".join(errors))

    # Per-run checks (minimum rows, duplicate/unsorted timestamps)
    short_runs: List[str] = []
    unsorted_runs: List[str] = []
    duplicate_ts_runs: List[str] = []

    for run_id, group in clean.groupby(run_col, sort=False):
        run_label = str(run_id)
        if require_min_rows and len(group) < MIN_ROWS_PER_RUN:
            short_runs.append(f"{run_label} ({len(group)} rows)")
        ts = group["t_sec"].to_numpy()
        if not np.all(ts[:-1] <= ts[1:]):
            unsorted_runs.append(run_label)
        if group["t_sec"].duplicated().any():
            duplicate_ts_runs.append(run_label)

    if short_runs:
        raise InputValidationError(
            f"Each run requires at least {MIN_ROWS_PER_RUN} rows "
            f"(WINDOW={WINDOW} plus 1 sample for rolling slope diff). "
            f"Insufficient rows in: {', '.join(short_runs)}."
        )

    if unsorted_runs:
        warnings.append(
            f"Timestamps ('t_sec') were not sorted in run(s): {', '.join(unsorted_runs)}. "
            "Rows will be sorted by 't_sec' per run before inference."
        )

    if duplicate_ts_runs:
        warnings.append(
            f"Duplicate 't_sec' values detected in run(s): {', '.join(duplicate_ts_runs)}. "
            "Verify that multiple runs are not merged under one run_id."
        )

    return clean, warnings


# ---------------------------------------------------------------------------
# Exact V4 Physics Thermal Model, Residuals & Rolling Features
# ---------------------------------------------------------------------------

def thermal_predict(thermal_params: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    """First-order recursive CNC spindle temperature prediction (exact V4 form).

    T[t] = T[t-1] + alpha * (ambient[t] + b1 * rpm[t] + b2 * current[t]^2 - T[t-1])
    Initialized at measured spindle_temp[0].
    """
    alpha, b1, b2 = thermal_params

    ambient = frame["ambient_temp"].to_numpy()
    rpm = frame["spindle_rpm"].to_numpy()
    current = frame["spindle_current"].to_numpy()
    measured = frame["spindle_temp"].to_numpy()

    prediction = np.zeros(len(frame), dtype=float)
    prediction[0] = measured[0]

    for i in range(1, len(frame)):
        target_temperature = ambient[i] + b1 * rpm[i] + b2 * current[i] ** 2
        prediction[i] = prediction[i - 1] + alpha * (
            target_temperature - prediction[i - 1]
        )

    return prediction


def calculate_residuals(
    frame: pd.DataFrame,
    bundle: V4ModelBundle,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute baseline predictions and raw residuals for a single run.

    Returns (sorted_frame, baseline_predictions, residuals).
    """
    sorted_frame = frame.sort_values("t_sec", kind="mergesort").copy()

    if "state_code" not in sorted_frame.columns:
        sorted_frame["state_code"] = sorted_frame["state"].map(STATE_MAPPING)
        if sorted_frame["state_code"].isna().any():
            raise InputValidationError("Unknown machine operating state encountered.")

    baselines: Dict[str, np.ndarray] = {}
    residuals: Dict[str, np.ndarray] = {}

    # Physics-based thermal model
    thermal_pred = thermal_predict(bundle.thermal_params, sorted_frame)
    baselines["thermal"] = thermal_pred
    residuals["thermal"] = sorted_frame["spindle_temp"].to_numpy() - thermal_pred

    # Operating-condition linear baselines
    for name, columns in BASELINE_INPUTS.items():
        predicted = bundle.baseline_models[name].predict(sorted_frame[columns])
        baselines[name] = predicted
        residuals[name] = sorted_frame[TARGET_COLUMNS[name]].to_numpy() - predicted

    # Reversal spike is used raw (no baseline model, no scale division)
    baselines["reversal"] = np.zeros(len(sorted_frame), dtype=float)
    residuals["reversal"] = sorted_frame["reversal_spike"].to_numpy()

    return sorted_frame, baselines, residuals


def extract_features_for_run(
    frame: pd.DataFrame,
    bundle: V4ModelBundle,
    include_diagnostics: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Extract the exact 22 rolling-window V4 features for a single run.

    Returns:
      - X_run: exact 22 feature columns in canonical V4 order
      - meta_run: aligned metadata (run_id, t_sec, state, optional columns)
      - diag_run: optional raw/baseline/residual diagnostics per valid window
    """
    sorted_frame, baselines, residuals = calculate_residuals(frame, bundle)

    features = pd.DataFrame(index=sorted_frame.index)

    for name in NORMALIZED_RESIDUAL_CHANNELS:
        normalized = residuals[name] / bundle.residual_scales[name]
        series = pd.Series(normalized, index=sorted_frame.index)

        rolling = series.rolling(WINDOW, min_periods=WINDOW)

        features[name + "_mean"] = rolling.mean()
        features[name + "_std"] = rolling.std()
        features[name + "_slope"] = rolling.mean().diff()
        features[name + "_abs_mean"] = (
            series.abs().rolling(WINDOW, min_periods=WINDOW).mean()
        )

    # Reversal spike is NOT divided by residual_scales["reversal"] in V4.
    spike = pd.Series(residuals["reversal"], index=sorted_frame.index)
    features["reversal_mean"] = spike.rolling(WINDOW, min_periods=WINDOW).mean()
    features["reversal_max"] = spike.rolling(WINDOW, min_periods=WINDOW).max()

    # Track validity identically to V4: replace([inf, -inf], nan).dropna()
    features = features.replace([np.inf, -np.inf], np.nan)
    valid_mask = ~features.isna().any(axis=1)

    X_run = features.loc[valid_mask, bundle.feature_columns].copy()

    # Build aligned metadata (never passed into classifier)
    meta_data: Dict[str, Any] = {
        "t_sec": sorted_frame.loc[valid_mask, "t_sec"].to_numpy(),
        "state": sorted_frame.loc[valid_mask, "state"].to_numpy(),
    }
    if "run_id" in sorted_frame.columns:
        meta_data["run_id"] = sorted_frame.loc[valid_mask, "run_id"].to_numpy()
    elif "_internal_run_id" in sorted_frame.columns:
        meta_data["run_id"] = sorted_frame.loc[valid_mask, "_internal_run_id"].to_numpy()
    else:
        meta_data["run_id"] = np.repeat("run_0", int(valid_mask.sum()))

    for opt_col in OPTIONAL_METADATA_COLUMNS:
        if opt_col != "run_id" and opt_col in sorted_frame.columns:
            meta_data[opt_col] = sorted_frame.loc[valid_mask, opt_col].to_numpy()

    meta_run = pd.DataFrame(meta_data)

    diag_run: Optional[pd.DataFrame] = None
    if include_diagnostics:
        diag_dict: Dict[str, Any] = {
            "run_id": sorted_frame["run_id"].to_numpy()
            if "run_id" in sorted_frame.columns
            else sorted_frame["_internal_run_id"].to_numpy()
            if "_internal_run_id" in sorted_frame.columns
            else np.repeat("run_0", len(sorted_frame)),
            "t_sec": sorted_frame["t_sec"].to_numpy(),
            "state": sorted_frame["state"].to_numpy(),
            "is_valid_window": valid_mask.to_numpy(),
            "spindle_rpm": sorted_frame["spindle_rpm"].to_numpy(),
            "feed_rate": sorted_frame["feed_rate"].to_numpy(),
            "ambient_temp": sorted_frame["ambient_temp"].to_numpy(),
            "spindle_temp": sorted_frame["spindle_temp"].to_numpy(),
            "spindle_current": sorted_frame["spindle_current"].to_numpy(),
            "vib_rms": sorted_frame["vib_rms"].to_numpy(),
            "vib_hf_ratio": sorted_frame["vib_hf_ratio"].to_numpy(),
            "following_error": sorted_frame["following_error"].to_numpy(),
            "reversal_spike": sorted_frame["reversal_spike"].to_numpy(),
        }
        if "label" in sorted_frame.columns:
            diag_dict["label"] = sorted_frame["label"].to_numpy()

        for ch in ["thermal", "mechanical", "vibration", "hf", "servo", "reversal"]:
            diag_dict[f"baseline_{ch}"] = baselines[ch]
            diag_dict[f"residual_{ch}"] = residuals[ch]
            if ch in NORMALIZED_RESIDUAL_CHANNELS:
                diag_dict[f"norm_residual_{ch}"] = (
                    residuals[ch] / bundle.residual_scales[ch]
                )
            else:
                diag_dict[f"norm_residual_{ch}"] = residuals[ch]

        diag_run = pd.DataFrame(diag_dict)

    return X_run, meta_run, diag_run


def extract_features(
    df: pd.DataFrame,
    bundle: V4ModelBundle,
    include_diagnostics: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], Optional[pd.DataFrame]]:
    """Validate input data and extract V4 features grouped per run_id (sort=False)."""
    clean, warnings = validate_input_dataframe(df, require_min_rows=True)
    run_col = "run_id" if "run_id" in clean.columns else "_internal_run_id"

    feature_parts: List[pd.DataFrame] = []
    meta_parts: List[pd.DataFrame] = []
    diag_parts: List[pd.DataFrame] = []

    for _, run in clean.groupby(run_col, sort=False):
        X_run, meta_run, diag_run = extract_features_for_run(
            run,
            bundle,
            include_diagnostics=include_diagnostics,
        )
        feature_parts.append(X_run)
        meta_parts.append(meta_run)
        if include_diagnostics and diag_run is not None:
            diag_parts.append(diag_run)

    X = pd.concat(feature_parts, ignore_index=True)
    meta = pd.concat(meta_parts, ignore_index=True)
    diagnostics = (
        pd.concat(diag_parts, ignore_index=True)
        if include_diagnostics and diag_parts
        else None
    )

    # Strict V4 feature count and order assertions
    if X.shape[1] != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Feature count mismatch: got {X.shape[1]}, expected {EXPECTED_FEATURE_COUNT}."
        )
    if list(X.columns) != list(bundle.feature_columns):
        raise ValueError("Feature column order mismatch against cnc_features_v4.pkl.")

    return X, meta, warnings, diagnostics


def run_inference(
    df: pd.DataFrame,
    bundle: V4ModelBundle,
    include_diagnostics: bool = False,
) -> InferenceResult:
    """Execute full read-only V4 inference: validate -> extract -> predict."""
    X, meta, warnings, diagnostics = extract_features(
        df,
        bundle,
        include_diagnostics=include_diagnostics,
    )

    predictions = bundle.classifier.predict(X)
    proba_array = bundle.classifier.predict_proba(X)
    class_names = bundle.classes
    probabilities = pd.DataFrame(proba_array, columns=class_names)
    confidence = proba_array.max(axis=1)

    results_df = meta.copy()
    results_df["predicted_label"] = predictions
    results_df["confidence"] = confidence
    for cls in class_names:
        results_df[f"prob_{cls}"] = probabilities[cls].to_numpy()

    return InferenceResult(
        features=X,
        metadata=meta,
        predictions=predictions,
        probabilities=probabilities,
        confidence=confidence,
        results_df=results_df,
        warnings=warnings,
        diagnostics=diagnostics,
    )
