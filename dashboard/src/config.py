"""Read-only configuration, canonical paths, and V4 constants."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Canonical Read-Only Project Paths
# ---------------------------------------------------------------------------
DASHBOARD_DIR: Path = Path(__file__).resolve().parent.parent
PROJECT_ROOT: Path = DASHBOARD_DIR.parent

MODEL_DIR: Path = PROJECT_ROOT / "04_Version4_Final_Model"
DATA_DIR: Path = PROJECT_ROOT / "01_Data"
VALIDATION_DIR: Path = PROJECT_ROOT / "05_Validation_Results"
ERROR_ANALYSIS_DIR: Path = PROJECT_ROOT / "06_Error_Analysis"
DOCS_DIR: Path = PROJECT_ROOT / "07_Documentation"

# V4 model artifacts (canonical copy in 04_Version4_Final_Model/)
V4_MODEL_FILES: Dict[str, Path] = {
    "classifier": MODEL_DIR / "cnc_fault_model_v4.pkl",
    "baseline_models": MODEL_DIR / "cnc_baseline_models_v4.pkl",
    "thermal_params": MODEL_DIR / "cnc_thermal_params_v4.pkl",
    "residual_scales": MODEL_DIR / "cnc_residual_scales_v4.pkl",
    "feature_columns": MODEL_DIR / "cnc_features_v4.pkl",
}

# Verified SHA-256 digests captured during read-only inspection
EXPECTED_ARTIFACT_SHA256: Dict[str, str] = {
    "classifier": "BD9E1CD714D43BFC38445ABF217AE7DFBB72D670A2FCC026FEB3B34B4BE27AEB",
    "baseline_models": "00D06AB6638B582C83CEF690738FE5E08145BB03DDE4910D160A0294976C2C3D",
    "thermal_params": "8C0B45F28D02CDB615228343AE233F34DC30BB6182C1456D80DF509982EA93EE",
    "residual_scales": "5C80E6881E4FD9BE7ACD1DB121E2B497C0108CC8B0F65D73C4F51587A8BF4368",
    "feature_columns": "3FDD52D3A52A541C628FBED4CD1CB82130B122A9E6351B456087866604B5A60B",
}

# Raw datasets (read-only)
MULTICONDITION_DATASET_PATH: Path = DATA_DIR / "cnc_multicondition_dataset.csv"
STRESS_DATASET_PATH: Path = DATA_DIR / "cnc_stress_dataset_v4.csv"

# Precomputed validation & error analysis files (read-only)
VALIDATION_FILES: Dict[str, Path] = {
    "test_features": VALIDATION_DIR / "test_features_v4.csv",
    "test_predictions": VALIDATION_DIR / "predictions_v4.csv",
    "stress_features": VALIDATION_DIR / "stress_features_v4.csv",
    "stress_predictions": VALIDATION_DIR / "stress_predictions_v4.csv",
    "stress_summary": VALIDATION_DIR / "stress_summary_v4.csv",
    "stress_profile_results": VALIDATION_DIR / "stress_profile_results_v4.csv",
    "feature_importance": VALIDATION_DIR / "feature_importance_v4.csv",
    "delay_by_run": VALIDATION_DIR / "v4_detection_delay_by_run.csv",
    "delay_summary": VALIDATION_DIR / "v4_detection_delay_summary.csv",
}

ERROR_ANALYSIS_FILES: Dict[str, Path] = {
    "refined_onset": ERROR_ANALYSIS_DIR / "v4_refined_onset_results.csv",
    "healthy_false_alarm_timing": ERROR_ANALYSIS_DIR / "v4_healthy_false_alarm_timing.csv",
    "profile_class_errors": ERROR_ANALYSIS_DIR / "v4_profile_class_errors.csv",
    "run_error_summary": ERROR_ANALYSIS_DIR / "v4_run_error_summary.csv",
    "class_feature_comparison": ERROR_ANALYSIS_DIR / "v4_class_feature_comparison.csv",
}

# ---------------------------------------------------------------------------
# Exact V4 Pipeline Constants
# ---------------------------------------------------------------------------
WINDOW: int = 30
MIN_ROWS_PER_RUN: int = WINDOW + 1  # rolling(30) + diff() requires >= 31 rows
SUSTAINED_CONSECUTIVE_WINDOWS: int = 3
EXPECTED_FEATURE_COUNT: int = 22

STATE_MAPPING: Dict[str, int] = {
    "warm_up": 0,
    "rapid": 1,
    "cutting": 2,
}

BASELINE_INPUTS: Dict[str, List[str]] = {
    "mechanical": ["spindle_rpm", "feed_rate", "ambient_temp", "state_code"],
    "vibration": ["spindle_rpm", "feed_rate", "state_code"],
    "hf": ["spindle_rpm", "feed_rate", "state_code"],
    "servo": ["feed_rate", "state_code"],
}

TARGET_COLUMNS: Dict[str, str] = {
    "mechanical": "spindle_current",
    "vibration": "vib_rms",
    "hf": "vib_hf_ratio",
    "servo": "following_error",
}

# Normalized by residual_scales[name] before rolling aggregation.
# NOTE: "reversal" is intentionally excluded — raw reversal_spike is used.
NORMALIZED_RESIDUAL_CHANNELS: List[str] = [
    "thermal",
    "mechanical",
    "vibration",
    "hf",
    "servo",
]

REQUIRED_NUMERIC_COLUMNS: List[str] = [
    "t_sec",
    "spindle_rpm",
    "feed_rate",
    "ambient_temp",
    "spindle_temp",
    "spindle_current",
    "vib_rms",
    "vib_hf_ratio",
    "following_error",
    "reversal_spike",
]

REQUIRED_SENSOR_COLUMNS: List[str] = [
    "t_sec",
    "state",
    "spindle_rpm",
    "feed_rate",
    "ambient_temp",
    "spindle_temp",
    "spindle_current",
    "vib_rms",
    "vib_hf_ratio",
    "following_error",
    "reversal_spike",
]

OPTIONAL_METADATA_COLUMNS: List[str] = [
    "run_id",
    "profile_id",
    "split",
    "fault_type",
    "label",
]

CANONICAL_FEATURE_ORDER: List[str] = [
    "thermal_mean",
    "thermal_std",
    "thermal_slope",
    "thermal_abs_mean",
    "mechanical_mean",
    "mechanical_std",
    "mechanical_slope",
    "mechanical_abs_mean",
    "vibration_mean",
    "vibration_std",
    "vibration_slope",
    "vibration_abs_mean",
    "hf_mean",
    "hf_std",
    "hf_slope",
    "hf_abs_mean",
    "servo_mean",
    "servo_std",
    "servo_slope",
    "servo_abs_mean",
    "reversal_mean",
    "reversal_max",
]

# ---------------------------------------------------------------------------
# UI Display Labels & Industrial Color Palette
# ---------------------------------------------------------------------------
CLASS_ORDER: List[str] = ["Healthy", "Thermal", "Mechanical", "Servo"]
MODEL_CLASSES_SORTED: List[str] = ["Healthy", "Mechanical", "Servo", "Thermal"]

CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "Healthy": "Healthy",
    "Thermal": "Thermal Drift",
    "Mechanical": "Mechanical Drift",
    "Servo": "Servo Drift",
}

CLASS_COLORS: Dict[str, str] = {
    "Healthy": "#10B981",      # Emerald
    "Thermal": "#F59E0B",      # Amber
    "Mechanical": "#F97316",   # Orange
    "Servo": "#38BDF8",        # Cyan-Blue
}

STATE_COLORS: Dict[str, str] = {
    "warm_up": "rgba(148, 163, 184, 0.14)",
    "rapid": "rgba(56, 189, 248, 0.12)",
    "cutting": "rgba(16, 185, 129, 0.10)",
}

STATE_DISPLAY_NAMES: Dict[str, str] = {
    "warm_up": "Warm-Up",
    "rapid": "Rapid Traverse",
    "cutting": "Cutting",
}

ALERT_COLORS: Dict[str, str] = {
    "Healthy": "#10B981",
    "Transient Prediction": "#EAB308",
    "Sustained Predicted Alert": "#EF4444",
}

SENSOR_METADATA: Dict[str, Dict[str, str]] = {
    "spindle_temp": {"label": "Spindle Temperature", "unit": "°C", "channel": "thermal"},
    "ambient_temp": {"label": "Ambient Temperature", "unit": "°C", "channel": "thermal"},
    "spindle_current": {"label": "Spindle Current", "unit": "A", "channel": "mechanical"},
    "vib_rms": {"label": "Vibration RMS", "unit": "g", "channel": "vibration"},
    "vib_hf_ratio": {"label": "Vibration HF Ratio", "unit": "ratio", "channel": "hf"},
    "following_error": {"label": "Servo Following Error", "unit": "mm", "channel": "servo"},
    "reversal_spike": {"label": "Reversal Spike", "unit": "mm", "channel": "reversal"},
    "spindle_rpm": {"label": "Spindle Speed", "unit": "RPM", "channel": "operating"},
    "feed_rate": {"label": "Feed Rate", "unit": "mm/min", "channel": "operating"},
}

CHANNEL_DISPLAY_NAMES: Dict[str, str] = {
    "thermal": "Thermal (Spindle Temp)",
    "mechanical": "Mechanical (Spindle Current)",
    "vibration": "Vibration RMS",
    "hf": "High-Frequency Vibration Ratio",
    "servo": "Servo Following Error",
    "reversal": "Reversal Spike (Raw)",
}

VALID_CLASSES = set(MODEL_CLASSES_SORTED)

SYNTHETIC_DATA_NOTICE: str = (
    "All bundled datasets and validation metrics are generated from synthetic CNC "
    "simulations. Real CNC machine sensor validation has not yet been performed."
)
