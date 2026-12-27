"""Read-only parity and unit verification suite for Random Forest V4 dashboard.

Verifies:
  1. SHA-256 integrity of all 5 V4 artifacts before and after testing.
  2. Unseen-test feature parity (37,920 x 22) & exact predictions (37,920 / 37,920)
     against 05_Validation_Results/test_features_v4.csv and predictions_v4.csv.
  3. Independent stress feature parity (37,920 x 22) & exact predictions (37,920 / 37,920)
     against 05_Validation_Results/stress_features_v4.csv and stress_predictions_v4.csv.
  4. Detection-delay parity against 05_Validation_Results/v4_detection_delay_by_run.csv
     and v4_detection_delay_summary.csv.
  5. Label-free vs. labelled inference equivalence (zero label leakage).
  6. Unlabelled sustained-alert logic (3 consecutive same fault class rule).
  7. Strict input schema validation & multi-run isolation edge cases.

Does NOT modify, write, or overwrite any project file or model artifact.

Usage (after approval):
    python dashboard/tests/verify_v4_parity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running directly as a standalone script
DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from src.alerts import (  # noqa: E402
    compute_detection_delay_v4,
    compute_sustained_predicted_alerts,
    has_valid_ground_truth_labels,
    summarize_predicted_alerts,
)
from src.config import (  # noqa: E402
    EXPECTED_FEATURE_COUNT,
    MIN_ROWS_PER_RUN,
    MULTICONDITION_DATASET_PATH,
    STRESS_DATASET_PATH,
    VALIDATION_FILES,
)
from src.v4_inference import (  # noqa: E402
    InputValidationError,
    load_v4_bundle,
    run_inference,
    verify_artifact_integrity,
)

# Strict tolerance appropriate to IEEE-754 float64 CSV serialization
FEATURE_RTOL = 1e-12
FEATURE_ATOL = 1e-12


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check_artifact_hashes(stage: str) -> dict:
    df = verify_artifact_integrity()
    print(f"\n[Integrity Check - {stage}]")
    for _, row in df.iterrows():
        status = "OK" if row["integrity_ok"] else "MISMATCH"
        print(f"  {row['filename']:32s} {status}  sha256={row['actual_sha256']}")
        _assert(bool(row["exists"]), f"Missing artifact: {row['path']}")
        _assert(bool(row["integrity_ok"]), f"SHA-256 mismatch for {row['filename']}")
    return dict(zip(df["artifact"], df["actual_sha256"]))


def check_dataset_parity(
    name: str,
    raw_df: pd.DataFrame,
    ref_features_path: Path,
    ref_preds_path: Path,
    bundle,
) -> pd.DataFrame:
    print(f"\n[Parity Check - {name}]")
    result = run_inference(raw_df, bundle, include_diagnostics=False)

    ref_feat_full = pd.read_csv(ref_features_path)
    ref_preds = pd.read_csv(ref_preds_path)

    feature_cols = bundle.feature_columns
    X_actual = result.features
    X_ref = ref_feat_full[feature_cols]

    # 1. Exact shape & column order
    _assert(X_actual.shape == (37920, EXPECTED_FEATURE_COUNT), f"{name}: unexpected shape {X_actual.shape}")
    _assert(X_ref.shape == (37920, EXPECTED_FEATURE_COUNT), f"{name}: reference shape {X_ref.shape}")
    _assert(
        list(X_actual.columns) == list(feature_cols),
        f"{name}: feature column order mismatch vs cnc_features_v4.pkl",
    )
    _assert(
        list(ref_feat_full.columns[:EXPECTED_FEATURE_COUNT]) == list(feature_cols),
        f"{name}: reference CSV column order mismatch vs cnc_features_v4.pkl",
    )

    # 2. Exact metadata alignment
    for meta_col in ["profile_id", "run_id", "label"]:
        actual_vals = result.metadata[meta_col].to_numpy()
        ref_vals = ref_preds[meta_col].to_numpy()
        _assert(
            np.array_equal(actual_vals, ref_vals),
            f"{name}: metadata mismatch in column '{meta_col}'",
        )

    # 3. Strict numerical feature parity with per-feature max abs diff report
    overall_max_abs = 0.0
    failed_features = []
    print(f"  Feature tolerance: rtol={FEATURE_RTOL:.0e}, atol={FEATURE_ATOL:.0e}")
    for col in feature_cols:
        a = X_actual[col].to_numpy(dtype=np.float64)
        b = X_ref[col].to_numpy(dtype=np.float64)
        diff = np.abs(a - b)
        max_abs = float(np.max(diff))
        overall_max_abs = max(overall_max_abs, max_abs)
        is_close = bool(np.allclose(a, b, rtol=FEATURE_RTOL, atol=FEATURE_ATOL))
        status = "PASS" if is_close else "FAIL"
        print(f"    {col:22s} max_abs_diff={max_abs:.3e}  [{status}]")
        if not is_close:
            failed_features.append((col, max_abs))

    print(f"  Overall max_abs_diff across 22 features: {overall_max_abs:.3e}")
    _assert(
        not failed_features,
        f"{name}: feature parity exceeded tolerance for: {failed_features}",
    )

    # 4. Exact prediction label agreement (37,920 / 37,920)
    pred_actual = result.predictions.astype(str)
    pred_ref = ref_preds["predicted_label"].to_numpy(dtype=str)
    matches = int(np.sum(pred_actual == pred_ref))
    mismatches = int(len(pred_ref) - matches)
    print(f"  Prediction label exact match: {matches:,} / {len(pred_ref):,} (mismatches={mismatches})")
    _assert(
        mismatches == 0,
        f"{name}: {mismatches} prediction mismatch(es) found (expected 0)",
    )

    return result.results_df


def check_detection_delay_parity(stress_results_df: pd.DataFrame) -> None:
    print("\n[Detection Delay Parity Check]")
    run_df, summary_df = compute_detection_delay_v4(stress_results_df)
    ref_run = pd.read_csv(VALIDATION_FILES["delay_by_run"])
    ref_summary = pd.read_csv(VALIDATION_FILES["delay_summary"])

    _assert(len(run_df) == len(ref_run), f"Delay run count mismatch: {len(run_df)} vs {len(ref_run)}")
    for col in [
        "profile_id",
        "run_id",
        "fault_class",
        "onset_time_seconds",
        "first_stable_detection_seconds",
        "detection_delay_seconds",
        "pre_onset_false_alarms",
        "status",
    ]:
        _assert(
            np.array_equal(run_df[col].to_numpy(), ref_run[col].to_numpy()),
            f"Detection delay run-table mismatch in column '{col}'",
        )

    _assert(len(summary_df) == len(ref_summary), "Delay summary row count mismatch")
    for col in [
        "fault_class",
        "total_runs",
        "detected_runs",
        "pre_onset_false_alarms",
    ]:
        _assert(
            np.array_equal(summary_df[col].to_numpy(), ref_summary[col].to_numpy()),
            f"Detection delay summary mismatch in column '{col}'",
        )
    for col in ["mean_delay_seconds", "median_delay_seconds", "maximum_delay_seconds"]:
        _assert(
            np.allclose(
                summary_df[col].to_numpy(dtype=float),
                ref_summary[col].to_numpy(dtype=float),
                rtol=1e-12,
                atol=1e-12,
            ),
            f"Detection delay summary float mismatch in column '{col}'",
        )
    print(f"  Run-wise detection delay: {len(run_df)} / {len(ref_run)} exact match [PASS]")
    print(f"  Class summary detection delay: {len(summary_df)} / {len(ref_summary)} exact match [PASS]")


def check_label_free_equivalence(raw_stress_df: pd.DataFrame, bundle) -> None:
    print("\n[Label-Free Inference Equivalence Check]")
    slice_labelled = raw_stress_df[raw_stress_df["profile_id"] == 100].copy()
    strip_cols = [c for c in ["label", "fault_type", "split", "profile_id"] if c in slice_labelled.columns]
    slice_unlabelled = slice_labelled.drop(columns=strip_cols)

    res_lab = run_inference(slice_labelled, bundle)
    res_unlab = run_inference(slice_unlabelled, bundle)

    _assert(
        not has_valid_ground_truth_labels(res_unlab.results_df),
        "Unlabelled result must not report valid ground-truth labels",
    )
    _assert(
        np.array_equal(res_lab.features.to_numpy(), res_unlab.features.to_numpy()),
        "Features differed when label/metadata columns were stripped",
    )
    _assert(
        np.array_equal(res_lab.predictions, res_unlab.predictions),
        "Predictions differed when label/metadata columns were stripped",
    )
    _assert(
        np.array_equal(res_lab.probabilities.to_numpy(), res_unlab.probabilities.to_numpy()),
        "Probabilities differed when label/metadata columns were stripped",
    )
    print("  Stripped label/fault_type/split/profile_id: identical features, predictions & probabilities [PASS]")


def check_alert_logic_unit_tests() -> None:
    print("\n[Unlabelled Alert Logic Unit Tests]")
    preds = [
        "Healthy",
        "Thermal",          # 1 -> Transient
        "Thermal",          # 2 -> Transient
        "Healthy",          # resets
        "Thermal",          # 1 -> Transient
        "Mechanical",       # class change -> resets to 1 (Transient)
        "Mechanical",       # 2 -> Transient
        "Mechanical",       # 3 -> Sustained Predicted Alert
        "Mechanical",       # 4 -> Sustained Predicted Alert
        "Servo",            # class change -> resets to 1 (Transient)
        "Servo",            # 2 -> Transient
        "Servo",            # 3 -> Sustained Predicted Alert
        "Healthy",          # resets
    ]
    df = pd.DataFrame(
        {
            "run_id": ["unit_run"] * len(preds),
            "t_sec": list(range(30, 30 + len(preds))),
            "predicted_label": preds,
        }
    )
    alert_df = compute_sustained_predicted_alerts(df, consecutive_required=3)
    expected_status = [
        "Healthy",
        "Transient Prediction",
        "Transient Prediction",
        "Healthy",
        "Transient Prediction",
        "Transient Prediction",
        "Transient Prediction",
        "Sustained Predicted Alert",
        "Sustained Predicted Alert",
        "Transient Prediction",
        "Transient Prediction",
        "Sustained Predicted Alert",
        "Healthy",
    ]
    _assert(
        list(alert_df["alert_status"]) == expected_status,
        f"Alert status mismatch:\n  got:      {list(alert_df['alert_status'])}\n  expected: {expected_status}",
    )
    summary, events = summarize_predicted_alerts(alert_df, consecutive_required=3)
    _assert(len(events) == 2, f"Expected 2 sustained episodes, got {len(events)}")
    _assert(list(events["predicted_fault_class"]) == ["Mechanical", "Servo"], "Episode classes mismatch")
    _assert(int(summary["first_sustained_alert_t_sec"].iloc[0]) == 37, "First sustained alert timestamp mismatch")

    # Verify calling detection_delay on unlabelled data raises ValueError
    raised = False
    try:
        compute_detection_delay_v4(alert_df)
    except ValueError:
        raised = True
    _assert(raised, "compute_detection_delay_v4 must reject unlabelled DataFrames")
    print("  1-window, 2-window, 3-window, class-switch reset, Healthy reset & unlabelled guard [PASS]")


def check_validation_edge_cases(raw_stress_df: pd.DataFrame, bundle) -> None:
    print("\n[Schema Validation & Edge-Case Tests]")
    base_run = raw_stress_df[raw_stress_df["run_id"] == "stress_profile_0_healthy"].copy()

    # 1. Missing required column
    try:
        run_inference(base_run.drop(columns=["spindle_temp"]), bundle)
        raise AssertionError("Expected InputValidationError for missing column")
    except InputValidationError:
        pass

    # 2. Unknown state
    bad_state = base_run.iloc[:40].copy()
    bad_state.loc[bad_state.index[5], "state"] = "idle_unknown"
    try:
        run_inference(bad_state, bundle)
        raise AssertionError("Expected InputValidationError for unknown state")
    except InputValidationError:
        pass

    # 3. Too few rows (< 31)
    try:
        run_inference(base_run.iloc[: MIN_ROWS_PER_RUN - 1].copy(), bundle)
        raise AssertionError("Expected InputValidationError for < 31 rows")
    except InputValidationError:
        pass

    # 4. Unsorted timestamps yield identical features & predictions
    shuffled = base_run.sample(frac=1.0, random_state=7).copy()
    res_orig = run_inference(base_run, bundle)
    res_shuf = run_inference(shuffled, bundle)
    _assert(
        np.allclose(res_orig.features.to_numpy(), res_shuf.features.to_numpy(), rtol=1e-12, atol=1e-12),
        "Shuffled timestamps produced different features after sorting",
    )
    _assert(
        np.array_equal(res_orig.predictions, res_shuf.predictions),
        "Shuffled timestamps produced different predictions after sorting",
    )

    # 5. Missing run_id emits warning on single run without error
    no_run_id = base_run.drop(columns=["run_id"])
    res_no_id = run_inference(no_run_id, bundle)
    _assert(len(res_no_id.warnings) >= 1, "Expected warning when run_id column is omitted")

    print("  Missing col, unknown state, <31 rows, unsorted t_sec & missing run_id warning [PASS]")


def main() -> int:
    print("=" * 68)
    print(" CNC RANDOM FOREST V4 — READ-ONLY PARITY VERIFICATION SUITE")
    print("=" * 68)

    hashes_before = check_artifact_hashes("BEFORE")
    bundle = load_v4_bundle()
    print(f"\nLoaded V4 bundle. Classes: {bundle.classes} | Features: {len(bundle.feature_columns)}")

    multi_df = pd.read_csv(MULTICONDITION_DATASET_PATH)
    test_raw = multi_df[multi_df["split"] == "test"].copy()
    stress_raw = pd.read_csv(STRESS_DATASET_PATH)

    check_dataset_parity(
        "Unseen Test (Profiles 8-11)",
        test_raw,
        VALIDATION_FILES["test_features"],
        VALIDATION_FILES["test_predictions"],
        bundle,
    )

    stress_results_df = check_dataset_parity(
        "Independent Stress (Profiles 100-103)",
        stress_raw,
        VALIDATION_FILES["stress_features"],
        VALIDATION_FILES["stress_predictions"],
        bundle,
    )

    check_detection_delay_parity(stress_results_df)
    check_label_free_equivalence(stress_raw, bundle)
    check_alert_logic_unit_tests()
    check_validation_edge_cases(stress_raw, bundle)

    hashes_after = check_artifact_hashes("AFTER")
    _assert(hashes_before == hashes_after, "Artifact SHA-256 changed during verification!")

    print("\n" + "=" * 68)
    print(" ALL READ-ONLY V4 PARITY & UNIT CHECKS PASSED")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
