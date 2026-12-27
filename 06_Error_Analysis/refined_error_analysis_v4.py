
import pandas as pd
import numpy as np

print("=" * 55)
print(" CNC VERSION 4 - REFINED ERROR ANALYSIS")
print("=" * 55)

df = pd.read_csv("stress_features_v4.csv")

ONSET = 1200
WINDOW = 30

# Identify prediction errors
df["correct"] = df["label"] == df["predicted_label"]
df["error"] = ~df["correct"]

# Estimate the window position within each run
df["window_order"] = df.groupby("run_id").cumcount()
df["approx_time"] = df["window_order"] + WINDOW

# ------------------------------------------------
# 1. Fault onset analysis: fault runs ONLY
# ------------------------------------------------

faults = df[df["label"] != "Healthy"].copy()

faults["onset_region"] = np.select(
    [
        faults["approx_time"] < ONSET - 60,
        faults["approx_time"].between(ONSET - 60, ONSET + 60),
        faults["approx_time"] > ONSET + 60
    ],
    [
        "Before onset",
        "Near onset",
        "After onset"
    ],
    default="Unknown"
)

print("\n1. FAULT-ONLY ONSET ANALYSIS")
print("-" * 45)

onset = faults.groupby(
    ["label", "onset_region"]
).agg(
    samples=("correct", "size"),
    errors=("error", "sum"),
    accuracy=("correct", "mean")
).reset_index()

onset["accuracy"] *= 100
print(onset.to_string(index=False))
onset.to_csv("v4_refined_onset_results.csv", index=False)

# ------------------------------------------------
# 2. Healthy false alarms over run position
# ------------------------------------------------

healthy = df[df["label"] == "Healthy"].copy()

healthy["run_region"] = pd.cut(
    healthy["approx_time"],
    bins=[0, 600, 1200, 1800, 2400],
    labels=["0-600s", "600-1200s", "1200-1800s", "1800-2400s"],
    include_lowest=True
)

print("\n2. HEALTHY FALSE ALARMS BY RUN POSITION")
print("-" * 45)

healthy_results = healthy.groupby(
    "run_region", observed=False
).agg(
    samples=("correct", "size"),
    false_alarms=("error", "sum"),
    accuracy=("correct", "mean")
).reset_index()

healthy_results["false_alarm_rate"] = (
    100 * healthy_results["false_alarms"] /
    healthy_results["samples"]
)

print(healthy_results.to_string(index=False))
healthy_results.to_csv("v4_healthy_false_alarm_timing.csv", index=False)

# ------------------------------------------------
# 3. Errors by profile and actual class
# ------------------------------------------------

print("\n3. PROFILE AND CLASS ERROR ANALYSIS")
print("-" * 45)

profile_class = df.groupby(
    ["profile_id", "label"]
).agg(
    samples=("correct", "size"),
    errors=("error", "sum"),
    accuracy=("correct", "mean")
).reset_index()

profile_class["accuracy"] *= 100

print(profile_class.to_string(index=False))
profile_class.to_csv("v4_profile_class_errors.csv", index=False)

# ------------------------------------------------
# 4. Individual run error summary
# ------------------------------------------------

print("\n4. RUN-WISE ERROR SUMMARY")
print("-" * 45)

run_results = df.groupby(
    ["profile_id", "run_id", "label"]
).agg(
    samples=("correct", "size"),
    errors=("error", "sum"),
    accuracy=("correct", "mean")
).reset_index()

run_results["accuracy"] *= 100

print(
    run_results[run_results["errors"] > 0]
    .to_string(index=False)
)

run_results.to_csv("v4_run_error_summary.csv", index=False)

# ------------------------------------------------
# 5. Feature comparison within each actual class
# ------------------------------------------------

print("\n5. CLASS-CONDITIONED FEATURE COMPARISON")
print("-" * 45)

features = [
    c for c in df.columns
    if c.endswith("_mean")
    or c.endswith("_std")
    or c.endswith("_slope")
    or c.endswith("_abs_mean")
    or c.endswith("_max")
]

comparisons = []

for label in df["label"].unique():
    subset = df[df["label"] == label]

    if subset["error"].sum() == 0:
        continue

    for feature in features:
        correct_values = subset.loc[~subset["error"], feature]
        error_values = subset.loc[subset["error"], feature]

        comparisons.append({
            "class": label,
            "feature": feature,
            "correct_median": correct_values.median(),
            "error_median": error_values.median(),
            "correct_mean": correct_values.mean(),
            "error_mean": error_values.mean(),
            "error_samples": len(error_values)
        })

comparison = pd.DataFrame(comparisons)

if not comparison.empty:
    comparison["median_difference"] = (
        comparison["error_median"] -
        comparison["correct_median"]
    ).abs()

    comparison = comparison.sort_values(
        ["class", "median_difference"],
        ascending=[True, False]
    )

    print(comparison.to_string(index=False))

comparison.to_csv("v4_class_feature_comparison.csv", index=False)

# ------------------------------------------------
# 6. Final summary
# ------------------------------------------------

print("\n" + "=" * 55)
print(" REFINED ERROR ANALYSIS COMPLETED")
print("=" * 55)

print("Generated files:")
print("1. v4_refined_onset_results.csv")
print("2. v4_healthy_false_alarm_timing.csv")
print("3. v4_profile_class_errors.csv")
print("4. v4_run_error_summary.csv")
print("5. v4_class_feature_comparison.csv")

print("\nOriginal model and predictions remain unchanged.")
