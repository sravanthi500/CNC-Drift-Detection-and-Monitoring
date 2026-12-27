
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

print("=" * 55)
print(" CNC VERSION 4 - STRESS TEST ERROR ANALYSIS")
print("=" * 55)

FILE = "stress_features_v4.csv"
ONSET = 1200
WINDOW = 30

if not os.path.exists(FILE):
    raise FileNotFoundError(f"{FILE} not found.")

df = pd.read_csv(FILE)

required = [
    "label", "predicted_label", "profile_id", "run_id",
    "thermal_mean", "mechanical_mean", "vibration_mean",
    "hf_mean", "servo_mean", "reversal_mean", "reversal_max"
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

# --------------------------------------------------
# 1. Overall classification errors
# --------------------------------------------------

df["correct"] = df["label"] == df["predicted_label"]
errors = df[~df["correct"]].copy()

print("\n1. OVERALL ERROR SUMMARY")
print("-" * 40)
print("Total samples:", len(df))
print("Correct predictions:", int(df["correct"].sum()))
print("Incorrect predictions:", len(errors))
print("Accuracy:", round(df["correct"].mean() * 100, 3), "%")

print("\nClassification report:")
print(classification_report(
    df["label"],
    df["predicted_label"],
    zero_division=0
))

# --------------------------------------------------
# 2. Misclassification details
# --------------------------------------------------

print("\n2. MISCLASSIFICATION BREAKDOWN")
print("-" * 40)

if len(errors):
    print(pd.crosstab(
        errors["label"],
        errors["predicted_label"]
    ))

    errors.to_csv("v4_misclassified_samples.csv", index=False)
    print("\nSaved: v4_misclassified_samples.csv")
else:
    print("No misclassified samples found.")

# --------------------------------------------------
# 3. Profile-wise performance
# --------------------------------------------------

print("\n3. PROFILE-WISE ERROR ANALYSIS")
print("-" * 40)

profile_results = df.groupby("profile_id").agg(
    total_samples=("correct", "size"),
    correct_samples=("correct", "sum"),
    accuracy=("correct", "mean")
).reset_index()

profile_results["errors"] = (
    profile_results["total_samples"] -
    profile_results["correct_samples"]
)
profile_results["accuracy"] *= 100

print(profile_results.to_string(index=False))
profile_results.to_csv("v4_profile_error_analysis.csv", index=False)

# --------------------------------------------------
# 4. Error distribution by actual class
# --------------------------------------------------

print("\n4. CLASS-WISE ERROR COUNTS")
print("-" * 40)

class_errors = errors.groupby("label").size()
print(class_errors.to_string())

# --------------------------------------------------
# 5. Approximate position within each run
# --------------------------------------------------

# Each run has 2400 original samples.
# Features are extracted using a rolling 30-sample window.
# This is an approximate window position, not an exact timestamp.

df["window_order"] = df.groupby("run_id").cumcount()
df["approx_window_end"] = df["window_order"] + WINDOW

df["onset_region"] = np.select(
    [
        df["approx_window_end"] < ONSET - 60,
        df["approx_window_end"].between(ONSET - 60, ONSET + 60),
        df["approx_window_end"] > ONSET + 60
    ],
    [
        "Before onset",
        "Near onset (+/- 60s)",
        "After onset"
    ],
    default="Unknown"
)

print("\n5. ERROR DISTRIBUTION AROUND FAULT ONSET")
print("-" * 40)

onset_results = df.groupby("onset_region").agg(
    samples=("correct", "size"),
    errors=("correct", lambda x: int((~x).sum())),
    accuracy=("correct", "mean")
).reset_index()

onset_results["accuracy"] *= 100
print(onset_results.to_string(index=False))

onset_results.to_csv("v4_onset_error_analysis.csv", index=False)

# --------------------------------------------------
# 6. Feature values in correct vs incorrect predictions
# --------------------------------------------------

feature_columns = [
    c for c in df.columns
    if c.endswith("_mean") or
       c.endswith("_std") or
       c.endswith("_slope") or
       c.endswith("_abs_mean") or
       c.endswith("_max")
]

print("\n6. FEATURE COMPARISON")
print("-" * 40)

if len(errors):
    comparison = df.groupby("correct")[feature_columns].mean().T
    comparison.columns = ["Incorrect", "Correct"]
    comparison["absolute_difference"] = (
        comparison["Incorrect"] - comparison["Correct"]
    ).abs()

    comparison = comparison.sort_values(
        "absolute_difference", ascending=False
    )

    print(comparison.to_string())
    comparison.to_csv("v4_error_feature_comparison.csv")

# --------------------------------------------------
# 7. Reversal feature investigation
# --------------------------------------------------

print("\n7. REVERSAL FEATURE INVESTIGATION")
print("-" * 40)

print(
    df.groupby("label")[["reversal_mean", "reversal_max"]]
    .agg(["mean", "std", "min", "max"])
    .to_string()
)

print("\nReversal feature values among misclassified samples:")
if len(errors):
    print(errors[
        ["label", "predicted_label", "profile_id",
         "reversal_mean", "reversal_max"]
    ].to_string(index=False))
else:
    print("No misclassified samples.")

# --------------------------------------------------
# 8. Confusion matrix
# --------------------------------------------------

classes = ["Healthy", "Mechanical", "Servo", "Thermal"]

cm = confusion_matrix(
    df["label"],
    df["predicted_label"],
    labels=classes
)

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(cm, cmap="Blues")

ax.set_xticks(range(len(classes)))
ax.set_yticks(range(len(classes)))
ax.set_xticklabels(classes, rotation=20)
ax.set_yticklabels(classes)

ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")
ax.set_title("Version 4 - Stress Test Confusion Matrix")

for i in range(len(classes)):
    for j in range(len(classes)):
        ax.text(j, i, str(cm[i, j]),
                ha="center", va="center")

fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("v4_error_analysis_confusion_matrix.png", dpi=300)
plt.close()

# --------------------------------------------------
# 9. Save complete analysis
# --------------------------------------------------

print("\n" + "=" * 55)
print(" ERROR ANALYSIS COMPLETED")
print("=" * 55)

print("Generated files:")
print("1. v4_misclassified_samples.csv")
print("2. v4_profile_error_analysis.csv")
print("3. v4_onset_error_analysis.csv")
print("4. v4_error_feature_comparison.csv")
print("5. v4_error_analysis_confusion_matrix.png")
print("\nOriginal model and predictions were not modified.")
