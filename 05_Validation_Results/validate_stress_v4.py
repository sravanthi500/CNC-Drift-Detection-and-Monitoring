
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

print("==============================================")
print(" CNC VERSION 4 - INDEPENDENT STRESS VALIDATION")
print("==============================================")

# ==================================================
# 1. LOAD SAVED MODEL AND SUPPORTING FILES
# ==================================================

required_files = [
    "cnc_fault_model_v4.pkl",
    "cnc_baseline_models_v4.pkl",
    "cnc_thermal_params_v4.pkl",
    "cnc_residual_scales_v4.pkl",
    "cnc_features_v4.pkl",
    "cnc_stress_dataset_v4.csv"
]

for filename in required_files:
    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"Required file missing: {filename}"
        )

classifier = joblib.load("cnc_fault_model_v4.pkl")
baseline_models = joblib.load("cnc_baseline_models_v4.pkl")
thermal_params = joblib.load("cnc_thermal_params_v4.pkl")
residual_scales = joblib.load("cnc_residual_scales_v4.pkl")
feature_columns = joblib.load("cnc_features_v4.pkl")

print("\nSaved Version 4 model loaded successfully.")

# ==================================================
# 2. LOAD STRESS DATA
# ==================================================

data = pd.read_csv("cnc_stress_dataset_v4.csv")

state_mapping = {
    "warm_up": 0,
    "rapid": 1,
    "cutting": 2
}

data["state_code"] = data["state"].map(state_mapping)

if data["state_code"].isna().any():
    raise ValueError("Unknown machine operating state.")

if data["profile_id"].nunique() != 4:
    raise ValueError("Expected exactly four stress profiles.")

print("Stress dataset loaded:", data.shape)
print("Profiles:", sorted(data["profile_id"].unique()))

# ==================================================
# 3. VERSION 4 BASELINE CONFIGURATION
# ==================================================

baseline_inputs = {
    "mechanical": [
        "spindle_rpm",
        "feed_rate",
        "ambient_temp",
        "state_code"
    ],
    "vibration": [
        "spindle_rpm",
        "feed_rate",
        "state_code"
    ],
    "hf": [
        "spindle_rpm",
        "feed_rate",
        "state_code"
    ],
    "servo": [
        "feed_rate",
        "state_code"
    ]
}

target_columns = {
    "mechanical": "spindle_current",
    "vibration": "vib_rms",
    "hf": "vib_hf_ratio",
    "servo": "following_error"
}

WINDOW = 30

# ==================================================
# 4. THERMAL PHYSICS MODEL
# ==================================================

def thermal_predict(params, frame):

    alpha, b1, b2 = params

    ambient = frame["ambient_temp"].to_numpy()
    rpm = frame["spindle_rpm"].to_numpy()
    current = frame["spindle_current"].to_numpy()

    measured = frame["spindle_temp"].to_numpy()

    prediction = np.zeros(len(frame))
    prediction[0] = measured[0]

    for i in range(1, len(frame)):

        target_temperature = (
            ambient[i]
            + b1 * rpm[i]
            + b2 * current[i] ** 2
        )

        prediction[i] = (
            prediction[i-1]
            + alpha * (
                target_temperature - prediction[i-1]
            )
        )

    return prediction

# ==================================================
# 5. RESIDUAL CALCULATION
# ==================================================

def calculate_residuals(frame):

    frame = frame.sort_values("t_sec").copy()

    residuals = {}

    residuals["thermal"] = (
        frame["spindle_temp"].to_numpy()
        - thermal_predict(thermal_params, frame)
    )

    for name, columns in baseline_inputs.items():

        predicted = baseline_models[name].predict(
            frame[columns]
        )

        residuals[name] = (
            frame[target_columns[name]].to_numpy()
            - predicted
        )

    residuals["reversal"] = (
        frame["reversal_spike"].to_numpy()
    )

    return residuals

# ==================================================
# 6. VERSION 4 FEATURE EXTRACTION
# ==================================================

def extract_features(frame):

    frame = frame.sort_values("t_sec").copy()

    residuals = calculate_residuals(frame)

    features = pd.DataFrame(index=frame.index)

    for name in [
        "thermal",
        "mechanical",
        "vibration",
        "hf",
        "servo"
    ]:

        normalized = (
            residuals[name] / residual_scales[name]
        )

        series = pd.Series(
            normalized,
            index=frame.index
        )

        rolling = series.rolling(
            WINDOW,
            min_periods=WINDOW
        )

        features[name + "_mean"] = rolling.mean()
        features[name + "_std"] = rolling.std()
        features[name + "_slope"] = rolling.mean().diff()

        features[name + "_abs_mean"] = (
            series.abs().rolling(
                WINDOW,
                min_periods=WINDOW
            ).mean()
        )

    spike = pd.Series(
        residuals["reversal"],
        index=frame.index
    )

    features["reversal_mean"] = spike.rolling(
        WINDOW,
        min_periods=WINDOW
    ).mean()

    features["reversal_max"] = spike.rolling(
        WINDOW,
        min_periods=WINDOW
    ).max()

    features["label"] = frame["label"].values
    features["profile_id"] = frame["profile_id"].values
    features["run_id"] = frame["run_id"].values
    features["split"] = frame["split"].values

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    return features


# ==================================================
# 7. PROCESS EACH INDEPENDENT RUN
# ==================================================

print("\nExtracting stress-test features...")

processed_runs = []

for run_id, run in data.groupby("run_id", sort=False):

    result = extract_features(run)

    processed_runs.append(result)

stress_features = pd.concat(
    processed_runs,
    ignore_index=True
)

X_stress = stress_features[feature_columns]
y_stress = stress_features["label"]

print("\nStress feature shape:", X_stress.shape)
print("Expected feature count:", len(feature_columns))
print("Actual feature count:", X_stress.shape[1])

if X_stress.shape[1] != 22:
    raise ValueError("Feature count mismatch. Expected 22.")

if list(X_stress.columns) != list(feature_columns):
    raise ValueError("Feature order mismatch.")

# ==================================================
# 8. PREDICT USING SAVED MODEL
# ==================================================

print("\nPredicting stress-test samples...")

predictions = classifier.predict(X_stress)

accuracy = accuracy_score(
    y_stress,
    predictions
)

# ==================================================
# 9. CLASSIFICATION RESULTS
# ==================================================

print("\n==============================================")
print(" VERSION 4 STRESS TEST RESULTS")
print("==============================================")

print(
    "\nStress-test accuracy:",
    round(accuracy * 100, 2),
    "%"
)

print("\nClassification report:")

print(
    classification_report(
        y_stress,
        predictions,
        labels=classifier.classes_,
        zero_division=0
    )
)

# ==================================================
# 10. CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_stress,
    predictions,
    labels=classifier.classes_
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classifier.classes_
)

disp.plot(
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Version 4 - Independent Stress Test")
plt.tight_layout()

plt.savefig(
    "stress_confusion_matrix_v4.png",
    dpi=300
)

plt.close()

# ==================================================
# 11. HEALTHY FALSE ALARM RATE
# ==================================================

classes = list(classifier.classes_)

healthy_index = classes.index("Healthy")

healthy_total = np.sum(y_stress == "Healthy")

healthy_correct = cm[healthy_index, healthy_index]

healthy_false_alarms = healthy_total - healthy_correct

healthy_far = (
    healthy_false_alarms / healthy_total
    if healthy_total else 0
)

print("\nHEALTHY FALSE ALARM RATE:",
      round(healthy_far * 100, 3), "%")

# ==================================================
# 12. PER-CLASS RECALL
# ==================================================

print("\nPER-CLASS RECALL:")

for i, name in enumerate(classes):

    total = cm[i].sum()

    recall = cm[i, i] / total if total else 0

    print(name, ":", round(recall * 100, 2), "%")

# ==================================================
# 13. PROFILE-WISE PERFORMANCE
# ==================================================

print("\n==============================================")
print(" PROFILE-WISE STRESS PERFORMANCE")
print("==============================================")

profile_results = []

stress_features["predicted_label"] = predictions

for profile_id, group in stress_features.groupby("profile_id"):

    profile_accuracy = accuracy_score(
        group["label"],
        group["predicted_label"]
    )

    healthy_group = group[group["label"] == "Healthy"]

    healthy_profile_far = (
        np.mean(
            healthy_group["predicted_label"] != "Healthy"
        )
        if len(healthy_group) else 0
    )

    profile_results.append({
        "profile_id": profile_id,
        "accuracy_percent": round(profile_accuracy * 100, 2),
        "healthy_false_alarm_percent": round(
            healthy_profile_far * 100, 2
        )
    })

    print(
        f"Profile {profile_id} | "
        f"Accuracy: {profile_accuracy * 100:.2f}% | "
        f"Healthy FAR: {healthy_profile_far * 100:.2f}%"
    )

profile_results = pd.DataFrame(profile_results)

profile_results.to_csv(
    "stress_profile_results_v4.csv",
    index=False
)

# ==================================================
# 14. SAVE PREDICTIONS
# ==================================================

stress_features.to_csv(
    "stress_features_v4.csv",
    index=False
)

prediction_results = stress_features[
    ["profile_id", "run_id", "label"]
].copy()

prediction_results["predicted_label"] = predictions

prediction_results.to_csv(
    "stress_predictions_v4.csv",
    index=False
)

# ==================================================
# 15. SAVE SUMMARY
# ==================================================

summary = pd.DataFrame({
    "Metric": [
        "Stress Accuracy",
        "Healthy False Alarm Rate",
        "Total Evaluated Samples",
        "Number of Stress Profiles"
    ],
    "Value": [
        round(accuracy * 100, 3),
        round(healthy_far * 100, 3),
        len(y_stress),
        data["profile_id"].nunique()
    ]
})

summary.to_csv(
    "stress_summary_v4.csv",
    index=False
)

# ==================================================
# 16. FINAL OUTPUT
# ==================================================

print("\n==============================================")
print(" VERSION 4 STRESS TEST COMPLETED")
print("==============================================")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Healthy FAR:", round(healthy_far * 100, 3), "%")

print("\nGenerated files:")

print("1. stress_confusion_matrix_v4.png")
print("2. stress_predictions_v4.csv")
print("3. stress_features_v4.csv")
print("4. stress_profile_results_v4.csv")
print("5. stress_summary_v4.csv")

print("\nSaved Version 4 model was not retrained.")
print("==============================================")
