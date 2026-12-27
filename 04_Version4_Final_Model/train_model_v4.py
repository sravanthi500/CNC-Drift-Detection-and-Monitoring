
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import least_squares
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    confusion_matrix
)

print("==============================================")
print(" CNC DRIFT DETECTION - VERSION 4")
print(" PHYSICS-INFORMED RANDOM FOREST")
print("==============================================")

# ==================================================
# 1. LOAD DATA
# ==================================================

DATA_FILE = "cnc_multicondition_dataset.csv"

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        "Dataset not found. Generate the multi-condition dataset first."
    )

data = pd.read_csv(DATA_FILE)

train_raw = data[data["split"] == "train"].copy()
test_raw = data[data["split"] == "test"].copy()

if set(train_raw["profile_id"]) & set(test_raw["profile_id"]):
    raise ValueError("Train/test profile leakage detected!")

state_mapping = {
    "warm_up": 0,
    "rapid": 1,
    "cutting": 2
}

for frame in [train_raw, test_raw]:
    frame["state_code"] = frame["state"].map(state_mapping)

    if frame["state_code"].isna().any():
        raise ValueError("Unknown machine operating state.")

print("\nDataset loaded.")
print("Training profiles:", sorted(train_raw.profile_id.unique()))
print("Testing profiles:", sorted(test_raw.profile_id.unique()))

# ==================================================
# 2. BASELINE TRAINING / CALIBRATION SPLIT
# ==================================================

# Profiles 0-5: fit healthy baselines
# Profiles 6-7: independent healthy calibration
# Profiles 8-11: final unseen test

baseline_profiles = [0, 1, 2, 3, 4, 5]
calibration_profiles = [6, 7]

baseline_data = train_raw[
    train_raw["profile_id"].isin(baseline_profiles)
].copy()

calibration_data = train_raw[
    train_raw["profile_id"].isin(calibration_profiles)
].copy()

healthy_baseline = baseline_data[
    baseline_data["label"] == "Healthy"
].copy()

healthy_calibration = calibration_data[
    calibration_data["label"] == "Healthy"
].copy()

print("\nBaseline profiles:", baseline_profiles)
print("Calibration profiles:", calibration_profiles)

# ==================================================
# 3. PHYSICS-BASED THERMAL MODEL
# ==================================================

# Model:
# T[t] = T[t-1] + alpha * (
#   ambient + b1*RPM + b2*current^2 - T[t-1]
# )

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


def thermal_residuals(params):

    errors = []

    for run_id, run in healthy_baseline.groupby("run_id"):

        run = run.sort_values("t_sec")

        predicted = thermal_predict(params, run)

        errors.extend(
            (
                run["spindle_temp"].to_numpy() - predicted
            )[1:]
        )

    return np.asarray(errors)


thermal_fit = least_squares(
    thermal_residuals,
    x0=[0.02, 0.001, 0.2],
    bounds=(
        [0.001, 0.0001, 0.001],
        [0.2, 0.01, 2.0]
    )
)

thermal_params = thermal_fit.x

print("\nThermal dynamic model fitted.")
print("Alpha:", round(thermal_params[0], 6))
print("RPM coefficient:", round(thermal_params[1], 6))
print("Current coefficient:", round(thermal_params[2], 6))

# ==================================================
# 4. OPERATING-CONDITION BASELINES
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

baseline_models = {}

print("\nFitting sensor baselines...")

for name, columns in baseline_inputs.items():

    model = LinearRegression()

    model.fit(
        healthy_baseline[columns],
        healthy_baseline[target_columns[name]]
    )

    baseline_models[name] = model

    print(name, "baseline fitted.")

# ==================================================
# 5. RESIDUAL GENERATION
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
# 6. CALIBRATE RESIDUAL SCALES
# ==================================================

calibration_residuals = {
    "thermal": [],
    "mechanical": [],
    "vibration": [],
    "hf": [],
    "servo": [],
    "reversal": []
}

print("\nCalibrating residual scales on held-out healthy runs...")

for run_id, run in healthy_calibration.groupby("run_id"):

    residuals = calculate_residuals(run)

    for name, values in residuals.items():

        # Ignore first samples affected by initialization
        calibration_residuals[name].extend(
            values[30:]
        )

residual_scales = {}

for name, values in calibration_residuals.items():

    values = np.asarray(values)

    median = np.median(values)

    mad = np.median(np.abs(values - median))

    # Robust standard deviation estimate
    scale = 1.4826 * mad

    residual_scales[name] = max(scale, 1e-6)

    print(
        name,
        "calibration scale:",
        round(residual_scales[name], 6)
    )

# ==================================================
# 7. FEATURE EXTRACTION
# ==================================================

WINDOW = 30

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

    # Preserve target labels and metadata
    features["label"] = frame["label"].values
    features["profile_id"] = frame["profile_id"].values
    features["run_id"] = frame["run_id"].values
    features["split"] = frame["split"].values

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    return features


def process_runs(frame):

    results = []

    for run_id, run in frame.groupby("run_id", sort=False):

        results.append(extract_features(run))

    return pd.concat(results, ignore_index=True)


print("\nExtracting features...")

train_features = process_runs(train_raw)
test_features = process_runs(test_raw)

# ==================================================
# 8. PREPARE CLASSIFIER DATA
# ==================================================

metadata = [
    "label",
    "profile_id",
    "run_id",
    "split"
]

feature_columns = [
    column for column in train_features.columns
    if column not in metadata
]

X_train = train_features[feature_columns]
y_train = train_features["label"]

X_test = test_features[feature_columns]
y_test = test_features["label"]

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Feature count:", len(feature_columns))

# ==================================================
# 9. TRAIN RANDOM FOREST
# ==================================================

print("\nTraining Version 4 Random Forest...")

classifier = RandomForestClassifier(
    n_estimators=400,
    max_depth=18,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

classifier.fit(X_train, y_train)

print("Classifier training completed.")

# ==================================================
# 10. UNSEEN PROFILE EVALUATION
# ==================================================

predictions = classifier.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n==============================================")
print(" VERSION 4 FINAL UNSEEN PROFILE RESULTS")
print("==============================================")

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# ==================================================
# 11. CONFUSION MATRIX
# ==================================================

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    labels=classifier.classes_,
    xticks_rotation=45,
    cmap="Blues"
)

plt.title("CNC Version 4 - Unseen Profile Evaluation")
plt.tight_layout()

plt.savefig(
    "confusion_matrix_v4.png",
    dpi=300
)

plt.close()

# ==================================================
# 12. FALSE ALARM AND FAULT DETECTION ANALYSIS
# ==================================================

cm = confusion_matrix(
    y_test,
    predictions,
    labels=classifier.classes_
)

classes = list(classifier.classes_)

healthy_index = classes.index("Healthy")

healthy_total = np.sum(y_test == "Healthy")

healthy_correct = cm[healthy_index, healthy_index]

false_alarm_rate = (
    1 - healthy_correct / healthy_total
)

print("\nHEALTHY FALSE ALARM RATE:",
      round(false_alarm_rate * 100, 2), "%")

print("\nPER-CLASS RECALL:")

for i, name in enumerate(classes):

    total = cm[i].sum()

    recall = cm[i, i] / total if total else 0

    print(name, ":", round(recall * 100, 2), "%")

# ==================================================
# 13. SAVE TEST FEATURES AND PREDICTIONS
# ==================================================

test_features.to_csv(
    "test_features_v4.csv",
    index=False
)

results = test_features[
    ["profile_id", "run_id", "label"]
].copy()

results["predicted_label"] = predictions

results.to_csv(
    "predictions_v4.csv",
    index=False
)

# ==================================================
# 14. FEATURE IMPORTANCE
# ==================================================

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": classifier.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)

importance.to_csv(
    "feature_importance_v4.csv",
    index=False
)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

# ==================================================
# 15. SAVE COMPLETE MODEL PACKAGE
# ==================================================

joblib.dump(
    classifier,
    "cnc_fault_model_v4.pkl"
)

joblib.dump(
    baseline_models,
    "cnc_baseline_models_v4.pkl"
)

joblib.dump(
    thermal_params,
    "cnc_thermal_params_v4.pkl"
)

joblib.dump(
    residual_scales,
    "cnc_residual_scales_v4.pkl"
)

joblib.dump(
    feature_columns,
    "cnc_features_v4.pkl"
)

# ==================================================
# 16. FINAL SUMMARY
# ==================================================

print("\n==============================================")
print(" VERSION 4 TRAINING COMPLETED")
print("==============================================")

print("Unseen profile accuracy:", round(accuracy * 100, 2), "%")
print("Healthy false alarm rate:", round(false_alarm_rate * 100, 2), "%")

print("\nGenerated files:")

files = [
    "cnc_fault_model_v4.pkl",
    "cnc_baseline_models_v4.pkl",
    "cnc_thermal_params_v4.pkl",
    "cnc_residual_scales_v4.pkl",
    "cnc_features_v4.pkl",
    "confusion_matrix_v4.png",
    "predictions_v4.csv",
    "feature_importance_v4.csv",
    "test_features_v4.csv"
]

for filename in files:
    print(filename)

print("\nTraining and evaluation finished.")
print("==============================================")
