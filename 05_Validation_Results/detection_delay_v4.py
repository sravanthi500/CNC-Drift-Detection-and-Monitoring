
import pandas as pd
import numpy as np

print("=" * 55)
print(" CNC VERSION 4 - FAULT DETECTION DELAY ANALYSIS")
print("=" * 55)

df = pd.read_csv("stress_features_v4.csv")

WINDOW = 30
SUSTAINED_WINDOWS = 3

results = []

for run_id, group in df.groupby("run_id", sort=False):

    group = group.reset_index(drop=True)

    fault_classes = [
        x for x in group["label"].unique()
        if x != "Healthy"
    ]

    # Skip completely healthy runs
    if not fault_classes:
        continue

    fault_class = fault_classes[0]

    # Approximate time represented by each feature window
    group["approx_time"] = (
        np.arange(len(group)) + WINDOW
    )

    fault_positions = np.where(
        group["label"].to_numpy() == fault_class
    )[0]

    if len(fault_positions) == 0:
        continue

    onset_index = int(fault_positions[0])
    onset_time = int(group.loc[onset_index, "approx_time"])

    predictions = group["predicted_label"].to_numpy()

    # False alarms before the actual fault onset
    pre_onset = group.iloc[:onset_index]

    false_alarms = int(
        (pre_onset["predicted_label"] != "Healthy").sum()
    )

    # Find first three consecutive correct fault predictions
    detection_index = None

    for i in range(onset_index,
                   len(group) - SUSTAINED_WINDOWS + 1):

        window_predictions = predictions[
            i:i + SUSTAINED_WINDOWS
        ]

        if np.all(window_predictions == fault_class):
            detection_index = i
            break

    if detection_index is not None:
        detection_time = int(
            group.loc[detection_index, "approx_time"]
        )
        delay = detection_time - onset_time
        detection_status = "Detected"
    else:
        detection_time = None
        delay = None
        detection_status = "Not detected"

    results.append({
        "profile_id": group["profile_id"].iloc[0],
        "run_id": run_id,
        "fault_class": fault_class,
        "onset_time_seconds": onset_time,
        "first_stable_detection_seconds": detection_time,
        "detection_delay_seconds": delay,
        "pre_onset_false_alarms": false_alarms,
        "status": detection_status
    })

result = pd.DataFrame(results)

print("\n1. RUN-WISE DETECTION DELAY")
print("-" * 45)
print(result.to_string(index=False))

result.to_csv(
    "v4_detection_delay_by_run.csv",
    index=False
)

print("\n2. FAULT-CLASS SUMMARY")
print("-" * 45)

summary = result.groupby("fault_class").agg(
    total_runs=("run_id", "count"),
    detected_runs=("detection_delay_seconds", "count"),
    mean_delay_seconds=("detection_delay_seconds", "mean"),
    median_delay_seconds=("detection_delay_seconds", "median"),
    maximum_delay_seconds=("detection_delay_seconds", "max"),
    pre_onset_false_alarms=("pre_onset_false_alarms", "sum")
).reset_index()

print(summary.to_string(index=False))

summary.to_csv(
    "v4_detection_delay_summary.csv",
    index=False
)

print("\n" + "=" * 55)
print(" DETECTION DELAY ANALYSIS COMPLETED")
print("=" * 55)

print("Generated files:")
print("1. v4_detection_delay_by_run.csv")
print("2. v4_detection_delay_summary.csv")

print("\nOriginal model was not modified or retrained.")
print("Detection delay uses three consecutive correct predictions.")
