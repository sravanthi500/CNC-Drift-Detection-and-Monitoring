
import numpy as np
import pandas as pd

print("==========================================")
print(" CNC VERSION 3 - MULTI-CONDITION DATA")
print("==========================================")

rng = np.random.default_rng(2026)

# Dataset configuration
N = 2400
FAULT_ONSET = 1200

# Each profile represents a different machine operating condition:
# (cutting RPM, rapid RPM, cutting feed, rapid feed, ambient temperature)

profiles = [
    (1000, 1800, 250, 700, 20),
    (1200, 2200, 300, 800, 22),
    (1400, 2400, 350, 900, 24),
    (1600, 2600, 400, 950, 26),
    (1800, 2800, 500, 1100, 28),
    (2000, 3000, 550, 1200, 30),
    (2200, 2900, 600, 1150, 32),
    (1500, 2500, 450, 1000, 25),
    (1100, 2100, 280, 750, 21),
    (1700, 2700, 480, 1050, 29),
    (2100, 3000, 580, 1180, 34),
    (1900, 2850, 520, 1120, 35)
]

# Profiles 0-7: training
# Profiles 8-11: completely held-out testing
records = []

fault_types = [
    "Healthy",
    "Thermal",
    "Mechanical",
    "Servo"
]

for profile_id, profile in enumerate(profiles):

    cut_rpm, rapid_rpm, cut_feed, rapid_feed, ambient_base = profile

    split = "train" if profile_id < 8 else "test"

    print(
        f"\nGenerating profile {profile_id + 1}/12",
        f"| Split: {split}"
    )

    t = np.arange(N)

    # Machine operating states
    state = np.array([
        "warm_up" if i < 200 else
        "rapid" if (i // 300) % 3 == 0 else
        "cutting"
        for i in t
    ])

    rpm = np.where(
        state == "cutting",
        cut_rpm,
        np.where(state == "rapid", rapid_rpm, 800)
    )

    feed = np.where(
        state == "cutting",
        cut_feed,
        np.where(state == "rapid", rapid_feed, 0)
    )

    ambient = (
        ambient_base
        + rng.normal(0, 0.25, N)
    )

    # Normal spindle current model
    current = np.where(
        state == "cutting",
        1.0 + 0.001 * rpm + 0.001 * feed,
        np.where(
            state == "rapid",
            0.8 + 0.00045 * rpm + 0.0002 * feed,
            1.0
        )
    )

    current += rng.normal(0, 0.12, N)

    # Normal temperature dynamics
    temperature = np.zeros(N)
    temperature[0] = ambient_base

    for i in range(1, N):

        heat_target = (
            ambient[i]
            + 0.0018 * rpm[i]
            + 0.28 * current[i]**2
        )

        temperature[i] = temperature[i-1] + 0.02 * (
            heat_target - temperature[i-1]
        )

    temperature += rng.normal(0, 0.08, N)

    # Normal vibration depends on operating conditions
    vibration = (
        0.25
        + 0.00012 * rpm
        + 0.00015 * feed
        + rng.normal(0, 0.035, N)
    )

    hf_ratio = (
        0.12
        + 0.00002 * rpm
        + 0.000025 * feed
        + rng.normal(0, 0.012, N)
    )

    # Normal servo following error
    following_error = (
        0.04
        + 0.00004 * feed
        + rng.normal(0, 0.015, N)
    )

    reversal_spike = np.zeros(N)

    # Create four runs for every operating profile
    for fault in fault_types:

        temp_run = temperature.copy()
        current_run = current.copy()
        vibration_run = vibration.copy()
        hf_run = hf_ratio.copy()
        servo_run = following_error.copy()
        spike_run = reversal_spike.copy()

        # Apply faults after the onset
        ramp = np.linspace(0, 1, N - FAULT_ONSET)

        if fault == "Thermal":

            temp_run[FAULT_ONSET:] += 8 * ramp

        elif fault == "Mechanical":

            current_run[FAULT_ONSET:] += 1.5 * ramp
            vibration_run[FAULT_ONSET:] += 0.7 * ramp
            hf_run[FAULT_ONSET:] += 0.25 * ramp

        elif fault == "Servo":

            servo_run[FAULT_ONSET:] += 0.8 * ramp
            spike_run[FAULT_ONSET::60] = 0.8

        labels = np.where(
            t < FAULT_ONSET,
            "Healthy",
            fault
        )

        run_id = f"profile_{profile_id}_{fault.lower()}"

        df = pd.DataFrame({
            "run_id": run_id,
            "profile_id": profile_id,
            "split": split,
            "fault_type": fault,
            "t_sec": t,
            "state": state,
            "spindle_rpm": rpm,
            "feed_rate": feed,
            "ambient_temp": ambient,
            "spindle_temp": temp_run,
            "spindle_current": current_run,
            "vib_rms": vibration_run,
            "vib_hf_ratio": hf_run,
            "following_error": servo_run,
            "reversal_spike": spike_run,
            "label": labels
        })

        records.append(df)

# Combine all runs
dataset = pd.concat(records, ignore_index=True)

# Save complete dataset
output_file = "cnc_multicondition_dataset.csv"

dataset.to_csv(output_file, index=False)

print("\n==========================================")
print(" DATA GENERATION COMPLETED")
print("==========================================")

print("Total rows:", len(dataset))
print("Total profiles:", dataset["profile_id"].nunique())
print("Total runs:", dataset["run_id"].nunique())

print("\nTraining profiles:")
print(sorted(dataset[dataset["split"] == "train"]["profile_id"].unique()))

print("\nTesting profiles:")
print(sorted(dataset[dataset["split"] == "test"]["profile_id"].unique()))

print("\nClass distribution:")
print(dataset["label"].value_counts())

print("\nDataset saved:", output_file)
print("Shape:", dataset.shape)

print("\nNo test profiles were used for training.")
