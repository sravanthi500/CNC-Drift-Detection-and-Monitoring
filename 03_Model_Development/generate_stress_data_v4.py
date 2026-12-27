
import numpy as np
import pandas as pd

print("==============================================")
print(" CNC VERSION 4 - INDEPENDENT STRESS DATA")
print("==============================================")

rng = np.random.default_rng(4567)

# ==========================================
# CONFIGURATION
# ==========================================

N = 2400
FAULT_ONSET = 1200

# New operating conditions, different from
# the original training and testing profiles.
#
# (cutting RPM, rapid RPM, cutting feed,
#  rapid feed, ambient temperature)

stress_profiles = [
    (900, 1700, 220, 650, 23),
    (1550, 2650, 420, 1050, 27),
    (2300, 3200, 650, 1300, 33),
    (2400, 3300, 700, 1400, 36)
]

fault_types = [
    "Healthy",
    "Thermal",
    "Mechanical",
    "Servo"
]

records = []

# ==========================================
# GENERATE STRESS PROFILES
# ==========================================

for profile_id, profile in enumerate(stress_profiles):

    cut_rpm, rapid_rpm, cut_feed, rapid_feed, ambient_base = profile

    print(
        f"\nGenerating stress profile "
        f"{profile_id + 1}/{len(stress_profiles)}"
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

    # ======================================
    # HEALTHY SENSOR GENERATION
    # Same physical equations as training
    # ======================================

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

    temperature = np.zeros(N)
    temperature[0] = ambient_base

    for i in range(1, N):

        heat_target = (
            ambient[i]
            + 0.0018 * rpm[i]
            + 0.28 * current[i] ** 2
        )

        temperature[i] = (
            temperature[i-1]
            + 0.02 * (
                heat_target - temperature[i-1]
            )
        )

    temperature += rng.normal(0, 0.08, N)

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

    following_error = (
        0.04
        + 0.00004 * feed
        + rng.normal(0, 0.015, N)
    )

    reversal_spike = np.zeros(N)

    # ======================================
    # CREATE FOUR FAULT RUNS
    # ======================================

    for fault in fault_types:

        temp_run = temperature.copy()
        current_run = current.copy()
        vibration_run = vibration.copy()
        hf_run = hf_ratio.copy()
        servo_run = following_error.copy()
        spike_run = reversal_spike.copy()

        ramp = np.linspace(
            0,
            1,
            N - FAULT_ONSET
        )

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

        run_id = (
            f"stress_profile_{profile_id}_{fault.lower()}"
        )

        df = pd.DataFrame({

            "run_id": run_id,
            "profile_id": 100 + profile_id,
            "split": "stress",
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

# ==========================================
# COMBINE AND SAVE
# ==========================================

stress_data = pd.concat(
    records,
    ignore_index=True
)

output_file = "cnc_stress_dataset_v4.csv"

stress_data.to_csv(
    output_file,
    index=False
)

print("\n==============================================")
print(" STRESS DATA GENERATION COMPLETED")
print("==============================================")

print("Total rows:", len(stress_data))
print("Profiles:", stress_data["profile_id"].nunique())
print("Runs:", stress_data["run_id"].nunique())

print("\nClass distribution:")
print(stress_data["label"].value_counts())

print("\nOperating conditions:")
print(
    stress_data.groupby("profile_id").agg({
        "spindle_rpm": "mean",
        "feed_rate": "mean",
        "ambient_temp": "mean"
    }).round(2)
)

print("\nDataset saved:", output_file)
print("Shape:", stress_data.shape)

print("\nNo stress profiles were used for model training.")
