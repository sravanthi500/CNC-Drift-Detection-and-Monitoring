
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

# Load healthy training data
healthy = pd.read_csv("run_healthy.csv")

# Load all testing datasets
files = {
    "Healthy": "run_healthy.csv",
    "Thermal": "run_thermal_drift.csv",
    "Mechanical": "run_mech_drift.csv",
    "Servo": "run_servo_drift.csv"
}

# --------------------------------
# 1. THERMAL BASELINE MODEL
# --------------------------------

def predict_temp(params, df):
    alpha, k1, k2 = params

    rpm = df["spindle_rpm"].values
    current = df["spindle_current"].values
    ambient = df["ambient_temp"].values

    predicted = np.zeros(len(df))
    predicted[0] = df["spindle_temp"].iloc[0]

    for k in range(1, len(df)):
        heat = k1 * rpm[k] + k2 * current[k]**2

        predicted[k] = predicted[k-1] + alpha * (
            heat - (predicted[k-1] - ambient[k])
        )

    return predicted

def thermal_loss(params):
    predicted = predict_temp(params, healthy)
    actual = healthy["spindle_temp"].values
    return predicted - actual

thermal_fit = least_squares(
    thermal_loss,
    x0=[0.002, 0.00001, 0.0001],
    bounds=([0.00001, 0, 0],
            [0.2, 0.01, 1])
)

# --------------------------------
# 2. MECHANICAL BASELINE MODEL
# --------------------------------

cutting = healthy[healthy["state"] == "cutting"]

X_mech = np.column_stack([
    np.ones(len(cutting)),
    cutting["spindle_rpm"],
    cutting["feed_rate"]
])

y_mech = cutting["spindle_current"].values

mech_params = np.linalg.lstsq(
    X_mech, y_mech, rcond=None
)[0]

# --------------------------------
# 3. SERVO BASELINE MODEL
# --------------------------------

X_servo = healthy[healthy["state"] == "cutting"]["feed_rate"].values
y_servo = healthy[healthy["state"] == "cutting"]["following_error"].values

kv = np.dot(X_servo, y_servo) / np.dot(X_servo, X_servo)

# --------------------------------
# 4. TEST ALL FOUR DATASETS
# --------------------------------

results = {}

for name, filename in files.items():

    df = pd.read_csv(filename)

    # Thermal residual
    temp_pred = predict_temp(thermal_fit.x, df)
    r_thermal = df["spindle_temp"].values - temp_pred

    # Mechanical residual
    X = np.column_stack([
        np.ones(len(df)),
        df["spindle_rpm"],
        df["feed_rate"]
    ])

    current_pred = X @ mech_params
    r_mech = df["spindle_current"].values - current_pred

    # Servo residual
    servo_pred = kv * df["feed_rate"].values
    r_servo = df["following_error"].values - servo_pred

    results[name] = [
        r_thermal, r_mech, r_servo
    ]

# --------------------------------
# 5. PLOT RESIDUALS
# --------------------------------

fig, axes = plt.subplots(3, 1, figsize=(12, 12))

for name, residuals in results.items():

    axes[0].plot(residuals[0], label=name)
    axes[1].plot(residuals[1], label=name)
    axes[2].plot(residuals[2], label=name)

axes[0].set_title("Thermal Residual")
axes[1].set_title("Mechanical Residual")
axes[2].set_title("Servo Residual")

for ax in axes:
    ax.axvline(1800, color="red", linestyle="--")
    ax.set_xlabel("Time (seconds)")
    ax.legend()
    ax.grid()

plt.tight_layout()
plt.savefig("physics_residual_results.png", dpi=300)
plt.show()

print("Physics-residual analysis completed!")
print("Thermal parameters:", thermal_fit.x)
print("Mechanical parameters:", mech_params)
print("Servo parameter:", kv)
