
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load residual analysis results
files = {
    "Healthy": "run_healthy.csv",
    "Thermal": "run_thermal_drift.csv",
    "Mechanical": "run_mech_drift.csv",
    "Servo": "run_servo_drift.csv"
}

# Load physics model parameters saved by rerunning
# the physics residual calculations
from physics_residual import results

# Analyze all residuals
fig, axes = plt.subplots(3, 1, figsize=(12, 12))

residual_names = [
    "Thermal", "Mechanical", "Servo"
]

for name, residuals in results.items():

    for i, residual in enumerate(residuals):

        series = pd.Series(residual)

        # 20-second rolling average
        rolling_mean = series.rolling(
            window=20, min_periods=1
        ).mean()

        # Rolling slope: change per second
        slope = rolling_mean.diff().fillna(0)

        # Plot rolling mean
        axes[i].plot(
            rolling_mean,
            label=name
        )

axes[0].set_title("Thermal Residual - 20 sec Rolling Mean")
axes[1].set_title("Mechanical Residual - 20 sec Rolling Mean")
axes[2].set_title("Servo Residual - 20 sec Rolling Mean")

for ax in axes:
    ax.axvline(1800, color="red", linestyle="--")
    ax.set_xlabel("Time (seconds)")
    ax.legend()
    ax.grid()

plt.tight_layout()
plt.savefig("rolling_residual_analysis.png", dpi=300)
plt.show()

print("Rolling residual analysis completed!")
