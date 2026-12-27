\# CNC Machine Drift Detection Using Physics-Informed Machine Learning



\## Project Overview

A machine-learning framework for detecting and classifying CNC machine operating conditions using physics-informed residual analysis and a Random Forest classifier.



\## Fault Categories

\- Healthy

\- Thermal Drift

\- Mechanical Drift

\- Servo Drift



\## Methodology

1\. Synthetic CNC data generation.

2\. Physics-informed baseline modelling.

3\. Residual calculation.

4\. Rolling-window feature extraction.

5\. Condition-aware feature processing.

6\. Random Forest classification.

7\. Independent synthetic stress validation.

8\. Error and detection-delay analysis.



\## Final Model

\- Algorithm: Random Forest

\- Version: V4

\- Estimators: 400

\- Maximum depth: 18

\- Minimum samples per leaf: 3

\- Class weighting: Balanced



\## Independent Stress Validation Results

\- Accuracy: 99.23%

\- Healthy False Alarm Rate: 0.272%

\- Healthy Recall: 99.73%

\- Mechanical Recall: 97.10%

\- Servo Recall: 99.98%

\- Thermal Recall: 98.17%



\## Mean Detection Delay

\- Mechanical Drift: 34 seconds

\- Thermal Drift: 22 seconds

\- Servo Drift: 0 seconds



\## Technologies

Python, NumPy, Pandas, Matplotlib, SciPy, Scikit-learn and Joblib.



\## Project Structure

\- 01\_Data: Generated and validation datasets.

\- 02\_Physics\_Residuals: Physics residual scripts and plots.

\- 03\_Model\_Development: Model development scripts.

\- 04\_Version4\_Final\_Model: Final trained model and supporting artifacts.

\- 05\_Validation\_Results: Validation outputs and performance metrics.

\- 06\_Error\_Analysis: Detailed error and detection-delay analysis.

\- 07\_Documentation: Project documentation.



\## Important Limitation

All current results are based on simulated CNC data and unseen synthetic operating profiles. Real CNC machine testing is still required.



\## Future Scope

\- Streamlit monitoring dashboard.

\- Real CNC sensor-data validation.

\- Improved early fault detection.

\- Separate LSTM-based deep-learning implementation.

