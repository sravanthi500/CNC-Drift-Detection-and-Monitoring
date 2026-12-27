\# CNC Machine Drift Detection – Technical Project Report



\## 1. Introduction



Computer Numerical Control (CNC) machines are widely used in precision manufacturing. Changes in thermal, mechanical, and servo operating conditions can affect machine performance.



This project develops a physics-informed machine-learning framework to identify abnormal CNC operating conditions.



\## 2. Problem Statement



Conventional monitoring approaches may struggle to distinguish different drift conditions and detect deviations when operating conditions change.



The objective is to develop a framework that detects and classifies:

\- Healthy operation

\- Thermal drift

\- Mechanical drift

\- Servo drift



\## 3. Proposed Methodology



The framework consists of the following stages:



\### 3.1 Synthetic Data Generation

Synthetic CNC sensor datasets were generated to represent healthy and faulty operating conditions.



\### 3.2 Physics-Informed Baseline Modelling

Condition-aware baseline models were developed to estimate expected machine behaviour.



\### 3.3 Residual Calculation

Residuals represent the difference between measured and estimated machine behaviour.



\### 3.4 Feature Extraction

Rolling-window statistical features were extracted from the residual signals, including mean, absolute mean, slope, and other statistical indicators.



\### 3.5 Random Forest Classification

A Random Forest classifier was trained to distinguish the four operating conditions.



\## 4. Model Development



Four development stages were explored:



\- V1: Initial Random Forest fault classification.

\- V2: Expanded feature extraction and validation.

\- V3: Multicondition dataset evaluation, which exposed generalization problems.

\- V4: Physics-informed, condition-aware baseline modelling and improved feature processing.



V4 was selected as the final model.



\## 5. Final Model Configuration



\- Algorithm: Random Forest

\- Number of estimators: 400

\- Maximum depth: 18

\- Minimum samples per leaf: 3

\- Class weighting: Balanced

\- Random state: 42



\## 6. Independent Stress Validation



The V4 model was evaluated on four additional synthetic operating profiles that were not used during model training.



Results:



\- Accuracy: 99.23%

\- Healthy false alarm rate: 0.272%

\- Healthy recall: 99.73%

\- Mechanical recall: 97.10%

\- Servo recall: 99.98%

\- Thermal recall: 98.17%



\## 7. Detection Delay Analysis



Detection delay was evaluated using three consecutive correct predictions as the criterion for stable detection.



Mean detection delays:



\- Mechanical drift: 34 seconds.

\- Thermal drift: 22 seconds.

\- Servo drift: 0 seconds.



Mechanical and thermal faults showed reduced classification reliability near fault onset.



\## 8. Error Analysis



The independent stress validation produced 292 incorrect predictions across 37,920 evaluated feature windows.



Most classification errors were concentrated near fault onset.



Mechanical and thermal drift were more difficult to identify during transitions than after the faults became stable.



This highlights early fault detection as an important area for improvement.



\## 9. Limitations



\- The current datasets are synthetic.

\- Evaluation on real CNC machine sensor data has not yet been performed.

\- Fault transitions remain challenging, particularly for mechanical and thermal drift.

\- Industrial deployment requires real-machine validation.



\## 10. Conclusion



The project demonstrates a physics-informed Random Forest framework for classifying four CNC operating conditions.



Version 4 achieved 99.23% accuracy on independent synthetic stress validation.



The results demonstrate promising performance within the simulated evaluation environment. Further testing with real CNC machine data is necessary to establish practical industrial applicability.



\## 11. Future Work



\- Develop a Streamlit-based monitoring dashboard.

\- Validate the framework using real CNC sensor measurements.

\- Improve detection performance near fault onset.

\- Explore a separate LSTM-based deep-learning implementation.

