\# CNC Drift Detection – Final Results Summary



\## 1. Final Model



\- Model: Random Forest V4

\- Number of estimators: 400

\- Maximum depth: 18

\- Minimum samples per leaf: 3

\- Evaluation: Independent synthetic stress validation



\## 2. Classification Performance



| Metric | Result |

|---|---:|

| Overall Accuracy | 99.23% |

| Healthy False Alarm Rate | 0.272% |

| Healthy Recall | 99.73% |

| Mechanical Recall | 97.10% |

| Servo Recall | 99.98% |

| Thermal Recall | 98.17% |



\## 3. Profile-Wise Accuracy



| Profile | Accuracy |

|---|---:|

| 100 | 98.78% |

| 101 | 99.38% |

| 102 | 99.51% |

| 103 | 99.25% |



\## 4. Detection Delay



Stable detection was defined as three consecutive correct predictions.



| Fault Type | Mean Detection Delay |

|---|---:|

| Mechanical Drift | 34 seconds |

| Thermal Drift | 22 seconds |

| Servo Drift | 0 seconds |



\## 5. Error Analysis



\- Total evaluated feature windows: 37,920.

\- Incorrect predictions: 292.

\- Overall accuracy: 99.23%.

\- Errors were concentrated near fault onset.

\- Mechanical and thermal drift were more challenging during transitions.

\- Classification improved after faults reached stable conditions.



\## 6. Key Findings



1\. V4 generalized well across four additional synthetic operating profiles.

2\. Physics-informed residual features helped distinguish different fault conditions.

3\. Servo drift achieved the strongest classification performance.

4\. Mechanical and thermal drift require further improvement during early fault transitions.

5\. Real CNC data validation remains necessary.



\## 7. Final Conclusion



The V4 Random Forest model achieved 99.23% accuracy on independent synthetic stress validation.



The framework demonstrates promising simulated CNC drift classification performance. Its real-world effectiveness must be established through experiments using actual CNC machine data.

