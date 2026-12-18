# NASA IMS Bearing Predictive Maintenance

### Vibration-Based Near-Failure Detection

A machine learning project for **predictive maintenance of rolling-element bearings** using vibration data from the NASA IMS Bearing Dataset. The project extracts statistical features from raw vibration signals, investigates Remaining Useful Life (RUL) prediction, and develops a machine learning model for detecting near-failure conditions.

---

## 📌 Project Objective

The objective of this project is to analyze vibration signals from bearing experiments and determine whether machine learning can identify bearings approaching failure.

The project initially investigates **RUL prediction** and later reframes the problem as **near-failure classification** due to the difficulty of generalizing continuous RUL predictions across different bearing experiments.

---

## 📊 Dataset

The project uses the **NASA IMS Bearing Dataset**, containing vibration measurements collected from bearing test experiments.

- **Total measurements:** 9,464
- **Experiments:** 3
- **Raw vibration channels:** Up to 8 channels
- **Final modeling channels:** 4 common channels
- **Final features:** 32 statistical vibration features

Each raw measurement contains thousands of vibration readings collected during a specific time period.

---

## ⚙️ Feature Engineering

Statistical features were extracted from each vibration channel:

- Mean
- Standard Deviation
- RMS
- Minimum
- Maximum
- Peak-to-Peak
- Skewness
- Kurtosis

These features were used to represent the characteristics of the vibration signal while reducing the raw signal into a structured machine-learning dataset.

---

## 🔍 Exploratory Data Analysis

The project includes:

- Distribution analysis
- Feature skewness analysis
- Time-series vibration analysis
- Experiment-wise comparison
- Correlation analysis
- Feature importance analysis
- Near-failure behavior analysis

The analysis showed that vibration characteristics, particularly **standard deviation and RMS values**, provided useful information for identifying abnormal bearing behavior.

---

## 🧠 Machine Learning Approaches

### RUL Regression

Several models were investigated for continuous RUL prediction:

- MLP Neural Network
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost
- HistGradientBoosting

The experiments showed that direct RUL prediction had limited **cross-experiment generalization**.

### Near-Failure Classification

The problem was subsequently reframed as binary classification:

```text
RUL ≤ 100  → Near Failure
RUL > 100  → Normal
```

A **class-weighted Random Forest Classifier** was trained to handle the severe class imbalance.

---

## 🎯 Final Model

**Random Forest Classifier**

The classification probability threshold was optimized using the validation experiment rather than the default 0.50 threshold.

**Final threshold:** `0.15`

The final model was evaluated on an **unseen bearing experiment**.

---

## 📈 Final Results

| Metric | Result |
|---|---:|
| Accuracy | **99.15%** |
| Precision | **65.56%** |
| Recall | **98.02%** |
| F1-Score | **78.57%** |
| ROC-AUC | **98.97%** |
| False Positive Rate | **0.84%** |

### Confusion Matrix

```text
                 Predicted
                 Normal  Failure

Actual Normal      6171      52
Actual Failure        2      99
```

The model detected **99 of 101 near-failure cases**, while producing 52 false alarms among 6,223 normal observations.

---

## 🔎 Important Features

The most important features identified by the final Random Forest included:

1. `ch4_std`
2. `ch4_rms`
3. `ch3_std`
4. `ch3_rms`
5. `ch1_rms`
6. `ch1_std`

The model relied strongly on vibration amplitude and variability characteristics, particularly from channels 3 and 4.

---

## 🛠️ Technologies Used

**Programming:** Python  
**Data Processing:** Pandas | NumPy  
**Machine Learning:** Scikit-learn | XGBoost  
**Models:** Random Forest | Gradient Boosting | HistGradientBoosting | MLP  
**Visualization:** Matplotlib | Seaborn  
**Development:** Jupyter Notebook  
**Model Persistence:** Joblib  

---

## 📁 Project Workflow

```text
Raw Vibration Data
        ↓
Data Loading
        ↓
Statistical Feature Extraction
        ↓
Feature Dataset Creation
        ↓
Exploratory Data Analysis
        ↓
RUL Target Engineering
        ↓
Experiment-Level Train/Validation/Test Split
        ↓
RUL Regression Experiments
        ↓
Cross-Experiment Generalization Analysis
        ↓
Near-Failure Target Engineering
        ↓
Class Imbalance Handling
        ↓
Random Forest Classification
        ↓
Validation Threshold Optimization
        ↓
Final Evaluation on Unseen Experiment
        ↓
Feature Importance Analysis
        ↓
Saved Final Model
```

---

## 💡 Key Learnings

- Raw vibration signals can be transformed into useful statistical features for machine learning.
- Random train-test splitting can cause misleading results in time-dependent industrial datasets.
- Experiment-level splitting provides a more realistic evaluation of cross-experiment generalization.
- Continuous RUL prediction can be challenging when different experiments have significantly different operating lifetimes.
- For predictive maintenance, **high recall can be more important than accuracy** when missing an impending failure is costly.
- Probability-threshold optimization can significantly change the performance of an imbalanced classifier.

---

## 📌 Conclusion

This project demonstrates an end-to-end predictive-maintenance workflow, from **raw vibration data processing and feature engineering to model comparison, near-failure classification, threshold optimization, and final evaluation on an unseen experiment**.

The final Random Forest model achieved **98.02% recall and 98.97% ROC-AUC**, demonstrating strong capability for detecting near-failure bearing conditions in the evaluated unseen experiment.

---

## 👨‍💻 Author

**Anvesh Hirve**

AI & Data Science Engineer | Machine Learning | Data Analytics
