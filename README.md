# AI-Predictive-Maintenance-
# 🏭 AI-Based Predictive Maintenance System

## Project Overview
This project implements a machine learning solution to predict equipment failures in an industrial setting using the **AI4I 2020 Predictive Maintenance Dataset**. The goal is to identify machines in a "dangerous state" before failure occurs, minimizing downtime and maintenance costs.

## 🎯 Business Problem
Unplanned machine downtime costs manufacturers billions annually. Traditional maintenance is either reactive (fix when broken) or preventive (replace parts too early). This project moves towards **Predictive Maintenance**, using sensor data (temperature, rotation, torque) to predict failures with high precision.

## 🛠️ Tech Stack & Tools
* **Python** (Pandas, NumPy)
* **Scikit-learn** (Decision Trees, MLP Classifier)
* **Data Processing:** One-Hot Encoding, StandardScaler (Z-score normalization)
* **Evaluation:** F1-Score, Recall, Precision, K-Fold Cross-Validation

## 📊 Methodology
1.  **Data Preprocessing:**
    * Removed non-predictive identifiers (UDI, Product ID) to prevent data leakage.
    * Encoded categorical variables (`Type`) for Neural Network compatibility.
    * Applied **StandardScaler** to normalize physical features (rpm, torque, temperature), essential for MLP convergence.
2.  **Model Training:**
    * Implemented **Decision Tree** for interpretability.
    * Implemented **Multi-Layer Perceptron (MLP)** for capturing complex non-linear relationships.
3.  **Optimization:**
    * Conducted rigorous hyperparameter tuning (Grid Search logic) for network architecture, activation functions, and tree depth.
    * Used **10-Fold Cross-Validation** to ensure model robustness.

## 🏆 Key Results
Given the imbalanced nature of the dataset (failures are rare, ~3-4%), **F1-Score** was chosen as the primary metric to balance Precision and Recall.

| Model | Accuracy | Recall (Sensitivity) | F1-Score |
|-------|----------|----------------------|----------|
| **Baseline Decision Tree** | 97.9% | 72.5% | 0.7009 |
| **Tuned Decision Tree** | 98.5% | 69.9% | 0.7537 |
| **Tuned MLP (Neural Net)** | **98.6%** | **71.6%** | **0.7806** |

**Conclusion:** The tuned **MLP** outperformed the Decision Tree, successfully capturing non-linear interactions between sensor readings (e.g., Torque/Speed ratio). A Recall of ~72% is significant given the presence of random failures (RNF) which lack physical precursors.

## 🚀 How to Run
1. Clone the repository.
2. Install dependencies: `pip install pandas scikit-learn numpy`
3. Run the script: `python main.py`
