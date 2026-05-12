---
title: Tabula AI
emoji: 🚀
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: "1.32.2"
python_version: "3.10"
app_file: app.py
pinned: false
---

# Tabula AI

End-to-end AutoML dashboard for tabular machine learning built with Streamlit.

# Tabula AI

End-to-end AutoML dashboard for tabular machine learning built with Streamlit.

## Overview

Tabula AI is a multi-page machine learning application that helps users move from raw tabular data to trained, evaluated, explained, and exportable machine learning models.

The platform supports:

* CSV dataset upload
* Data quality checks
* Exploratory Data Analysis (EDA)
* Preprocessing pipelines
* Baseline model training
* Hyperparameter tuning with Optuna
* Model evaluation
* SHAP explainability
* PDF report generation
* Model export

This project is designed for:

* Students
* ML beginners
* Data analysts
* Interview/project demonstrations
* Rapid tabular ML experimentation

---

# Features

## Data Upload & Validation

* CSV upload support
* Automatic task detection:

  * Classification
  * Regression
* Dataset sanity checks
* Data Quality Score
* Leakage-risk detection
* Class imbalance warnings
* Duplicate and missing-value analysis

## Exploratory Data Analysis

* Interactive Plotly visualizations
* Correlation analysis
* Missing-value heatmaps
* Feature distributions
* Automated EDA insights

## Preprocessing

* Numeric and categorical pipelines
* Missing-value imputation
* Scaling support
* Feature encoding
* Datetime feature extraction
* Regression target transformation

## Model Training

### Classification Models

* Logistic Regression
* Decision Tree
* Random Forest
* XGBoost
* SVM
* KNN
* Naive Bayes
* AdaBoost
* Dummy Baseline

### Regression Models

* Ridge
* Lasso
* ElasticNet
* Decision Tree Regressor
* Random Forest Regressor
* XGBoost Regressor
* SVR
* KNN Regressor
* Gradient Boosting Regressor
* Dummy Baseline

## Hyperparameter Tuning

* Optuna integration
* Fast / Balanced / Deep tuning presets
* Custom search ranges
* Cross-validation support

## Evaluation & Explainability

* Accuracy / Precision / Recall / F1
* ROC-AUC
* MAE / RMSE / R²
* Confusion Matrix
* Residual plots
* SHAP explainability
* Feature importance visualization
* Model recommendation engine

## Export System

* Download trained models
* PDF report generation
* Experiment logging

---

# Tech Stack

* Python
* Streamlit
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Optuna
* Plotly
* SHAP
* Matplotlib
* Joblib
* FPDF

---

# Project Structure

```bash
tabula-ai/
│
├── app.py
├── config.py
├── requirements.txt
├── runtime.txt
│
├── pages/
├── core/
├── utils/
│
└── .streamlit/
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/your-username/tabula-ai.git
cd tabula-ai
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

# Hugging Face Deployment

This project can be deployed for free using Hugging Face Spaces.

Steps:

1. Create a new Space
2. Select:

   * SDK → Streamlit
   * Hardware → CPU Basic
3. Upload project files
4. Wait for deployment

---

# Workflow

```text
CSV Upload
→ Sanity Checks
→ EDA
→ Preprocessing
→ Baseline Training
→ Hyperparameter Tuning
→ Evaluation
→ Explainability
→ Export
```

---

# Key ML Engineering Practices

This project emphasizes:

* Leakage-aware preprocessing
* Dummy baseline comparison
* Cross-validated tuning
* Train/test separation
* Explainability
* Reproducibility
* Modular architecture

---

# Current Limitations

* CSV-only upload support
* Batch prediction not implemented
* SHAP support depends on estimator compatibility
* Session state is temporary
* Full preprocessing+model export pipeline not yet integrated

---

# Future Improvements

* Batch prediction support
* Excel upload support
* Persistent experiment tracking
* Full pipeline export
* Drift monitoring
* Fairness analysis
* Multi-user authentication
* Cloud deployment templates

---

# License

MIT License

---

# Author

Rahul Purohit
