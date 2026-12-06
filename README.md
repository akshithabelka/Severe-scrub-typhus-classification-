# 🩺 Severe Scrub Typhus Classification Using Machine Learning

<p align="center">
  <strong>A Machine Learning Approach to Predicting Scrub Typhus Severity</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Classification-orange" />
  <img src="https://img.shields.io/badge/Scikit--learn-ML-yellow?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Project-Academic-success" />
</p>

## 📌 Project Overview

Scrub typhus is an infectious disease that can lead to serious complications if not identified and managed appropriately.

This project applies **supervised machine learning classification algorithms** to clinical and laboratory data to predict the severity of scrub typhus cases.

The objective is to classify patients into two categories:

- **Class 0 – Non-Severe**
- **Class 1 – Severe**

The project explores data preprocessing, exploratory data analysis, class imbalance handling, model development, hyperparameter tuning, and performance evaluation.

> **Note:** This project predicts disease severity among the available patient records. It does not diagnose scrub typhus.

## 🎯 Project Objectives

- Analyze clinical and laboratory features through Exploratory Data Analysis (EDA).
- Prepare the dataset through preprocessing and feature transformation.
- Address class imbalance using SMOTE.
- Implement and compare multiple machine learning classifiers.
- Tune advanced models to improve classification performance.
- Evaluate models using metrics suitable for imbalanced classification problems.

## 📊 Dataset Overview

| Description | Value |
|---|---:|
| Total records | 256 |
| Total features/columns | 49 |
| Non-Severe cases (Class 0) | 204 |
| Severe cases (Class 1) | 52 |
| Missing values | 0 |
| Duplicate records | 0 |

### Class Distribution

- Non-Severe: 79.69%
- Severe: 20.31%

The dataset has an imbalanced target distribution, with fewer severe cases. Therefore, accuracy alone is not sufficient to assess model performance.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning algorithms |
| Imbalanced-learn | SMOTE |
| XGBoost | Gradient boosting classifier |
| Jupyter Notebook | Development and experimentation |

## ⚙️ Project Workflow

1. **Data Loading** – Import the clinical dataset.
2. **Data Preprocessing** – Inspect data types, identify relevant features, and prepare the data.
3. **Exploratory Data Analysis** – Study distributions, feature relationships, and class imbalance.
4. **Feature Preparation** – Apply encoding and scaling where required.
5. **Class Imbalance Handling** – Apply SMOTE to address minority-class representation during training.
6. **Baseline Model Development** – Train and evaluate traditional classification algorithms.
7. **Advanced Model Development** – Implement and tune ensemble-based classifiers.
8. **Performance Evaluation** – Compare models using multiple classification metrics.

## 🤖 Machine Learning Models

### Baseline Models

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

### Advanced Models

- Tuned Random Forest
- Gradient Boosting
- XGBoost

## 📈
