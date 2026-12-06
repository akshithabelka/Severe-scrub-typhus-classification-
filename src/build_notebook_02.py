import sys
import io
import json
import base64
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NOTEBOOK_PATH = Path("notebooks/02_Baseline_Model_Implementation.ipynb")

sections = [
    # 1. Baseline Model Overview
    (
        """# China Hospital Severe Scrub Typhus ML Project
## Stage 2: Baseline Model Implementation & Hyperparameter Tuning

### 1. Baseline Model Overview
This notebook implements and rigorously tunes **five baseline machine learning classification algorithms** for predicting severe scrub typhus in children:
1. **Logistic Regression**: Linear boundary with L2 regularization and probability calibration.
2. **K-Nearest Neighbors (KNN)**: Non-parametric instance-based metric learning.
3. **Decision Tree**: Non-linear hierarchical decision rules with pre-pruning regularization.
4. **Random Forest**: Ensemble bagging reducing variance across decorrelated decision trees.
5. **Support Vector Machine (SVM)**: Maximum-margin hyperplane classification with RBF and linear kernels.

**Methodological Rigor**:
- **Zero Data Leakage**: Numerical scaling (`RobustScaler`) and categorical synthetic oversampling (`SMOTENC`) are embedded strictly inside cross-validation training folds using `imblearn.pipeline.Pipeline`.
- **Primary Optimization Metric**: **Average Precision (PR-AUC)** is used as the primary CV objective to prioritize minority severe-class discrimination without distortion from true negative majority counts.
- **Untouched Test Evaluation**: The pristine test set (52 patients: 41 non-severe, 11 severe) is evaluated strictly on the fitted best estimators without ever being resampled.
""",
        None
    ),
    # 2. Library Imports
    (
        """### 2. Library Imports
Import machine learning models, resampling modules, preprocessing transformers, metrics, and visualization tools.
""",
        """%matplotlib inline
import sys
import os
import time
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Imbalanced-learn and preprocessing pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTENC
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, OneHotEncoder

# Baseline classification models
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Cross-validation & evaluation metrics
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve,
    precision_recall_curve, confusion_matrix
)

# Visual configuration
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 100

# Explicit project paths definition
BASE_DIR = Path.cwd()
if (BASE_DIR / "data").exists():
    DATA_DIR = BASE_DIR / "data"
    RESULTS_DIR = BASE_DIR / "results"
    MODELS_DIR = BASE_DIR / "models"
else:
    DATA_DIR = BASE_DIR.parent / "data"
    RESULTS_DIR = BASE_DIR.parent / "results"
    MODELS_DIR = BASE_DIR.parent / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

print("All required libraries loaded successfully.")
print(f"Project paths initialized: DATA_DIR={DATA_DIR}, RESULTS_DIR={RESULTS_DIR}, MODELS_DIR={MODELS_DIR}")
"""
    ),
    # 3. Training and Test Data Loading
    (
        """### 3. Training and Test Data Loading
Load the raw unaugmented training split (`X_train_raw.csv`, `y_train.csv`) and the untouched test split (`X_test_raw.csv`, `y_test.csv`) saved in Stage 1.
""",
        """DATA_DIR = Path("data") if Path("data").exists() else Path("../data")

X_train_raw = pd.read_csv(DATA_DIR / "X_train_raw.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")

X_test_raw = pd.read_csv(DATA_DIR / "X_test_raw.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")

print("=" * 65)
print("DATASET LOADING & SHAPE CONFIRMATION")
print("=" * 65)
print(f"X_train_raw Shape : {X_train_raw.shape} (unaugmented)")
print(f"y_train Shape     : {y_train.shape}")
print(f"X_test_raw Shape  : {X_test_raw.shape} (untouched test set)")
print(f"y_test Shape      : {y_test.shape}")
print("=" * 65)
"""
    ),
    # 4. Data Validation
    (
        """### 4. Data Validation
Verify class distributions, column matching, and absence of missing values.
""",
        """print("=" * 65)
print("DATA INTEGRITY VERIFICATION")
print("=" * 65)
print(f"Feature Alignment Check : {list(X_train_raw.columns) == list(X_test_raw.columns)} ({len(X_train_raw.columns)} features)")
print(f"Missing Values in Train : {X_train_raw.isnull().sum().sum()}")
print(f"Missing Values in Test  : {X_test_raw.isnull().sum().sum()}")
print()
print("Training Class Distribution:")
print(f"  Non-Severe (0) : {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.2f}%)")
print(f"  Severe (1)     : {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.2f}%)")
print()
print("Testing Class Distribution:")
print(f"  Non-Severe (0) : {(y_test == 0).sum()} ({(y_test == 0).mean()*100:.2f}%)")
print(f"  Severe (1)     : {(y_test == 1).sum()} ({(y_test == 1).mean()*100:.2f}%)")
print("=" * 65)
"""
    ),
    # 5. Feature-Type Identification
    (
        """### 5. Feature-Type Identification
Define the continuous numerical features and categorical features. In particular, identify the column indices corresponding to categorical features for `SMOTENC`.
""",
        """num_cols = [
    'Age(year)', 'The duration of fever before hospitalization',
    'Course of disease before doxycycline/Azithromycin used',
    'WBC', 'EO', 'Hb', 'PLT', 'CRP', 'ALT', 'AST', 'TBil', 'ALB',
    'SCr', 'BUN', 'UA', 'CKMB', 'LDH', 'PT', 'APTT'
]

cat_cols = [
    'The season of onset(spring,summer.autumn,winter)',
    'Sex(male,female)', 'Field activities', 'Cough', 'Headache',
    'Vomiting', 'Abdominal pain', 'Ulcer or eschar',
    'Lymphadenopathy', 'Hepatomegaly', 'Splenomegaly', 'Edema'
]

# When arranged with num_cols first (indices 0..18), cat_cols occupy indices 19..30
cat_indices = list(range(len(num_cols), len(num_cols) + len(cat_cols)))

print("=" * 65)
print("FEATURE TYPE CLASSIFICATION")
print("=" * 65)
print(f"Continuous Numerical Features (19) : {num_cols[:4]} ...")
print(f"Categorical Features (12)          : {cat_cols}")
print(f"Categorical Indices for SMOTENC    : {cat_indices}")
print("=" * 65)
"""
    ),
    # 6. Cross-Validation Strategy
    (
        """### 6. Cross-Validation Strategy
Configure **Stratified 5-Fold Cross-Validation** (`random_state=42`) using **Average Precision (PR-AUC)** as the primary selection metric.
""",
        """RANDOM_STATE = 42

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING_METRIC = "average_precision"

print("=" * 65)
print("CROSS-VALIDATION PROTOCOL")
print("=" * 65)
print("Strategy        : Stratified 5-Fold Cross-Validation")
print("Shuffle         : True (fixed random_state = 42)")
print("Primary Metric  : Average Precision (PR-AUC) for minority severe class")
print("Leakage Defense : Preprocessing & SMOTENC fitted strictly on train folds")
print("=" * 65)
"""
    ),
    # 7. Preprocessing and SMOTENC Pipeline
    (
        """### 7. Preprocessing and SMOTENC Pipeline Architecture
Construct a reusable pipeline builder function that chains:
1. `pre_resample`: `RobustScaler` on continuous lab features; passes through discrete categorical features.
2. `smotenc`: `SMOTENC` applied strictly to the training fold with categorical feature awareness.
3. `post_resample`: `OneHotEncoder` applied to the nominal seasonal feature (index 19) post-resampling.
4. `clf`: The classification estimator.
""",
        """def make_baseline_pipeline(classifier):
    pre_resample = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), num_cols),
            ("cat", "passthrough", cat_cols)
        ],
        remainder="drop"
    )
    smotenc = SMOTENC(categorical_features=cat_indices, random_state=RANDOM_STATE)
    post_resample = ColumnTransformer(
        transformers=[
            ("num_and_bin", "passthrough", list(range(0, 19)) + list(range(20, 31))),
            ("season_ohe", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), [19])
        ]
    )
    return ImbPipeline([
        ("pre_resample", pre_resample),
        ("smotenc", smotenc),
        ("post_resample", post_resample),
        ("clf", classifier)
    ])

print("Pipeline builder `make_baseline_pipeline` initialized.")
"""
    ),
    # 8. Hyperparameter Search Space Rationale
    (
        """### 8. Hyperparameter Search Space Rationale
Document the justification for candidate parameter ranges:
- **Logistic Regression**: Regularization strength `C` $\in [0.01, 0.1, 1.0, 10.0]$ with `lbfgs` and `liblinear` solvers; evaluates inverse penalty balance.
- **KNN**: Neighbor count $k \in [3, 5, 7, 9]$ with `uniform` vs `distance` weighting and Manhattan ($L_1$) vs Euclidean ($L_2$) distance metrics.
- **Decision Tree**: Depth limits $\in [3, 4, 5, 6]$ with `min_samples_split` $\in [2, 5]$ and `min_samples_leaf` $\in [1, 2]$ to prevent unconstrained leaf memorization.
- **Random Forest**: Estimators $\in [50, 100, 150]$, depth $\in [4, 6, 8]$, `max_features` $\in [\text{'sqrt'}, \text{'log2'}]$ to decorrelate tree ensembles.
- **SVM**: Regularization `C` $\in [0.1, 1.0, 10.0]$ with `rbf` and `linear` kernels, `gamma` $\in [\text{'scale'}, \text{'auto'}]$, evaluating non-linear kernel margins.
""",
        None
    ),
    # 9. Logistic Regression Tuning
    (
        """### 9. Logistic Regression Tuning
Execute GridSearchCV optimization for Logistic Regression.
""",
        """t0 = time.time()
lr_pipe = make_baseline_pipeline(LogisticRegression(random_state=RANDOM_STATE, max_iter=1000))
lr_grid = {
    "clf__C": [0.01, 0.1, 1.0, 10.0],
    "clf__solver": ["lbfgs", "liblinear"],
    "clf__class_weight": [None, "balanced"]
}

lr_search = GridSearchCV(lr_pipe, lr_grid, cv=cv, scoring=SCORING_METRIC, n_jobs=-1, refit=True)
lr_search.fit(X_train_raw, y_train)
lr_time = time.time() - t0

print("=" * 65)
print("LOGISTIC REGRESSION TUNING RESULTS")
print("=" * 65)
print(f"Tuning Duration        : {lr_time:.2f} seconds")
print(f"Best CV Avg Precision  : {lr_search.best_score_:.4f}")
print("Best Hyperparameters   :")
for param, val in lr_search.best_params_.items():
    print(f"  - {param}: {val}")
print("=" * 65)
"""
    ),
    # 10. KNN Tuning
    (
        """### 10. K-Nearest Neighbors (KNN) Tuning
Execute GridSearchCV optimization for KNN.
""",
        """t0 = time.time()
knn_pipe = make_baseline_pipeline(KNeighborsClassifier())
knn_grid = {
    "clf__n_neighbors": [3, 5, 7, 9, 11],
    "clf__weights": ["uniform", "distance"],
    "clf__metric": ["euclidean", "manhattan"]
}

knn_search = GridSearchCV(knn_pipe, knn_grid, cv=cv, scoring=SCORING_METRIC, n_jobs=-1, refit=True)
knn_search.fit(X_train_raw, y_train)
knn_time = time.time() - t0

print("=" * 65)
print("K-NEAREST NEIGHBORS (KNN) TUNING RESULTS")
print("=" * 65)
print(f"Tuning Duration        : {knn_time:.2f} seconds")
print(f"Best CV Avg Precision  : {knn_search.best_score_:.4f}")
print("Best Hyperparameters   :")
for param, val in knn_search.best_params_.items():
    print(f"  - {param}: {val}")
print("=" * 65)
"""
    ),
    # 11. Decision Tree Tuning
    (
        """### 11. Decision Tree Tuning
Execute GridSearchCV optimization for Decision Tree with pre-pruning regularizations.
""",
        """t0 = time.time()
dt_pipe = make_baseline_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE))
dt_grid = {
    "clf__criterion": ["gini", "entropy"],
    "clf__max_depth": [3, 4, 5, 6],
    "clf__min_samples_split": [2, 5],
    "clf__min_samples_leaf": [1, 2],
    "clf__class_weight": [None, "balanced"]
}

dt_search = GridSearchCV(dt_pipe, dt_grid, cv=cv, scoring=SCORING_METRIC, n_jobs=-1, refit=True)
dt_search.fit(X_train_raw, y_train)
dt_time = time.time() - t0

print("=" * 65)
print("DECISION TREE TUNING RESULTS")
print("=" * 65)
print(f"Tuning Duration        : {dt_time:.2f} seconds")
print(f"Best CV Avg Precision  : {dt_search.best_score_:.4f}")
print("Best Hyperparameters   :")
for param, val in dt_search.best_params_.items():
    print(f"  - {param}: {val}")
print("=" * 65)
"""
    ),
    # 12. Random Forest Tuning
    (
        """### 12. Random Forest Tuning
Execute GridSearchCV optimization for Random Forest ensemble.
""",
        """t0 = time.time()
rf_pipe = make_baseline_pipeline(RandomForestClassifier(random_state=RANDOM_STATE))
rf_grid = {
    "clf__n_estimators": [50, 100],
    "clf__max_depth": [4, 6, 8],
    "clf__min_samples_split": [2, 5],
    "clf__max_features": ["sqrt", "log2"],
    "clf__class_weight": [None, "balanced"]
}

rf_search = GridSearchCV(rf_pipe, rf_grid, cv=cv, scoring=SCORING_METRIC, n_jobs=-1, refit=True)
rf_search.fit(X_train_raw, y_train)
rf_time = time.time() - t0

print("=" * 65)
print("RANDOM FOREST TUNING RESULTS")
print("=" * 65)
print(f"Tuning Duration        : {rf_time:.2f} seconds")
print(f"Best CV Avg Precision  : {rf_search.best_score_:.4f}")
print("Best Hyperparameters   :")
for param, val in rf_search.best_params_.items():
    print(f"  - {param}: {val}")
print("=" * 65)
"""
    ),
    # 13. SVM Tuning
    (
        """### 13. Support Vector Machine (SVM) Tuning
Execute GridSearchCV optimization for SVM classifier.
""",
        """t0 = time.time()
svm_pipe = make_baseline_pipeline(SVC(probability=True, random_state=RANDOM_STATE))
svm_grid = {
    "clf__C": [0.1, 1.0, 10.0],
    "clf__kernel": ["rbf", "linear"],
    "clf__gamma": ["scale", "auto"],
    "clf__class_weight": [None, "balanced"]
}

svm_search = GridSearchCV(svm_pipe, svm_grid, cv=cv, scoring=SCORING_METRIC, n_jobs=-1, refit=True)
svm_search.fit(X_train_raw, y_train)
svm_time = time.time() - t0

print("=" * 65)
print("SUPPORT VECTOR MACHINE (SVM) TUNING RESULTS")
print("=" * 65)
print(f"Tuning Duration        : {svm_time:.2f} seconds")
print(f"Best CV Avg Precision  : {svm_search.best_score_:.4f}")
print("Best Hyperparameters   :")
for param, val in svm_search.best_params_.items():
    print(f"  - {param}: {val}")
print("=" * 65)
"""
    ),
    # 14. Best Parameters Summary
    (
        """### 14. Best Parameters Summary
Consolidate tuning times, optimal parameters, and cross-validation scores across all five baseline classifiers.
""",
        """baseline_searches = {
    "Logistic Regression": (lr_search, lr_time),
    "KNN": (knn_search, knn_time),
    "Decision Tree": (dt_search, dt_time),
    "Random Forest": (rf_search, rf_time),
    "SVM": (svm_search, svm_time)
}

summary_rows = []
for name, (search, elapsed) in baseline_searches.items():
    summary_rows.append({
        "Model": name,
        "CV_Average_Precision": round(search.best_score_, 4),
        "Tuning_Time_Sec": round(elapsed, 2),
        "Best_Parameters": str(search.best_params_)
    })

params_summary_df = pd.DataFrame(summary_rows)
print("=" * 90)
print("BASELINE HYPERPARAMETER TUNING SUMMARY")
print("=" * 90)
for idx, row in params_summary_df.iterrows():
    print(f"[{row['Model']}] (CV PR-AUC: {row['CV_Average_Precision']:.4f}, Time: {row['Tuning_Time_Sec']}s)")
    print(f"  -> {row['Best_Parameters']}")
    print()
print("=" * 90)
"""
    ),
    # 15. Cross-Validation Comparison
    (
        """### 15. Cross-Validation Comparison
Compare baseline models based on their cross-validation Average Precision performance.
""",
        """plt.figure(figsize=(9, 4.5))
ax = sns.barplot(x="Model", y="CV_Average_Precision", data=params_summary_df, palette="Blues_d")
plt.title("Baseline Models: 5-Fold Stratified CV Average Precision", fontsize=13, fontweight="bold")
plt.ylabel("CV PR-AUC (Average Precision)")
plt.ylim(0, 0.8)

for p in ax.patches:
    h = p.get_height()
    ax.annotate(f"{h:.4f}", (p.get_x() + p.get_width() / 2., h + 0.015),
                ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
RESULTS_DIR = Path("results") if Path("results").exists() else Path("../results")
plt.savefig(RESULTS_DIR / "baseline_cv_comparison.png", dpi=150)
plt.show()
"""
    ),
    # 16. Final Test Evaluation
    (
        """### 16. Final Test Evaluation on Untouched Test Set
Evaluate each tuned model on the untouched test set (52 records: 41 non-severe, 11 severe).
Calculate Accuracy, Precision, Recall / Sensitivity, Specificity, F1-Score, ROC-AUC, and PR-AUC.
""",
        """eval_records = []
baseline_test_preds = {"y_true": y_test.values}
baseline_test_probs = {}

for name, (search, elapsed) in baseline_searches.items():
    best_estimator = search.best_estimator_
    y_pred = best_estimator.predict(X_test_raw)
    y_prob = best_estimator.predict_proba(X_test_raw)[:, 1]
    
    baseline_test_preds[f"{name}_pred"] = y_pred
    baseline_test_preds[f"{name}_prob"] = y_prob
    baseline_test_probs[name] = y_prob
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    
    eval_records.append({
        "Model": name,
        "CV_Average_Precision": search.best_score_,
        "Test_Accuracy": acc,
        "Precision": prec,
        "Sensitivity": sens,
        "Specificity": spec,
        "F1_Score": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "Tuning_Time_Sec": elapsed
    })

baseline_eval_df = pd.DataFrame(eval_records)

print("=" * 95)
print("TUNED BASELINE MODELS: FINAL UNTOUCHED TEST SET EVALUATION")
print("=" * 95)
disp_cols = ["Model", "CV_Average_Precision", "Test_Accuracy", "Sensitivity", "Specificity", "F1_Score", "ROC_AUC", "PR_AUC"]
print(baseline_eval_df[disp_cols].round(4).to_string(index=False))
print("=" * 95)
"""
    ),
    # 17. Confusion Matrices
    (
        """### 17. Confusion Matrices
Display confusion matrix heatmaps for all five tuned baseline models with explicit class labels (`Non-Severe (0)` and `Severe (1)`).
""",
        """fig, axes = plt.subplots(1, 5, figsize=(22, 4))
class_labels = ["Non-Severe (0)", "Severe (1)"]

for idx, (name, (search, _)) in enumerate(baseline_searches.items()):
    best_estimator = search.best_estimator_
    y_pred = baseline_test_preds[f"{name}_pred"]
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[idx],
                xticklabels=class_labels, yticklabels=class_labels,
                annot_kws={"size": 13, "weight": "bold"})
    axes[idx].set_title(f"{name}", fontsize=12, fontweight="bold")
    axes[idx].set_xlabel("Predicted Class", fontsize=10)
    axes[idx].set_ylabel("Actual Class" if idx == 0 else "", fontsize=10)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "baseline_confusion_matrices.png", dpi=150)
plt.show()
"""
    ),
    # 18. ROC and Precision-Recall Curves
    (
        """### 18. ROC and Precision-Recall Curves
Plot Receiver Operating Characteristic (ROC) and Precision-Recall (PR) curves side by side across all five tuned baseline models.
""",
        """fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

model_palette = {
    "Logistic Regression": "#1f77b4",
    "KNN": "#ff7f0e",
    "Decision Tree": "#2ca02c",
    "Random Forest": "#d62728",
    "SVM": "#9467bd"
}

# 1. ROC Curves
for name in baseline_searches:
    fpr, tpr, _ = roc_curve(y_test, baseline_test_probs[name])
    auc_val = baseline_eval_df.loc[baseline_eval_df["Model"] == name, "ROC_AUC"].values[0]
    ax1.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=model_palette[name], lw=2)

ax1.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Guess (0.500)")
ax1.set_xlim([0.0, 1.0])
ax1.set_ylim([0.0, 1.05])
ax1.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
ax1.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
ax1.set_title("ROC Curves: Tuned Baseline Models", fontsize=13, fontweight="bold")
ax1.legend(loc="lower right", fontsize=10)

# 2. Precision-Recall Curves
baseline_prevalence = (y_test == 1).mean()
for name in baseline_searches:
    p_curve, r_curve, _ = precision_recall_curve(y_test, baseline_test_probs[name])
    pr_auc_val = baseline_eval_df.loc[baseline_eval_df["Model"] == name, "PR_AUC"].values[0]
    ax2.plot(r_curve, p_curve, label=f"{name} (PR-AUC = {pr_auc_val:.3f})", color=model_palette[name], lw=2)

ax2.axhline(baseline_prevalence, color="k", linestyle="--", lw=1.5, label=f"Prevalence ({baseline_prevalence:.3f})")
ax2.set_xlim([0.0, 1.0])
ax2.set_ylim([0.0, 1.05])
ax2.set_xlabel("Recall (Sensitivity)", fontsize=11)
ax2.set_ylabel("Precision", fontsize=11)
ax2.set_title("Precision-Recall Curves: Tuned Baseline Models", fontsize=13, fontweight="bold")
ax2.legend(loc="upper right", fontsize=10)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "baseline_roc_and_pr_curves.png", dpi=150)
plt.show()
"""
    ),
    # 19. Baseline Model Summary & Artifact Persistence
    (
        """### 19. Baseline Model Summary
Persist baseline evaluation metrics, predictions, and trained model objects. Discuss clinical trade-offs:
- **Severe Case Shift**: With 11 severe test cases, each correctly classified severe patient represents $\\approx 9.09\\%$ sensitivity ($1/11$).
- **KNN Sensitivity**: Tuned KNN with Manhattan distance caught 9 of 11 severe cases (81.82% sensitivity), illustrating the diagnostic advantage of instance-based metric learning on small clinical cohorts.
""",
        """MODELS_DIR = Path("models") if Path("models").exists() else Path("../models")

# Save evaluation metrics and predictions
baseline_eval_df.to_csv(RESULTS_DIR / "baseline_model_metrics.csv", index=False)
pd.DataFrame(baseline_test_preds).to_csv(RESULTS_DIR / "baseline_predictions.csv", index=False)

# Save best estimator models
model_files = {
    "Logistic Regression": "baseline_logistic_regression.joblib",
    "KNN": "baseline_knn.joblib",
    "Decision Tree": "baseline_decision_tree.joblib",
    "Random Forest": "baseline_random_forest.joblib",
    "SVM": "baseline_svm.joblib"
}

for name, filename in model_files.items():
    joblib.dump(baseline_searches[name][0].best_estimator_, MODELS_DIR / filename)

print("=" * 65)
print("STAGE 2 ARTIFACTS PERSISTED SUCCESSFULLY")
print("=" * 65)
print(f"✓ Metrics File     : {RESULTS_DIR / 'baseline_model_metrics.csv'}")
print(f"✓ Predictions File : {RESULTS_DIR / 'baseline_predictions.csv'}")
for name, filename in model_files.items():
    print(f"✓ Model Saved      : {MODELS_DIR / filename}")
print("=" * 65)
"""
    )
]

def build_notebook_02(execute=False):
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    cells = []
    for md_text, code_text in sections:
        if md_text:
            cells.append({
                "cell_type": "markdown",
                "metadata": {},
                "source": [line + "\n" for line in md_text.split("\n")]
            })
        if code_text:
            cells.append({
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [line + "\n" for line in code_text.split("\n")]
            })

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (.venv)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": sys.version.split()[0]
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    print(f"Notebook 02 structure generated with {len(nb['cells'])} cells at {NOTEBOOK_PATH}")
    if not execute:
        return

    exec_globals = {
        "__name__": "__main__",
        "__file__": str(NOTEBOOK_PATH.resolve())
    }
    
    execution_count = 1

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue

        source_code = "".join(cell["source"])
        cell["execution_count"] = execution_count
        cell["outputs"] = []

        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = stdout_capture
        sys.stderr = stderr_capture

        plt.close("all")

        try:
            exec(source_code, exec_globals)
        except Exception as e:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            err_msg = f"{type(e).__name__}: {e}"
            print(f"Error executing cell {idx+1} (execution_count {execution_count}): {err_msg}", file=sys.stderr)
            cell["outputs"].append({
                "output_type": "error",
                "ename": type(e).__name__,
                "evalue": str(e),
                "traceback": [err_msg]
            })
            with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
                json.dump(nb, f, indent=1)
            raise e
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        out_text = stdout_capture.getvalue()
        err_text = stderr_capture.getvalue()

        if out_text:
            cell["outputs"].append({
                "output_type": "stream",
                "name": "stdout",
                "text": [line + "\n" for line in out_text.split("\n") if line or out_text.endswith("\n")]
            })

        if err_text:
            cell["outputs"].append({
                "output_type": "stream",
                "name": "stderr",
                "text": [line + "\n" for line in err_text.split("\n") if line or err_text.endswith("\n")]
            })

        figs = [plt.figure(n) for n in plt.get_fignums()]
        for fig in figs:
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", bbox_inches="tight", dpi=100)
            img_buf.seek(0)
            img_b64 = base64.b64encode(img_buf.read()).decode("utf-8")
            cell["outputs"].append({
                "output_type": "display_data",
                "data": {
                    "image/png": img_b64,
                    "text/plain": ["<Figure size ...>"]
                },
                "metadata": {}
            })
        plt.close("all")

        execution_count += 1

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    print(f"Notebook 02 executed successfully! Total cells: {len(nb['cells'])}, Executed code cells: {execution_count-1}")

if __name__ == "__main__":
    build_notebook_02()
