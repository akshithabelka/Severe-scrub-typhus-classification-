import sys
import io
import json
import base64
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NOTEBOOK_PATH = Path("notebooks/03_Advanced_Model_Implementation.ipynb")

sections = [
    # 1. Advanced Model Overview
    (
        r"""# China Hospital Severe Scrub Typhus ML Project
## Stage 3: Advanced Model Integration, Hyperparameter Tuning & Final Evaluation

### 1. Advanced Model Overview
This notebook implements, optimizes, and evaluates **advanced ensemble machine learning architectures**:
1. **XGBoost (Extreme Gradient Boosting)**: Regularized gradient boosted decision trees with second-order gradient optimization, column subsampling, and shrinkage.
2. **Gradient Boosting Classifier (Scikit-Learn)**: Forward stage-wise additive tree boosting minimizing binomial deviance.
3. **Random Forest (Tuned Ensemble)**: Bagged forest ensemble evaluated under identical resampling conditions for direct cross-paradigm comparison.

**Methodological Rigor**:
- **Zero Data Leakage**: Features are scaled and resampled strictly inside cross-validation training folds using `SMOTENC` within an `imblearn.pipeline.Pipeline`.
- **Primary Optimization Metric**: **Average Precision (PR-AUC)** is used as the primary CV objective to maximize minority severe scrub typhus detection.
- **Untouched Test Evaluation**: The pristine test set (52 patients: 41 non-severe, 11 severe) is evaluated strictly on the fitted best estimators without ever being resampled.
- **Fair Consolidated Comparison**: Direct evaluation against the 5 baseline models from Stage 2.
""",
        None
    ),
    # 2. Library Imports
    (
        r"""### 2. Library Imports
Import advanced modeling libraries (`xgboost`, `GradientBoostingClassifier`, `RandomForestClassifier`), pipeline components, cross-validation search tools, and evaluation metrics.
""",
        r"""%matplotlib inline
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

# Advanced model algorithms
import xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

# Pipeline and resampling
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTENC
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, OneHotEncoder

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

print("All advanced modeling libraries loaded successfully.")
print(f"Project paths initialized: DATA_DIR={DATA_DIR}, RESULTS_DIR={RESULTS_DIR}, MODELS_DIR={MODELS_DIR}")
"""
    ),
    # 3. Data Loading and Validation
    (
        r"""### 3. Data Loading and Validation
Load the raw unaugmented training split (`X_train_raw.csv`, `y_train.csv`) and the untouched test split (`X_test_raw.csv`, `y_test.csv`) along with Stage 2 baseline results.
""",
        r"""DATA_DIR = Path("data") if Path("data").exists() else Path("../data")
RESULTS_DIR = Path("results") if Path("results").exists() else Path("../results")

X_train_raw = pd.read_csv(DATA_DIR / "X_train_raw.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")

X_test_raw = pd.read_csv(DATA_DIR / "X_test_raw.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")

baseline_metrics_df = pd.read_csv(RESULTS_DIR / "baseline_model_metrics.csv")

required_baseline_cols = [
    "Model", "CV_Average_Precision", "Test_Accuracy", "Precision",
    "Sensitivity", "Specificity", "F1_Score", "ROC_AUC", "PR_AUC",
    "TP", "FP", "TN", "FN", "Tuning_Time_Sec"
]
missing_cols = [c for c in required_baseline_cols if c not in baseline_metrics_df.columns]
if missing_cols:
    raise ValueError(f"Baseline metrics CSV missing required columns: {missing_cols}")

print("=" * 65)
print("DATASET & BASELINE METRICS VERIFICATION")
print("=" * 65)
print(f"X_train_raw Shape : {X_train_raw.shape} (unaugmented, 31 features)")
print(f"y_train Shape     : {y_train.shape} (163 non-severe, 41 severe)")
print(f"X_test_raw Shape  : {X_test_raw.shape} (untouched test set)")
print(f"y_test Shape      : {y_test.shape} (41 non-severe, 11 severe)")
print(f"Feature Alignment : {list(X_train_raw.columns) == list(X_test_raw.columns)}")
print(f"Baseline Metrics  : Validated ({len(baseline_metrics_df)} models loaded with all required columns)")
print()
print("Loaded Baseline Metrics from Stage 2:")
print(baseline_metrics_df[["Model", "CV_Average_Precision", "Test_Accuracy", "Sensitivity", "Specificity", "F1_Score", "ROC_AUC", "PR_AUC"]].round(4).to_string(index=False))
print("=" * 65)
"""
    ),
    # 4. Shared Preprocessing and Resampling Pipeline
    (
        r"""### 4. Shared Preprocessing and Resampling Pipeline
Define the exact same leakage-free pipeline used in Stage 2 to ensure fair, unbiased model comparison:
- Numerical features (19 lab measurements) scaled via `RobustScaler` inside folds.
- Categorical features (12 features) preserved as discrete during `SMOTENC` resampling.
- Season feature (index 19) one-hot encoded post-resampling.
""",
        r"""num_cols = [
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

cat_indices = list(range(len(num_cols), len(num_cols) + len(cat_cols)))

def make_advanced_pipeline(classifier):
    pre_resample = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), num_cols),
            ("cat", "passthrough", cat_cols)
        ],
        remainder="drop"
    )
    smotenc = SMOTENC(categorical_features=cat_indices, random_state=42)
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

print(f"Shared pipeline initialized: 19 continuous features + 12 categorical features (indices {cat_indices[0]}..{cat_indices[-1]}).")
"""
    ),
    # 5. Cross-Validation Strategy
    (
        r"""### 5. Cross-Validation Strategy
Configure **Stratified 5-Fold Cross-Validation** (`random_state=42`) using **Average Precision (PR-AUC)** as the primary selection metric, with refit enabled on the full training set.
""",
        r"""RANDOM_STATE = 42

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING_METRIC = "average_precision"

print("=" * 65)
print("CROSS-VALIDATION CONFIGURATION")
print("=" * 65)
print("Folds           : 5-Fold Stratified Cross-Validation")
print("Primary Metric  : Average Precision (PR-AUC)")
print("Leakage Defense : Scaler + SMOTENC fitted strictly inside training folds")
print("=" * 65)
"""
    ),
    # 6. XGBoost Tuning
    (
        r"""### 6. XGBoost Tuning
Optimize XGBoost across key boosting hyperparameters:
- `n_estimators`: [50, 100]
- `max_depth`: [3, 4]
- `learning_rate`: [0.03, 0.05, 0.1]
- `subsample`: [0.8, 1.0]
- `colsample_bytree`: [0.8, 1.0]
""",
        r"""t0 = time.time()
xgb_pipe = make_advanced_pipeline(xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss"))
xgb_grid = {
    "clf__n_estimators": [50, 100],
    "clf__max_depth": [3, 4],
    "clf__learning_rate": [0.03, 0.05, 0.1],
    "clf__subsample": [0.8, 1.0],
    "clf__colsample_bytree": [0.8, 1.0]
}

xgb_search = GridSearchCV(xgb_pipe, xgb_grid, cv=cv, scoring=SCORING_METRIC, n_jobs=-1, refit=True)
xgb_search.fit(X_train_raw, y_train)
xgb_time = time.time() - t0

print("=" * 65)
print("XGBOOST TUNING RESULTS")
print("=" * 65)
print(f"Tuning Duration        : {xgb_time:.2f} seconds")
print(f"Best CV Avg Precision  : {xgb_search.best_score_:.4f}")
print("Best Hyperparameters   :")
for param, val in xgb_search.best_params_.items():
    print(f"  - {param}: {val}")
print("=" * 65)
"""
    ),
    # 7. Gradient Boosting Tuning
    (
        r"""### 7. Gradient Boosting Tuning
Optimize Scikit-Learn's Gradient Boosting Classifier:
- `n_estimators`: [50, 100]
- `max_depth`: [3, 4]
- `learning_rate`: [0.03, 0.05, 0.1]
- `subsample`: [0.8, 1.0]
""",
        r"""t0 = time.time()
gb_pipe = make_advanced_pipeline(GradientBoostingClassifier(random_state=RANDOM_STATE))
gb_grid = {
    "clf__n_estimators": [50, 100],
    "clf__max_depth": [3, 4],
    "clf__learning_rate": [0.03, 0.05, 0.1],
    "clf__subsample": [0.8, 1.0]
}

gb_search = GridSearchCV(gb_pipe, gb_grid, cv=cv, scoring=SCORING_METRIC, n_jobs=-1, refit=True)
gb_search.fit(X_train_raw, y_train)
gb_time = time.time() - t0

print("=" * 65)
print("GRADIENT BOOSTING TUNING RESULTS")
print("=" * 65)
print(f"Tuning Duration        : {gb_time:.2f} seconds")
print(f"Best CV Avg Precision  : {gb_search.best_score_:.4f}")
print("Best Hyperparameters   :")
for param, val in gb_search.best_params_.items():
    print(f"  - {param}: {val}")
print("=" * 65)
"""
    ),
    # 8. Random Forest Tuning
    (
        r"""### 8. Advanced Tuned Random Forest Optimization
Optimize Advanced Random Forest using an expanded, scientifically justified hyperparameter search space to explore deeper aggregation, leaf smoothing, and alternative impurity criteria beyond baseline settings:
- `n_estimators`: [100, 200] (Explores higher ensemble capacity and tree diversity)
- `max_depth`: [4, 6, 8, None] (Tests bounded regularization vs unconstrained tree growth)
- `min_samples_split`: [2, 5] (Internal node split threshold)
- `min_samples_leaf`: [1, 2, 4] (Smooths leaf prediction variance to prevent single-instance overfitting)
- `criterion`: ["gini", "entropy"] (Compares Gini impurity reduction vs Shannon information gain)
- `class_weight`: ["balanced", "balanced_subsample"] (Evaluates global vs bootstrap-level cost-sensitive reweighting)
""",
        r"""t0 = time.time()
rf_pipe = make_advanced_pipeline(RandomForestClassifier(random_state=RANDOM_STATE))
rf_grid = {
    "clf__n_estimators": [100, 200],
    "clf__max_depth": [4, 6, 8, None],
    "clf__min_samples_split": [2, 5],
    "clf__min_samples_leaf": [1, 2, 4],
    "clf__criterion": ["gini", "entropy"],
    "clf__class_weight": ["balanced", "balanced_subsample"]
}

rf_search = GridSearchCV(rf_pipe, rf_grid, cv=cv, scoring=SCORING_METRIC, n_jobs=-1, refit=True)
rf_search.fit(X_train_raw, y_train)
rf_time = time.time() - t0

print("=" * 65)
print("ADVANCED TUNED RANDOM FOREST RESULTS")
print("=" * 65)
print(f"Tuning Duration        : {rf_time:.2f} seconds")
print(f"Best CV Avg Precision  : {rf_search.best_score_:.4f}")
print("Best Hyperparameters   :")
for param, val in rf_search.best_params_.items():
    print(f"  - {param}: {val}")
print("=" * 65)
"""
    ),
    # 9. Best Parameters Summary
    (
        r"""### 9. Best Parameters Summary
Consolidate tuning times, optimal parameters, and cross-validation scores across the advanced ensemble models.
""",
        r"""advanced_searches = {
    "XGBoost": (xgb_search, xgb_time),
    "Gradient Boosting": (gb_search, gb_time),
    "Tuned Random Forest": (rf_search, rf_time)
}

adv_summary_rows = []
for name, (search, elapsed) in advanced_searches.items():
    adv_summary_rows.append({
        "Model": name,
        "CV_Average_Precision": round(search.best_score_, 4),
        "Tuning_Time_Sec": round(elapsed, 2),
        "Best_Parameters": str(search.best_params_)
    })

adv_params_df = pd.DataFrame(adv_summary_rows)
print("=" * 90)
print("ADVANCED HYPERPARAMETER TUNING SUMMARY")
print("=" * 90)
for idx, row in adv_params_df.iterrows():
    print(f"[{row['Model']}] (CV PR-AUC: {row['CV_Average_Precision']:.4f}, Time: {row['Tuning_Time_Sec']}s)")
    print(f"  -> {row['Best_Parameters']}")
    print()
print("=" * 90)
"""
    ),
    # 10. Cross-Validation Comparison
    (
        r"""### 10. Cross-Validation Comparison
Compare advanced models based on their cross-validation Average Precision performance.
""",
        r"""plt.figure(figsize=(8, 4.5))
ax = sns.barplot(x="Model", y="CV_Average_Precision", data=adv_params_df, palette="Greens_d")
plt.title("Advanced Models: 5-Fold Stratified CV Average Precision", fontsize=13, fontweight="bold")
plt.ylabel("CV PR-AUC (Average Precision)")
plt.ylim(0, 0.8)

for p in ax.patches:
    h = p.get_height()
    ax.annotate(f"{h:.4f}", (p.get_x() + p.get_width() / 2., h + 0.015),
                ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
RESULTS_DIR = Path("results") if Path("results").exists() else Path("../results")
plt.savefig(RESULTS_DIR / "advanced_cv_comparison.png", dpi=150)
plt.show()
"""
    ),
    # 11. Final Test Evaluation
    (
        r"""### 11. Final Test Evaluation on Untouched Test Set
Evaluate each advanced model on the untouched test set (52 records: 41 non-severe, 11 severe).
Calculate Accuracy, Precision, Recall / Sensitivity, Specificity, F1-Score, ROC-AUC, and PR-AUC.
""",
        r"""adv_eval_records = []
adv_test_preds = {"y_true": y_test.values}
adv_test_probs = {}

for name, (search, elapsed) in advanced_searches.items():
    best_estimator = search.best_estimator_
    y_pred = best_estimator.predict(X_test_raw)
    y_prob = best_estimator.predict_proba(X_test_raw)[:, 1]
    
    adv_test_preds[f"{name}_pred"] = y_pred
    adv_test_preds[f"{name}_prob"] = y_prob
    adv_test_probs[name] = y_prob
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    
    adv_eval_records.append({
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

adv_eval_df = pd.DataFrame(adv_eval_records)

print("=" * 95)
print("ADVANCED MODELS: FINAL UNTOUCHED TEST SET EVALUATION")
print("=" * 95)
disp_cols = ["Model", "CV_Average_Precision", "Test_Accuracy", "Sensitivity", "Specificity", "F1_Score", "ROC_AUC", "PR_AUC"]
print(adv_eval_df[disp_cols].round(4).to_string(index=False))
print("=" * 95)
"""
    ),
    # 12. Confusion Matrices
    (
        r"""### 12. Confusion Matrices
Display confusion matrix heatmaps for all advanced models with explicit class labels (`Non-Severe (0)` and `Severe (1)`).
""",
        r"""fig, axes = plt.subplots(1, 3, figsize=(15, 4))
class_labels = ["Non-Severe (0)", "Severe (1)"]

for idx, (name, (search, _)) in enumerate(advanced_searches.items()):
    best_estimator = search.best_estimator_
    y_pred = adv_test_preds[f"{name}_pred"]
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False, ax=axes[idx],
                xticklabels=class_labels, yticklabels=class_labels,
                annot_kws={"size": 13, "weight": "bold"})
    axes[idx].set_title(f"{name}", fontsize=12, fontweight="bold")
    axes[idx].set_xlabel("Predicted Class", fontsize=10)
    axes[idx].set_ylabel("Actual Class" if idx == 0 else "", fontsize=10)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "advanced_confusion_matrices.png", dpi=150)
plt.show()
"""
    ),
    # 13. Feature Importance
    (
        r"""### 13. Clinical Feature Importance Analysis
Extract and analyze the relative importance of clinical predictors from the tree-based ensemble models.
Feature names follow the exact post-preprocessing transformation layout:
1. 19 continuous laboratory and clinical features (indices 0 to 18)
2. 3 one-hot encoded seasonal indicators (indices 19 to 21)
3. 11 binary clinical signs (indices 22 to 32)

**Methodological Note**:
- **XGBoost** reports **Mean Split Gain** (average gain across tree splits).
- **Gradient Boosting** and **Random Forest** report **Mean Decrease in Impurity (MDI / Gini / Entropy)**.
Because these represent fundamentally distinct mathematical metrics, model-specific rankings are reported individually. Any combined average is designated explicitly as an informal heuristic.
""",
        r"""# Reconstruct exact feature names in pipeline transformation order
fitted_pipe = xgb_search.best_estimator_
season_ohe = fitted_pipe.named_steps["post_resample"].named_transformers_["season_ohe"]
season_feature_names = season_ohe.get_feature_names_out(["season"]).tolist()
bin_cols_only = [c for c in cat_cols if c != 'The season of onset(spring,summer.autumn,winter)']
final_feature_names = num_cols + season_feature_names + bin_cols_only

# Extract feature importances
xgb_clf = xgb_search.best_estimator_.named_steps["clf"]
gb_clf = gb_search.best_estimator_.named_steps["clf"]
rf_clf = rf_search.best_estimator_.named_steps["clf"]

feat_df = pd.DataFrame({
    "Feature": final_feature_names,
    "XGBoost_Gain": xgb_clf.feature_importances_,
    "GradientBoosting_MDI": gb_clf.feature_importances_,
    "RandomForest_MDI": rf_clf.feature_importances_
})

# Explicit heuristic combination
feat_df["Ensemble_Mean_Heuristic"] = feat_df[["XGBoost_Gain", "GradientBoosting_MDI", "RandomForest_MDI"]].mean(axis=1)

print("=" * 80)
print("MODEL-SPECIFIC CLINICAL FEATURE IMPORTANCE RANKINGS")
print("=" * 80)
print("\n--- 1. XGBOOST TOP 10 (Mean Split Gain) ---")
print(feat_df.sort_values(by="XGBoost_Gain", ascending=False)[["Feature", "XGBoost_Gain"]].head(10).round(4).to_string(index=False))

print("\n--- 2. GRADIENT BOOSTING TOP 10 (Mean Decrease in Impurity) ---")
print(feat_df.sort_values(by="GradientBoosting_MDI", ascending=False)[["Feature", "GradientBoosting_MDI"]].head(10).round(4).to_string(index=False))

print("\n--- 3. ADVANCED TUNED RANDOM FOREST TOP 10 (Mean Decrease in Impurity) ---")
print(feat_df.sort_values(by="RandomForest_MDI", ascending=False)[["Feature", "RandomForest_MDI"]].head(10).round(4).to_string(index=False))

print("\n" + "=" * 80)
print("TOP 15 CLINICAL FEATURES (ENSEMBLE MEAN HEURISTIC COMPARISON)")
print("=" * 80)
print(feat_df.sort_values(by="Ensemble_Mean_Heuristic", ascending=False)[["Feature", "XGBoost_Gain", "GradientBoosting_MDI", "RandomForest_MDI", "Ensemble_Mean_Heuristic"]].head(15).round(4).to_string(index=False))
print("=" * 80)

# Model-specific 3-panel visual analysis
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

top_xgb = feat_df.sort_values(by="XGBoost_Gain", ascending=True).tail(10)
axes[0].barh(top_xgb["Feature"], top_xgb["XGBoost_Gain"], color="#1b9e77")
axes[0].set_title("XGBoost (Mean Split Gain)", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Relative Gain", fontsize=10)

top_gb = feat_df.sort_values(by="GradientBoosting_MDI", ascending=True).tail(10)
axes[1].barh(top_gb["Feature"], top_gb["GradientBoosting_MDI"], color="#d95f02")
axes[1].set_title("Gradient Boosting (MDI)", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Mean Decrease in Impurity", fontsize=10)

top_rf = feat_df.sort_values(by="RandomForest_MDI", ascending=True).tail(10)
axes[2].barh(top_rf["Feature"], top_rf["RandomForest_MDI"], color="#7570b3")
axes[2].set_title("Random Forest (Tuned MDI)", fontsize=11, fontweight="bold")
axes[2].set_xlabel("Mean Decrease in Impurity", fontsize=10)

plt.suptitle("Model-Specific Clinical Biomarker Importances (Top 10 Predictors)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "feature_importance_top15.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    # 14. ROC and Precision-Recall Curves
    (
        r"""### 14. ROC and Precision-Recall Curves
Plot Receiver Operating Characteristic (ROC) and Precision-Recall (PR) curves side by side for all advanced ensemble models.
""",
        r"""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

adv_palette = {
    "XGBoost": "#1b9e77",
    "Gradient Boosting": "#d95f02",
    "Tuned Random Forest": "#7570b3"
}

# 1. ROC Curves
for name in advanced_searches:
    fpr, tpr, _ = roc_curve(y_test, adv_test_probs[name])
    auc_val = adv_eval_df.loc[adv_eval_df["Model"] == name, "ROC_AUC"].values[0]
    ax1.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=adv_palette[name], lw=2)

ax1.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Guess (0.500)")
ax1.set_xlim([0.0, 1.0])
ax1.set_ylim([0.0, 1.05])
ax1.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
ax1.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
ax1.set_title("ROC Curves: Advanced Ensemble Models", fontsize=13, fontweight="bold")
ax1.legend(loc="lower right", fontsize=10)

# 2. Precision-Recall Curves
prevalence = (y_test == 1).mean()
for name in advanced_searches:
    p_curve, r_curve, _ = precision_recall_curve(y_test, adv_test_probs[name])
    pr_auc_val = adv_eval_df.loc[adv_eval_df["Model"] == name, "PR_AUC"].values[0]
    ax2.plot(r_curve, p_curve, label=f"{name} (PR-AUC = {pr_auc_val:.3f})", color=adv_palette[name], lw=2)

ax2.axhline(prevalence, color="k", linestyle="--", lw=1.5, label=f"Prevalence ({prevalence:.3f})")
ax2.set_xlim([0.0, 1.0])
ax2.set_ylim([0.0, 1.05])
ax2.set_xlabel("Recall (Sensitivity)", fontsize=11)
ax2.set_ylabel("Precision", fontsize=11)
ax2.set_title("Precision-Recall Curves: Advanced Ensemble Models", fontsize=13, fontweight="bold")
ax2.legend(loc="upper right", fontsize=10)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "advanced_roc_and_pr_curves.png", dpi=150)
plt.show()
"""
    ),
    # 15. Advanced Model Summary & Consolidated 8-Model Comparison
    (
        r"""### 15. Advanced Model Summary & Consolidated Final Model Comparison
Build a unified comparative performance table comparing all **eight tuned models** (5 baseline + 3 advanced) evaluated under identical, leakage-free conditions on the untouched test dataset.
""",
        r"""# Prepare consolidated metrics table
base_df = baseline_metrics_df.copy()
base_df["Paradigm"] = "Baseline"
base_df["Model"] = base_df["Model"].replace({"Random Forest": "Random Forest (Baseline)"})

adv_df = adv_eval_df.copy()
adv_df["Paradigm"] = "Advanced Ensemble"
adv_df["Model"] = adv_df["Model"].replace({"Tuned Random Forest": "Random Forest (Advanced Tuned)"})

# Combine all 8 models for full comparative audit
combined_models_df = pd.concat([base_df, adv_df], ignore_index=True)

# Reorder columns
consolidated_cols = [
    "Paradigm", "Model", "CV_Average_Precision", "Test_Accuracy", "Precision",
    "Sensitivity", "Specificity", "F1_Score", "ROC_AUC", "PR_AUC", "Tuning_Time_Sec"
]

consolidated_table = combined_models_df[consolidated_cols].sort_values(by="PR_AUC", ascending=False).reset_index(drop=True)

print("=" * 105)
print("CONSOLIDATED COMPARATIVE EVALUATION TABLE (ALL 8 TUNED MODELS ON UNTOUCHED TEST SET)")
print("=" * 105)
print(consolidated_table.round(4).to_string(index=False))
print("=" * 105)

# Save consolidated results and models
MODELS_DIR = Path("models") if Path("models").exists() else Path("../models")

adv_eval_df.to_csv(RESULTS_DIR / "advanced_model_metrics.csv", index=False)
pd.DataFrame(adv_test_preds).to_csv(RESULTS_DIR / "advanced_predictions.csv", index=False)
consolidated_table.to_csv(RESULTS_DIR / "baseline_vs_advanced_comparison.csv", index=False)

# Save fitted advanced models
joblib.dump(xgb_search.best_estimator_, MODELS_DIR / "advanced_xgboost.joblib")
joblib.dump(gb_search.best_estimator_, MODELS_DIR / "advanced_gradient_boosting.joblib")
joblib.dump(rf_search.best_estimator_, MODELS_DIR / "advanced_random_forest.joblib")

# Multi-metric comparative visualization
plt.figure(figsize=(14, 6))
chart_df = pd.melt(consolidated_table, id_vars=["Model", "Paradigm"],
                   value_vars=["Test_Accuracy", "Sensitivity", "Specificity", "F1_Score", "ROC_AUC", "PR_AUC"],
                   var_name="Metric", value_name="Score")

chart = sns.barplot(x="Model", y="Score", hue="Metric", data=chart_df, palette="tab10")
plt.title("Consolidated Performance Across All Tuned Models (Untouched Test Set)", fontsize=13, fontweight="bold")
plt.ylim(0, 1.1)
plt.ylabel("Score", fontsize=11)
plt.xlabel("Model Architecture", fontsize=11)
plt.xticks(rotation=20, ha='right')
plt.legend(loc="upper right", frameon=True)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "baseline_vs_advanced_comparison.png", dpi=150)
plt.show()

print("\n" + "=" * 70)
print("STAGE 3 ARTIFACTS PERSISTED SUCCESSFULLY")
print("=" * 70)
print(f"✓ Advanced Metrics CSV : {RESULTS_DIR / 'advanced_model_metrics.csv'}")
print(f"✓ Consolidated CSV     : {RESULTS_DIR / 'baseline_vs_advanced_comparison.csv'}")
print(f"✓ Predictions CSV      : {RESULTS_DIR / 'advanced_predictions.csv'}")
print(f"✓ Model Saved          : {MODELS_DIR / 'advanced_xgboost.joblib'}")
print(f"✓ Model Saved          : {MODELS_DIR / 'advanced_gradient_boosting.joblib'}")
print(f"✓ Model Saved          : {MODELS_DIR / 'advanced_random_forest.joblib'}")
print("=" * 70)
"""
    )
]

def build_notebook_03(execute=False):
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

    print(f"Notebook 03 structure generated with {len(nb['cells'])} cells at {NOTEBOOK_PATH}")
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

        print(f"Executing cell {idx+1}/{len(nb['cells'])} (Code Cell {execution_count})...")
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

    print(f"Notebook 03 executed successfully! Total cells: {len(nb['cells'])}, Executed code cells: {execution_count-1}")

if __name__ == "__main__":
    build_notebook_03()
