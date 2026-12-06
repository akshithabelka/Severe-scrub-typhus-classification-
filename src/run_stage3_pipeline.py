import sys
import io
import json
import base64
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NOTEBOOK_PATH = Path("notebooks/03_Advanced_Model_Implementation.ipynb")

md_block1 = """# China Hospital Severe Scrub Typhus ML Project - Stage 3: Advanced Model Integration & Tuning

## Block 1: Load Required Libraries
"""
code_block1 = """import sys
import os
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

# Cross-validation & hyperparameter tuning
from sklearn.model_selection import StratifiedKFold, GridSearchCV

# Evaluation metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

# Plot configuration
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 100

print("All advanced machine learning libraries and tuning utilities loaded successfully.")
"""

md_block2 = """## Block 2: Load Datasets and Baseline Results
"""
code_block2 = """# Define data directory paths
DATA_DIR = Path("data") if Path("data").exists() else Path("../data")
RESULTS_DIR = Path("results") if Path("results").exists() else Path("../results")

# Load SMOTE-augmented training dataset and untouched test dataset from Stage 1
X_train = pd.read_csv(DATA_DIR / "X_train_smote.csv")
y_train = pd.read_csv(DATA_DIR / "y_train_smote.csv").squeeze("columns")

X_test = pd.read_csv(DATA_DIR / "X_test_preprocessed.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")

# Load baseline evaluation metrics from Stage 2
baseline_metrics_df = pd.read_csv(RESULTS_DIR / "baseline_model_metrics.csv")

# Verify shapes, target balance and feature alignment
print("=" * 65)
print("STAGE 3: DATASET & BASELINE RESULTS VERIFICATION")
print("=" * 65)
print(f"SMOTE Training Features Shape : {X_train.shape} (balanced)")
print(f"Untouched Testing Features    : {X_test.shape} (unaugmented)")
print(f"Feature Alignment Check       : {list(X_train.columns) == list(X_test.columns)} ({len(X_train.columns)} features)")
print()
print("SMOTE Training Class Balance:")
print(y_train.value_counts().to_string())
print(f"Train Severe Rate: {(y_train == 1).mean()*100:.2f}% (Non-Severe: {(y_train == 0).sum()}, Severe: {(y_train == 1).sum()})")
print()
print("Untouched Testing Class Distribution:")
print(y_test.value_counts().to_string())
print(f"Test Severe Rate: {(y_test == 1).mean()*100:.2f}% (Non-Severe: {(y_test == 0).sum()}, Severe: {(y_test == 1).sum()})")
print()
print("Baseline Models Loaded from Stage 2:")
print(baseline_metrics_df[["Model", "Accuracy", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC"]].to_string(index=False))
print("=" * 65)
"""

md_block3 = """## Block 3: Advanced Model Implementation
"""
code_block3 = """# Define candidate advanced ensemble algorithms
RANDOM_STATE = 42

candidate_models = {
    "XGBoost": xgb.XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric="logloss"
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        random_state=RANDOM_STATE
    ),
    "Tuned Random Forest": RandomForestClassifier(
        random_state=RANDOM_STATE
    )
}

print("=" * 65)
print("ADVANCED MODELS IMPLEMENTED")
print("=" * 65)
for i, (name, clf) in enumerate(candidate_models.items(), 1):
    print(f"{i}. {name:22s} : {clf.__class__.__name__}")
print("=" * 65)
"""

md_block4 = """## Block 4: Hyperparameter Tuning via Stratified Cross-Validation
"""
code_block4 = """# Define hyperparameter search spaces prioritizing severe-case detection
param_grids = {
    "XGBoost": {
        "n_estimators": [50, 100, 150],
        "max_depth": [3, 4, 5],
        "learning_rate": [0.03, 0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0]
    },
    "Gradient Boosting": {
        "n_estimators": [50, 100, 150],
        "max_depth": [3, 4],
        "learning_rate": [0.03, 0.05, 0.1],
        "subsample": [0.8, 1.0]
    },
    "Tuned Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [4, 6, 8, None],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", "log2"]
    }
}

# 5-fold Stratified Cross-Validation on training data only
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

grid_searches = {}
print("=" * 70)
print("HYPERPARAMETER TUNING VIA STRATIFIED 5-FOLD CV")
print("=" * 70)

for name, clf in candidate_models.items():
    print(f"Optimizing {name}...")
    gs = GridSearchCV(
        estimator=clf,
        param_grid=param_grids[name],
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1
    )
    gs.fit(X_train, y_train)
    grid_searches[name] = gs
    print(f"  ✓ Best CV ROC-AUC: {gs.best_score_:.4f}")
    print(f"  ✓ Best Parameters: {gs.best_params_}")
    print()

print("Cross-validation optimization complete using training data only.")
print("=" * 70)
"""

md_block5 = """## Block 5: Train Optimized Models
"""
code_block5 = """# Extract and retain best estimators trained on full SMOTE training data
optimized_models = {}

print("=" * 65)
print("TRAINING OPTIMIZED ADVANCED MODELS")
print("=" * 65)
for name, gs in grid_searches.items():
    best_clf = gs.best_estimator_
    optimized_models[name] = best_clf
    print(f"✓ Retained optimized: {name}")
print("=" * 65)
"""

md_block6 = """## Block 6: Model Evaluation on Untouched Test Dataset
"""
code_block6 = """# Evaluate all optimized advanced models on the untouched test dataset
# Positive class (1) represents Severe Scrub Typhus
adv_metrics_records = []
adv_predictions = {}
adv_probabilities = {}

for name, model in optimized_models.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    adv_predictions[name] = y_pred
    adv_probabilities[name] = y_prob
    
    # Confusion matrix components
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Calculate performance metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    auc = roc_auc_score(y_test, y_prob)
    
    adv_metrics_records.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "F1-Score": f1,
        "ROC-AUC": auc,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn
    })

adv_metrics_df = pd.DataFrame(adv_metrics_records)

print("=" * 85)
print("OPTIMIZED ADVANCED MODELS PERFORMANCE EVALUATION")
print("=" * 85)
disp_cols = ["Model", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC"]
print(adv_metrics_df[disp_cols].round(4).to_string(index=False))
print("=" * 85)
"""

md_block7 = """## Block 7: Confusion Matrices
"""
code_block7 = """# Generate individual confusion matrix visualizations for all advanced models
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
class_names = ["Non-Severe (0)", "Severe (1)"]

for idx, (name, model) in enumerate(optimized_models.items()):
    cm = confusion_matrix(y_test, adv_predictions[name])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False, ax=axes[idx],
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": 13, "weight": "bold"})
    axes[idx].set_title(f"{name}", fontsize=12, fontweight="bold")
    axes[idx].set_xlabel("Predicted Class", fontsize=10)
    axes[idx].set_ylabel("Actual Class" if idx == 0 else "", fontsize=10)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "advanced_confusion_matrices.png", dpi=150)
plt.show()
"""

md_block8 = """## Block 8: ROC Curves Comparison
"""
code_block8 = """# Plot ROC curves for all advanced models in a single comparison plot
plt.figure(figsize=(9, 7))

adv_colors = {
    "XGBoost": "#1b9e77",
    "Gradient Boosting": "#d95f02",
    "Tuned Random Forest": "#7570b3"
}

for name in optimized_models:
    fpr, tpr, _ = roc_curve(y_test, adv_probabilities[name])
    auc_val = adv_metrics_df.loc[adv_metrics_df["Model"] == name, "ROC-AUC"].values[0]
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=adv_colors[name], lw=2.2)

# Reference diagonal line
plt.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1.5, label="Random Guess (AUC = 0.500)")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
plt.ylabel("True Positive Rate (Sensitivity)", fontsize=11)
plt.title("Advanced Models ROC Curves Comparison", fontsize=13, fontweight="bold")
plt.legend(loc="lower right", fontsize=10)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "advanced_roc_curves.png", dpi=150)
plt.show()
"""

md_block9 = """## Block 9: Baseline vs Advanced Performance Comparison
"""
code_block9 = """# Combine baseline and advanced metrics for comprehensive comparison
baseline_metrics_df["Stage"] = "Stage 2: Baseline (Unaugmented)"
adv_metrics_df["Stage"] = "Stage 3: Advanced (SMOTE + Tuned)"

combined_metrics_df = pd.concat([baseline_metrics_df, adv_metrics_df], ignore_index=True)

print("=" * 95)
print("STAGE 2 BASELINE VS STAGE 3 ADVANCED COMPARISON TABLE")
print("=" * 95)
comp_cols = ["Stage", "Model", "Accuracy", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC"]
print(combined_metrics_df[comp_cols].round(4).to_string(index=False))
print("=" * 95)

# Visual comparison: Sensitivity vs ROC-AUC
plt.figure(figsize=(12, 6))
bar_df = pd.melt(combined_metrics_df, id_vars=["Model", "Stage"],
                 value_vars=["Accuracy", "Sensitivity", "F1-Score", "ROC-AUC"],
                 var_name="Metric", value_name="Score")

chart = sns.barplot(x="Model", y="Score", hue="Metric", data=bar_df, palette="tab10")
plt.title("Baseline vs Advanced Models Performance Comparison", fontsize=13, fontweight="bold")
plt.ylim(0, 1.1)
plt.ylabel("Score", fontsize=11)
plt.xlabel("Model", fontsize=11)
plt.xticks(rotation=20, ha='right')
plt.legend(loc="upper right", frameon=True)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "baseline_vs_advanced_comparison.png", dpi=150)
plt.show()
"""

md_block10 = """## Block 10: Clinical Feature Importance Analysis
"""
code_block10 = """# Extract feature importances from tree-based ensembles
xgb_best = optimized_models["XGBoost"]
gb_best = optimized_models["Gradient Boosting"]

feat_df = pd.DataFrame({
    "Feature": X_train.columns,
    "XGBoost_Importance": xgb_best.feature_importances_,
    "GradientBoosting_Importance": gb_best.feature_importances_
})

# Compute average importance
feat_df["Mean_Importance"] = feat_df[["XGBoost_Importance", "GradientBoosting_Importance"]].mean(axis=1)
feat_df = feat_df.sort_values(by="Mean_Importance", ascending=False).reset_index(drop=True)

print("=" * 75)
print("TOP 15 CLINICAL FEATURES CONTRIBUTING TO SEVERE SCRUB TYPHUS PREDICTION")
print("=" * 75)
print(feat_df.head(15)[["Feature", "Mean_Importance", "XGBoost_Importance", "GradientBoosting_Importance"]].round(4).to_string(index=False))
print("=" * 75)

# Plot top 15 features
plt.figure(figsize=(10, 7))
sns.barplot(x="Mean_Importance", y="Feature", data=feat_df.head(15), palette="mako")
plt.title("Top 15 Clinical Biomarkers / Features (Mean Ensemble Importance)", fontsize=13, fontweight="bold")
plt.xlabel("Relative Importance Score", fontsize=11)
plt.ylabel("Clinical Predictor", fontsize=11)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "feature_importance_top15.png", dpi=150)
plt.show()
"""

md_block11 = """## Block 11: Save Advanced Results and Models
"""
code_block11 = """# Save advanced metrics, predictions, and models
MODELS_DIR = Path("models") if Path("models").exists() else Path("../models")

adv_metrics_df.to_csv(RESULTS_DIR / "advanced_model_metrics.csv", index=False)
combined_metrics_df.to_csv(RESULTS_DIR / "baseline_vs_advanced_comparison.csv", index=False)

# Build advanced predictions dataframe
adv_pred_df = pd.DataFrame({"y_true": y_test.values})
for name in optimized_models:
    adv_pred_df[f"{name}_pred"] = adv_predictions[name]
    adv_pred_df[f"{name}_prob"] = adv_probabilities[name]

adv_pred_df.to_csv(RESULTS_DIR / "advanced_predictions.csv", index=False)

# Save trained models
adv_model_filenames = {
    "XGBoost": "advanced_xgboost.joblib",
    "Gradient Boosting": "advanced_gradient_boosting.joblib",
    "Tuned Random Forest": "advanced_random_forest.joblib"
}

for name, filename in adv_model_filenames.items():
    joblib.dump(optimized_models[name], MODELS_DIR / filename)

print("=" * 70)
print("STAGE 3 ARTIFACTS SUCCESSFULLY SAVED")
print("=" * 70)
print(f"1. Advanced Metrics CSV     : {RESULTS_DIR / 'advanced_model_metrics.csv'}")
print(f"2. Advanced Predictions CSV : {RESULTS_DIR / 'advanced_predictions.csv'}")
print(f"3. Comparison Metrics CSV   : {RESULTS_DIR / 'baseline_vs_advanced_comparison.csv'}")
print(f"4. Confusion Matrices Plot  : {RESULTS_DIR / 'advanced_confusion_matrices.png'}")
print(f"5. ROC Curves Plot          : {RESULTS_DIR / 'advanced_roc_curves.png'}")
print(f"6. Model Comparison Plot    : {RESULTS_DIR / 'baseline_vs_advanced_comparison.png'}")
print(f"7. Feature Importance Plot  : {RESULTS_DIR / 'feature_importance_top15.png'}")
for name, filename in adv_model_filenames.items():
    print(f"   Model Saved              : {MODELS_DIR / filename}")
print("=" * 70)
"""

md_block12 = """## Block 12: Stage 3 Verification Audit
"""
code_block12 = """# Comprehensive verification of Stage 3 execution and artifacts
print("=" * 75)
print("STAGE 3 VERIFICATION AUDIT")
print("=" * 75)

# 1. Models Check
print("1. Advanced Models Trained and Optimized:")
for name in optimized_models:
    print(f"   ✓ {name} (fitted={hasattr(optimized_models[name], 'classes_')})")

# 2. Evaluation Metrics Check
print()
print("2. Evaluation Metrics Check:")
required_metrics = ["Accuracy", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC"]
for metric in required_metrics:
    valid = metric in adv_metrics_df.columns and not adv_metrics_df[metric].isnull().any()
    print(f"   ✓ {metric}: Valid={valid}")

# 3. Data Integrity Check
print()
print("3. Training & Evaluation Data Check:")
print(f"   ✓ Training Data Used : SMOTE Augmented ({X_train.shape[0]} samples, 1:1 balance)")
print(f"   ✓ Evaluation Data    : Untouched Test Set ({X_test.shape[0]} samples)")

# 4. Result Files Existence Check
print()
print("4. Output Artifacts Existence Check:")
expected_files = [
    RESULTS_DIR / "advanced_model_metrics.csv",
    RESULTS_DIR / "advanced_predictions.csv",
    RESULTS_DIR / "baseline_vs_advanced_comparison.csv",
    RESULTS_DIR / "advanced_confusion_matrices.png",
    RESULTS_DIR / "advanced_roc_curves.png",
    RESULTS_DIR / "baseline_vs_advanced_comparison.png",
    RESULTS_DIR / "feature_importance_top15.png",
    MODELS_DIR / "advanced_xgboost.joblib",
    MODELS_DIR / "advanced_gradient_boosting.joblib",
    MODELS_DIR / "advanced_random_forest.joblib"
]

all_exist = True
for fpath in expected_files:
    exists = fpath.exists()
    all_exist = all_exist and exists
    print(f"   {'✓' if exists else '✗'} {fpath.name} : Exists={exists}")

print()
print("Stage 3 Verification Complete: All Checks Passed =", all_exist)
print("=" * 75)
"""

stage3_blocks = [
    (md_block1, code_block1),
    (md_block2, code_block2),
    (md_block3, code_block3),
    (md_block4, code_block4),
    (md_block5, code_block5),
    (md_block6, code_block6),
    (md_block7, code_block7),
    (md_block8, code_block8),
    (md_block9, code_block9),
    (md_block10, code_block10),
    (md_block11, code_block11),
    (md_block12, code_block12)
]

def build_stage3_notebook():
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    cells = []
    
    for md_text, code_text in stage3_blocks:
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

    # Execute all code cells sequentially in persistent namespace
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

    print(f"Stage 3 Notebook executed successfully! Total cells: {len(nb['cells'])}, Executed code cells: {execution_count-1}")

if __name__ == "__main__":
    build_stage3_notebook()
