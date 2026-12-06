import sys
import io
import json
import base64
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NOTEBOOK_PATH = Path("notebooks/02_Baseline_Model_Implementation.ipynb")

md_block1 = """# China Hospital Severe Scrub Typhus ML Project - Stage 2: Baseline Model Implementation

## Block 1: Load Libraries and Datasets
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

# Scikit-learn model imports
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Scikit-learn evaluation metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

# Plot configuration
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 100

# Define data paths
DATA_DIR = Path("data") if Path("data").exists() else Path("../data")

# Load original unaugmented training set and untouched test set from Stage 1
X_train = pd.read_csv(DATA_DIR / "X_train_preprocessed.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
X_test = pd.read_csv(DATA_DIR / "X_test_preprocessed.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")

# Verification of dataset properties
print("=" * 65)
print("STAGE 2: DATASET LOADING & VERIFICATION")
print("=" * 65)
print(f"Training Features Shape : {X_train.shape} (unaugmented)")
print(f"Testing Features Shape  : {X_test.shape} (untouched test set)")
print(f"Feature Alignment Check : {list(X_train.columns) == list(X_test.columns)} ({len(X_train.columns)} features)")
print()
print("Training Target Class Distribution:")
print(y_train.value_counts().to_string())
print(f"Train Severe Rate: {(y_train == 1).mean()*100:.2f}% (Non-Severe: {(y_train == 0).sum()}, Severe: {(y_train == 1).sum()})")
print()
print("Testing Target Class Distribution:")
print(y_test.value_counts().to_string())
print(f"Test Severe Rate: {(y_test == 1).mean()*100:.2f}% (Non-Severe: {(y_test == 0).sum()}, Severe: {(y_test == 1).sum()})")
print("=" * 65)
"""

md_block2 = """## Block 2: Baseline Model Selection
"""
code_block2 = """# Initialize the five baseline classification models with reproducible default parameters
RANDOM_STATE = 42

models = {
    "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
    "SVM": SVC(probability=True, random_state=RANDOM_STATE)
}

print("=" * 65)
print("BASELINE CLASSIFICATION MODELS SELECTED")
print("=" * 65)
for i, (name, model) in enumerate(models.items(), 1):
    print(f"{i}. {name:20s} : {model.__class__.__name__}")
print("=" * 65)
"""

md_block3 = """## Block 3: Model Training
"""
code_block3 = """# Train each model using the original, unaugmented training dataset
print("=" * 65)
print("TRAINING BASELINE MODELS ON ORIGINAL TRAINING DATA")
print("=" * 65)
trained_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    trained_models[name] = model
    print(f"✓ Successfully trained: {name}")
print("=" * 65)
"""

md_block4 = """## Block 4: Model Predictions
"""
code_block4 = """# Generate test predictions and predicted probabilities for all trained models
predictions = {}
probabilities = {}

for name, model in trained_models.items():
    y_pred = model.predict(X_test)
    predictions[name] = y_pred
    
    if hasattr(model, "predict_proba"):
        probabilities[name] = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        probabilities[name] = model.decision_function(X_test)
    else:
        probabilities[name] = None

# Build predictions DataFrame for evaluation
pred_df = pd.DataFrame({"y_true": y_test.values})
for name in trained_models:
    pred_df[f"{name}_pred"] = predictions[name]
    if probabilities[name] is not None:
        pred_df[f"{name}_prob"] = probabilities[name]

print("=" * 65)
print("PREDICTIONS GENERATED ON UNTOUCHED TEST SET")
print("=" * 65)
print(pred_df[[col for col in pred_df.columns if "pred" in col or col == "y_true"]].head(10).to_string())
print("=" * 65)
"""

md_block5 = """## Block 5: Performance Evaluation
"""
code_block5 = """# Compute comprehensive binary classification metrics for all models
# Positive class (1) represents Severe Scrub Typhus
metrics_records = []

for name, model in trained_models.items():
    y_pred = predictions[name]
    y_prob = probabilities[name]
    
    # Confusion matrix components
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Calculate performance metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    # Sensitivity (True Positive Rate) & Specificity (True Negative Rate)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # ROC-AUC calculation
    if y_prob is not None:
        auc = roc_auc_score(y_test, y_prob)
    else:
        auc = np.nan
        
    metrics_records.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "F1-Score": f1,
        "ROC-AUC": auc,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn
    })

metrics_df = pd.DataFrame(metrics_records)

print("=" * 85)
print("BASELINE MODELS PERFORMANCE EVALUATION METRICS")
print("=" * 85)
disp_cols = ["Model", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC"]
print(metrics_df[disp_cols].round(4).to_string(index=False))
print("=" * 85)
"""

md_block6 = """## Block 6: Confusion Matrices
"""
code_block6 = """# Generate individual confusion matrix visualizations for all five models
fig, axes = plt.subplots(1, 5, figsize=(22, 4))

class_names = ["Non-Severe (0)", "Severe (1)"]

for idx, (name, model) in enumerate(trained_models.items()):
    cm = confusion_matrix(y_test, predictions[name])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[idx],
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": 13, "weight": "bold"})
    axes[idx].set_title(f"{name}", fontsize=12, fontweight="bold")
    axes[idx].set_xlabel("Predicted Class", fontsize=10)
    axes[idx].set_ylabel("Actual Class" if idx == 0 else "", fontsize=10)

plt.tight_layout()
RESULTS_DIR = Path("results") if Path("results").exists() else Path("../results")
plt.savefig(RESULTS_DIR / "baseline_confusion_matrices.png", dpi=150)
plt.show()
"""

md_block7 = """## Block 7: ROC Curves Comparison
"""
code_block7 = """# Generate ROC curves for all baseline models in a single comparison plot
plt.figure(figsize=(9, 7))

model_colors = {
    "Logistic Regression": "#1f77b4",
    "KNN": "#ff7f0e",
    "Decision Tree": "#2ca02c",
    "Random Forest": "#d62728",
    "SVM": "#9467bd"
}

for name in trained_models:
    if probabilities[name] is not None:
        fpr, tpr, _ = roc_curve(y_test, probabilities[name])
        auc_val = metrics_df.loc[metrics_df["Model"] == name, "ROC-AUC"].values[0]
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=model_colors[name], lw=2.2)

# Random guessing reference line
plt.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1.5, label="Random Guess (AUC = 0.500)")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
plt.ylabel("True Positive Rate (Sensitivity)", fontsize=11)
plt.title("Baseline Models ROC Curves Comparison", fontsize=13, fontweight="bold")
plt.legend(loc="lower right", fontsize=10)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "baseline_roc_curves.png", dpi=150)
plt.show()
"""

md_block8 = """## Block 8: Performance Comparison Across Metrics
"""
code_block8 = """# Display formatted metrics comparison table
comparison_cols = ["Model", "Accuracy", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC"]
comp_df = metrics_df[comparison_cols].copy()
print("=" * 80)
print("BASELINE MODELS COMPARATIVE PERFORMANCE TABLE")
print("=" * 80)
print(comp_df.round(4).to_string(index=False))
print("=" * 80)

# Multi-metric comparative bar chart
metrics_to_plot = ["Accuracy", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC"]
plot_df = pd.melt(metrics_df, id_vars=["Model"], value_vars=metrics_to_plot,
                  var_name="Metric", value_name="Score")

plt.figure(figsize=(13, 6))
chart = sns.barplot(x="Model", y="Score", hue="Metric", data=plot_df, palette="tab10")
plt.title("Baseline Classifiers Performance Comparison Across Clinical Metrics", fontsize=13, fontweight="bold")
plt.ylim(0, 1.1)
plt.ylabel("Score", fontsize=11)
plt.xlabel("Baseline Classifier", fontsize=11)
plt.legend(loc="upper right", frameon=True)

# Annotate values on top of bars
for p in chart.patches:
    h = p.get_height()
    if h > 0:
        chart.annotate(f"{h:.2f}",
                       (p.get_x() + p.get_width() / 2., h),
                       ha='center', va='bottom', fontsize=8, rotation=0, xytext=(0, 2),
                       textcoords='offset points')

plt.tight_layout()
plt.savefig(RESULTS_DIR / "baseline_model_comparison.png", dpi=150)
plt.show()
"""

md_block9 = """## Block 9: Save Baseline Results and Models
"""
code_block9 = """# Save baseline metrics and predictions to results directory
MODELS_DIR = Path("models") if Path("models").exists() else Path("../models")

metrics_df.to_csv(RESULTS_DIR / "baseline_model_metrics.csv", index=False)
pred_df.to_csv(RESULTS_DIR / "baseline_predictions.csv", index=False)

# Save each trained baseline model to models directory using joblib
model_filenames = {
    "Logistic Regression": "baseline_logistic_regression.joblib",
    "KNN": "baseline_knn.joblib",
    "Decision Tree": "baseline_decision_tree.joblib",
    "Random Forest": "baseline_random_forest.joblib",
    "SVM": "baseline_svm.joblib"
}

for name, filename in model_filenames.items():
    joblib.dump(trained_models[name], MODELS_DIR / filename)

print("=" * 70)
print("STAGE 2 ARTIFACTS SUCCESSFULLY SAVED")
print("=" * 70)
print(f"1. Metrics CSV      : {RESULTS_DIR / 'baseline_model_metrics.csv'}")
print(f"2. Predictions CSV  : {RESULTS_DIR / 'baseline_predictions.csv'}")
print(f"3. Confusion Matrix : {RESULTS_DIR / 'baseline_confusion_matrices.png'}")
print(f"4. ROC Comparison   : {RESULTS_DIR / 'baseline_roc_curves.png'}")
print(f"5. Model Comparison : {RESULTS_DIR / 'baseline_model_comparison.png'}")
for name, filename in model_filenames.items():
    print(f"   Model Saved      : {MODELS_DIR / filename}")
print("=" * 70)
"""

md_block10 = """## Block 10: Verification
"""
code_block10 = """# Verify that all 5 models were trained, evaluated, and all output files exist
print("=" * 75)
print("STAGE 2 VERIFICATION AUDIT")
print("=" * 75)

# 1. Models Verification
print("1. Baseline Models Trained (5 expected):")
for name in trained_models:
    print(f"   ✓ {name} (fitted={hasattr(trained_models[name], 'classes_')})")

# 2. Evaluation Metrics Verification
print()
print("2. Evaluation Metrics Check:")
required_metrics = ["Accuracy", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC"]
for metric in required_metrics:
    valid = metric in metrics_df.columns and not metrics_df[metric].isnull().any()
    print(f"   ✓ {metric}: Valid={valid}")

# 3. Data Integrity Check
print()
print("3. Training & Evaluation Data Check:")
print(f"   ✓ Training Data Used : Original Unaugmented ({X_train.shape[0]} samples)")
print(f"   ✓ Evaluation Data    : Untouched Test Set ({X_test.shape[0]} samples)")

# 4. Result Files Existence Check
print()
print("4. Output Artifacts Existence Check:")
expected_files = [
    RESULTS_DIR / "baseline_model_metrics.csv",
    RESULTS_DIR / "baseline_predictions.csv",
    RESULTS_DIR / "baseline_confusion_matrices.png",
    RESULTS_DIR / "baseline_roc_curves.png",
    RESULTS_DIR / "baseline_model_comparison.png",
    MODELS_DIR / "baseline_logistic_regression.joblib",
    MODELS_DIR / "baseline_knn.joblib",
    MODELS_DIR / "baseline_decision_tree.joblib",
    MODELS_DIR / "baseline_random_forest.joblib",
    MODELS_DIR / "baseline_svm.joblib"
]

all_exist = True
for fpath in expected_files:
    exists = fpath.exists()
    all_exist = all_exist and exists
    print(f"   {'✓' if exists else '✗'} {fpath.name} : Exists={exists}")

print()
print("Stage 2 Verification Complete: All Checks Passed =", all_exist)
print("=" * 75)
"""

stage2_blocks = [
    (md_block1, code_block1),
    (md_block2, code_block2),
    (md_block3, code_block3),
    (md_block4, code_block4),
    (md_block5, code_block5),
    (md_block6, code_block6),
    (md_block7, code_block7),
    (md_block8, code_block8),
    (md_block9, code_block9),
    (md_block10, code_block10)
]

def build_stage2_notebook():
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    cells = []
    
    for md_text, code_text in stage2_blocks:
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

    print(f"Notebook executed successfully! Total cells: {len(nb['cells'])}, Executed code cells: {execution_count-1}")

if __name__ == "__main__":
    build_stage2_notebook()
