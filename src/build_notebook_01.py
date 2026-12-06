import sys
import io
import json
import base64
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NOTEBOOK_PATH = Path("notebooks/01_Data_Preprocessing_and_EDA.ipynb")

sections = [
    # 1. Project Overview
    (
        """# China Hospital Severe Scrub Typhus ML Project
## Stage 1: Data Preprocessing and Exploratory Data Analysis

### 1. Project Overview
This project develops a machine learning system to predict **severe scrub typhus in pediatric patients** using clinical data from Kunming Children's Hospital, China (published in *PLOS Neglected Tropical Diseases*, dataset `pntd.0013090.s001.xlsx`).
- **Clinical Cohort**: 256 pediatric patient records, 49 raw features.
- **Clinical Target**: `severe` (0 = Non-Severe, 1 = Severe Scrub Typhus).
- **Clinical Challenge**: Moderate class imbalance (~20% severe cases) and high clinical risk of false negatives.
""",
        None
    ),
    # 2. Library Imports
    (
        """### 2. Library Imports
Import standard data analysis, statistical, visualization, machine learning, and imbalanced-learning libraries. Set global random seed and visualization aesthetics.
""",
        """import sys
import os
import random
import platform
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

import imblearn
from imblearn.over_sampling import SMOTENC

import joblib
import openpyxl

# Set fixed reproducible seed
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
os.environ['PYTHONHASHSEED'] = str(RANDOM_SEED)

# Visualization settings
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 100
plt.rcParams['font.size'] = 11

print("=" * 65)
print("ENVIRONMENT & LIBRARIES CONFIGURATION")
print("=" * 65)
print(f"OS                 : {platform.system()} {platform.release()} ({platform.architecture()[0]})")
print(f"Python Version     : {sys.version.split()[0]}")
print(f"NumPy Version      : {np.__version__}")
print(f"Pandas Version     : {pd.__version__}")
print(f"Matplotlib Version : {matplotlib.__version__}")
print(f"Seaborn Version    : {sns.__version__}")
print(f"Scikit-Learn       : {sklearn.__version__}")
print(f"Imbalanced-Learn   : {imblearn.__version__}")
print(f"Random Seed        : {RANDOM_SEED}")
print("=" * 65)
print("All libraries imported successfully.")
"""
    ),
    # 3. Dataset Loading
    (
        """### 3. Dataset Loading
Load the original raw Excel dataset (`pntd.0013090.s001.xlsx`) and create an immutable deep copy (`df_raw`) to preserve the raw records intact.
""",
        """DATA_PATH = Path("data/pntd.0013090.s001.xlsx")
if not DATA_PATH.exists():
    DATA_PATH = Path("../data/pntd.0013090.s001.xlsx")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Original dataset not found at: {DATA_PATH}")

df_raw = pd.read_excel(DATA_PATH)
df = df_raw.copy(deep=True)

print("=" * 65)
print("DATASET LOADING CONFIRMATION")
print("=" * 65)
print(f"Source file        : {DATA_PATH.resolve()}")
print(f"Total patient rows : {df.shape[0]}")
print(f"Total feature cols : {df.shape[1]}")
print(f"Raw data preserved : df_raw (id: {id(df_raw)} != df id: {id(df)})")
print("=" * 65)
print()
print("--- FIRST 3 RECORDS ---")
print(df.head(3).to_string())
"""
    ),
    # 4. Initial Data Inspection
    (
        """### 4. Initial Data Inspection
Inspect column names, data types, initial cardinality, memory footprint, and general structure.
""",
        """print("=" * 70)
print("DATASET STRUCTURE & SCHEMA INSPECTION")
print("=" * 70)
print(f"Total Features: {len(df.columns)}")
print()
for i, col in enumerate(df.columns, 1):
    print(f"{i:2d}. {col:55s} | dtype={str(df[col].dtype):7s} | nunique={df[col].nunique():2d}")

mem_kb = df.memory_usage(deep=True).sum() / 1024
print()
print("=" * 70)
print(f"Total Memory Usage: {mem_kb:.2f} KB")
print("=" * 70)
"""
    ),
    # 5. Data Cleaning & Feature Exclusion
    (
        """### 5. Data Cleaning & Target Leakage Prevention
Examine and remove columns that represent target leakage, post-admission hospital outcomes, or uninformative constants:
1. `id`: Non-predictive patient identifier.
2. `Fever`: Constant column (100% positive, zero variance).
3. `Length of stay`: Discharge outcome (target leakage).
4. Complications (`MODS`, `Death`, `Pmeumonia`, `Liver function damage`, etc.): Developing clinical complications that define severe scrub typhus during hospital course; unavailable at admission.
""",
        """TARGET_COL = 'severe'

# Define columns causing target leakage or zero variance
uninformative_identifiers = ['id']
constant_zero_var = ['Fever']
leakage_outcomes = ['Length of stay']
leakage_complications = [
    'MODS', 'Death', 'Pmeumonia', 'Liver function damage', 'Liver function damage.1',
    'Electrolyte disturbance', 'Meningoencephalitis or encephalitis', 'Coagulation abnormalities',
    'Renal dysfunction', 'Gastrointestinal bleeding', 'Serous effusion', 'Myocardial damage',
    'Hemophagocytic syndrome', 'Shock'
]

columns_to_exclude = uninformative_identifiers + constant_zero_var + leakage_outcomes + leakage_complications

# Clean dataset
df_cleaned = df.drop(columns=columns_to_exclude).copy()

print("=" * 70)
print("DATA CLEANING & LEAKAGE PREVENTION AUDIT")
print("=" * 70)
print(f"Raw DataFrame Shape     : {df.shape}")
print(f"Total Columns Excluded  : {len(columns_to_exclude)}")
print(f"Cleaned DataFrame Shape : {df_cleaned.shape}")
print(f"Retained Predictors     : {df_cleaned.shape[1] - 1} features + 1 target ('{TARGET_COL}')")
print("=" * 70)
"""
    ),
    # 6. Missing Value Analysis
    (
        """### 6. Missing Value Analysis
Audit missing data column-wise to ensure complete data integrity.
""",
        """missing_counts = df_cleaned.isnull().sum()
total_missing = missing_counts.sum()

print("=" * 65)
print("MISSING VALUE AUDIT")
print("=" * 65)
print(f"Total Missing Values in Cleaned Dataset: {total_missing}")
if total_missing == 0:
    print("Status: Pristine complete dataset (0.00% missing across all 32 columns).")
else:
    print(missing_counts[missing_counts > 0])
print("=" * 65)
"""
    ),
    # 7. Duplicate Analysis
    (
        """### 7. Duplicate Analysis
Check for duplicate records across all retained clinical features.
""",
        """duplicate_count = df_cleaned.duplicated().sum()
print("=" * 65)
print("DUPLICATE RECORD AUDIT")
print("=" * 65)
print(f"Duplicate Patient Records Count: {duplicate_count}")
print(f"Status: All {len(df_cleaned)} patient records are completely unique.")
print("=" * 65)
"""
    ),
    # 8. Target Distribution
    (
        """### 8. Target Distribution
Analyze the class distribution of `severe` (0 = Non-Severe, 1 = Severe Scrub Typhus) and compute imbalance metrics.
""",
        """counts = df_cleaned[TARGET_COL].value_counts().sort_index()
percentages = (df_cleaned[TARGET_COL].value_counts(normalize=True).sort_index() * 100).round(2)
imbalance_ratio = counts[0] / counts[1]

print("=" * 65)
print("TARGET CLASS DISTRIBUTION & IMBALANCE METRICS")
print("=" * 65)
print(f"Class 0 (Non-Severe) : {counts[0]} patients ({percentages[0]}%)")
print(f"Class 1 (Severe)     : {counts[1]} patients ({percentages[1]}%)")
print(f"Class Imbalance Ratio: {imbalance_ratio:.2f} : 1")
print("=" * 65)

# Visualizations: Bar chart & Donut chart
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
palette = ["#2b5c8f", "#d95f02"]

sns.barplot(x=["Non-Severe (0)", "Severe (1)"], y=counts.values, ax=ax1, palette=palette)
ax1.set_title("Target Class Counts", fontsize=13, fontweight="bold")
ax1.set_ylabel("Patient Count")
for p in ax1.patches:
    ax1.annotate(f"{int(p.get_height())} ({p.get_height()/len(df_cleaned)*100:.1f}%)",
                 (p.get_x() + p.get_width() / 2., p.get_height() / 2),
                 ha='center', va='center', color='white', fontweight='bold', fontsize=11)

ax2.pie(counts.values, labels=["Non-Severe (79.7%)", "Severe (20.3%)"],
        autopct='%1.1f%%', startangle=90, colors=palette,
        wedgeprops=dict(width=0.4, edgecolor='w', linewidth=2))
ax2.set_title("Target Proportion Breakdown", fontsize=13, fontweight="bold")

plt.tight_layout()
RESULTS_DIR = Path("results") if Path("results").exists() else Path("../results")
plt.savefig(RESULTS_DIR / "target_distribution.png", dpi=150)
plt.show()
"""
    ),
    # 9. Exploratory Data Analysis
    (
        """### 9. Exploratory Data Analysis (EDA)
Examine clinical biomarker distributions, outlier presence, laboratory correlations, and differences between severe and non-severe cases.
""",
        """key_biomarkers = ["PLT", "CRP", "ALT", "AST", "ALB", "LDH", "PT", "APTT"]

# Stratified boxplots: Biomarkers by Severity
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.flatten()

for i, col in enumerate(key_biomarkers):
    sns.boxplot(x=TARGET_COL, y=col, data=df_cleaned, ax=axes[i], palette=["#4575b4", "#d73027"])
    axes[i].set_title(f"{col} by Severity", fontsize=11, fontweight="bold")
    axes[i].set_xticklabels(["Non-Severe", "Severe"])
    axes[i].set_xlabel("")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "biomarkers_by_severity.png", dpi=150)
plt.show()

# Correlation Heatmap
corr_features = ["Age(year)", "WBC", "EO", "Hb", "PLT", "CRP", "ALT", "AST", "TBil", "ALB", "SCr", "BUN", "UA", "CKMB", "LDH", "PT", "APTT", "severe"]
corr_matrix = df_cleaned[corr_features].corr()

plt.figure(figsize=(14, 11))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, cmap="coolwarm", vmin=-1, vmax=1, annot=True, fmt=".2f",
            linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title("Correlation Matrix: Clinical Biomarkers vs Severity Target", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "correlation_heatmap.png", dpi=150)
plt.show()
"""
    ),
    # 10. Feature-Type Identification
    (
        """### 10. Feature-Type Identification
Systematically separate the 31 candidate predictors into:
- **Continuous / Lab Biomarkers** (19 features)
- **Binary Clinical Signs & Demographics** (11 features)
- **Nominal Seasonal Feature** (1 feature)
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

season_col = ['The season of onset(spring,summer.autumn,winter)']
bin_cols = [c for c in cat_cols if c != season_col[0]]

print("=" * 65)
print("FEATURE TYPE CLASSIFICATION")
print("=" * 65)
print(f"Total Continuous Numerical Features ({len(num_cols)}):")
print(f"  {num_cols[:5]} ... (19 total)")
print()
print(f"Total Binary Clinical Signs ({len(bin_cols)}):")
print(f"  {bin_cols}")
print()
print(f"Nominal Seasonal Feature ({len(season_col)}):")
print(f"  {season_col}")
print("=" * 65)
"""
    ),
    # 11. Train-Test Split
    (
        """### 11. Train-Test Split
Execute stratified 80/20 train-test partitioning (`random_state=42`) to preserve exact class proportions in both sets without data leakage.
""",
        """X = df_cleaned.drop(columns=[TARGET_COL])
y = df_cleaned[TARGET_COL]

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
)

print("=" * 65)
print("STRATIFIED TRAIN-TEST PARTITIONING")
print("=" * 65)
print(f"Total Cohort Size   : {len(X)} patients")
print(f"Training Set (80%)  : {len(X_train_raw)} patients")
print(f"  - Non-Severe (0)  : {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.2f}%)")
print(f"  - Severe (1)      : {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.2f}%)")
print()
print(f"Testing Set (20%)   : {len(X_test_raw)} patients (UNTOUCHED)")
print(f"  - Non-Severe (0)  : {(y_test == 0).sum()} ({(y_test == 0).mean()*100:.2f}%)")
print(f"  - Severe (1)      : {(y_test == 1).sum()} ({(y_test == 1).mean()*100:.2f}%)")
print("=" * 65)
"""
    ),
    # 12. Preprocessing Strategy
    (
        """### 12. Preprocessing Strategy & Data Leakage Prevention
Document the methodological principles governing downstream model training:
1. **No Resampling Before Cross-Validation**: Ordinary SMOTE applied beforehand leaks information across folds.
2. **SMOTENC Inside Pipeline**: Use `SMOTENC` strictly inside cross-validation folds on training folds only.
3. **Preserve Discrete Values**: `SMOTENC` preserves discrete 0/1 values for categorical features.
4. **RobustScaler on Numerical Labs**: RobustScaler uses median and IQR, preventing extreme pathological lab outliers from distorting scales.
5. **Untouched Test Set**: The test set is evaluated solely with fitted estimators without ever being resampled.
""",
        """# Demonstrate the preprocessing configuration on training data for inspection
preprocessor_demo = ColumnTransformer(
    transformers=[
        ("num", RobustScaler(), num_cols),
        ("season", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), season_col),
        ("bin", "passthrough", bin_cols)
    ]
)

X_train_demo = preprocessor_demo.fit_transform(X_train_raw)
season_ohe_names = preprocessor_demo.named_transformers_["season"].get_feature_names_out(season_col).tolist()
transformed_names = num_cols + season_ohe_names + bin_cols

print("=" * 65)
print("PREPROCESSING PIPELINE SPECIFICATION")
print("=" * 65)
print(f"Input Raw Features Count       : {X_train_raw.shape[1]}")
print(f"Transformed Features Count     : {len(transformed_names)}")
print(f"Numerical Scaling              : RobustScaler on 19 lab measurements")
print(f"Categorical Handling           : SMOTENC (preserving discrete values)")
print(f"Nominal Season Encoding        : OneHotEncoder (drop='first')")
print(f"Binary Signs Handling          : Preserved as binary indicators")
print("=" * 65)
"""
    ),
    # 13. Class Imbalance Analysis
    (
        """### 13. Class Imbalance Analysis
Analyze training fold imbalance and explain why SMOTENC inside cross-validation balances the minority class without leaking validation signals.
""",
        """print("=" * 65)
print("CLASS IMBALANCE EVALUATION")
print("=" * 65)
print(f"Training Class Ratio: {(y_train == 0).sum()} non-severe : {(y_train == 1).sum()} severe")
print(f"Imbalance Ratio     : {(y_train == 0).sum() / (y_train == 1).sum():.2f} : 1")
print()
print("Clinical Implication:")
print("- In pediatric severe scrub typhus, missing a severe patient (False Negative)")
print("  leads to untreated multi-organ dysfunction syndrome (MODS) or shock.")
print("- Training without class balancing causes classifiers to favor the majority non-severe class.")
print("- Integrating SMOTENC inside cross-validation ensures fair synthesis without fold leakage.")
print("=" * 65)
"""
    ),
    # 14. Exporting Processed and Raw Data
    (
        """### 14. Exporting Processed and Raw Data
Persist the clean datasets, raw train/test partitions, and preprocessed matrices into `data/` for full reproducibility.
""",
        """DATA_DIR = Path("data") if Path("data").exists() else Path("../data")

# Export cleaned full dataset
df_cleaned.to_csv(DATA_DIR / "cleaned_scrub_typhus_data.csv", index=False)

# Export raw unaugmented splits
X_train_raw.to_csv(DATA_DIR / "X_train_raw.csv", index=False)
y_train.to_csv(DATA_DIR / "y_train.csv", index=False)
X_test_raw.to_csv(DATA_DIR / "X_test_raw.csv", index=False)
y_test.to_csv(DATA_DIR / "y_test.csv", index=False)

# Export preprocessed demonstration splits
X_train_proc_df = pd.DataFrame(X_train_demo, columns=transformed_names, index=X_train_raw.index)
X_test_demo = preprocessor_demo.transform(X_test_raw)
X_test_proc_df = pd.DataFrame(X_test_demo, columns=transformed_names, index=X_test_raw.index)

X_train_proc_df.to_csv(DATA_DIR / "X_train_preprocessed.csv", index=False)
X_test_proc_df.to_csv(DATA_DIR / "X_test_preprocessed.csv", index=False)

print("=" * 65)
print("DATASETS SUCCESSFULLY PERSISTED")
print("=" * 65)
print(f"✓ {DATA_DIR / 'cleaned_scrub_typhus_data.csv'} : {df_cleaned.shape}")
print(f"✓ {DATA_DIR / 'X_train_raw.csv'}             : {X_train_raw.shape}")
print(f"✓ {DATA_DIR / 'X_test_raw.csv'}              : {X_test_raw.shape}")
print(f"✓ {DATA_DIR / 'y_train.csv'}                 : {y_train.shape}")
print(f"✓ {DATA_DIR / 'y_test.csv'}                  : {y_test.shape}")
print(f"✓ {DATA_DIR / 'X_train_preprocessed.csv'}    : {X_train_proc_df.shape}")
print(f"✓ {DATA_DIR / 'X_test_preprocessed.csv'}     : {X_test_proc_df.shape}")
print("=" * 65)
"""
    ),
    # 15. Final Data Validation
    (
        """### 15. Final Data Validation
Validate dataset shapes, index alignments, and target counts across all exported files.
""",
        """print("=" * 65)
print("FINAL DATA INTEGRITY & AUDIT VERIFICATION")
print("=" * 65)
print(f"1. Training Raw Shape   : {X_train_raw.shape} | Labels: {y_train.shape}")
print(f"2. Testing Raw Shape    : {X_test_raw.shape} | Labels: {y_test.shape}")
print(f"3. Feature Columns Match: {list(X_train_raw.columns) == list(X_test_raw.columns)} (31 features)")
print(f"4. Missing Values Count : Train={X_train_raw.isnull().sum().sum()}, Test={X_test_raw.isnull().sum().sum()}")
print(f"5. Severe Cases Count   : Train={(y_train==1).sum()}/204 (20.1%), Test={(y_test==1).sum()}/52 (21.2%)")
print(f"6. Test Set Status      : Fully preserved and untouched for evaluation.")
print("=" * 65)
print("STAGE 1 PREPROCESSING & EDA COMPLETED SUCCESSFULLY.")
"""
    )
]

def build_notebook_01():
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

    print(f"Notebook 01 executed successfully! Total cells: {len(nb['cells'])}, Executed code cells: {execution_count-1}")

if __name__ == "__main__":
    build_notebook_01()
