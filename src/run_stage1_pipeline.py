import sys
import io
import json
import base64
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NOTEBOOK_PATH = Path("notebooks/01_Data_Preprocessing_and_EDA.ipynb")

# Block definitions
from step_block2 import md_block1, code_block1, md_block2, code_block2

md_block3 = """## Block 3: Dataset Structure Analysis
"""
code_block3 = """# Inspect dataset columns, data types, memory usage and structural overview
print("=" * 70)
print("DATASET STRUCTURE & SCHEMA INSPECTION")
print("=" * 70)

print(f"Total Columns: {len(df.columns)}")
print()
print("All Column Names & Types:")
for i, col in enumerate(df.columns, 1):
    print(f"{i:2d}. {col} (dtype: {df[col].dtype})")

# Categorize into potential numerical and categorical columns based on cardinality
num_cols_all = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_candidate_cols = [c for c in num_cols_all if df[c].nunique() <= 5]
num_candidate_cols = [c for c in num_cols_all if df[c].nunique() > 5]

print()
print("=" * 70)
print(f"Numerical Candidates (nunique > 5): {len(num_candidate_cols)}")
print(num_candidate_cols)
print()
print(f"Categorical / Binary Candidates (nunique <= 5): {len(cat_candidate_cols)}")
print(cat_candidate_cols)

# Memory usage
mem_bytes = df.memory_usage(deep=True).sum()
print()
print("=" * 70)
print(f"Total Memory Usage: {mem_bytes / 1024:.2f} KB ({mem_bytes} bytes)")
print("=" * 70)

print()
print("--- DATASET INFO SUMMARY ---")
df.info()
"""

md_block4 = """## Block 4: Target Variable Identification
"""
code_block4 = """# Identify and verify the clinical target variable
# In PLOS NTDs (pntd.0013090): 'severe' indicates severe pediatric scrub typhus (0 = non-severe, 1 = severe)
TARGET_COL = 'severe'

print("=" * 70)
print("TARGET VARIABLE IDENTIFICATION & VERIFICATION")
print("=" * 70)
print(f"Target Column Name : '{TARGET_COL}'")
print(f"Target Data Type   : {df[TARGET_COL].dtype}")
print(f"Unique Values      : {sorted(df[TARGET_COL].unique())}")
print()
print("Class Frequency Count:")
print(df[TARGET_COL].value_counts())
print()
print("Class Percentage:")
print((df[TARGET_COL].value_counts(normalize=True) * 100).round(2).astype(str) + "%")

# Clinical mapping verification against research paper
label_mapping = {0: "Non-Severe Scrub Typhus", 1: "Severe Scrub Typhus"}
print()
print("Verified Clinical Mapping:")
for k, v in label_mapping.items():
    print(f"  Class {k} -> {v} (n = {(df[TARGET_COL] == k).sum()})")
print("=" * 70)
"""

md_block5 = """## Block 5: Data Quality Analysis
"""
code_block5 = """# Inspect missing values, duplicates, constant columns, and invalid values
print("=" * 70)
print("DATA QUALITY AUDIT")
print("=" * 70)

# 1. Missing Values
missing_counts = df.isnull().sum()
missing_pct = (missing_counts / len(df)) * 100
missing_df = pd.DataFrame({"Missing_Count": missing_counts, "Missing_Percentage": missing_pct})
missing_present = missing_df[missing_df["Missing_Count"] > 0]
print(f"Total Missing Values in Dataset : {missing_counts.sum()}")
if len(missing_present) == 0:
    print("Missing Value Status           : None (0.00% across all 49 columns)")
else:
    print("Columns with missing values:")
    print(missing_present)

# 2. Duplicate Records
dup_count = df.duplicated().sum()
print(f"Duplicate Records Count        : {dup_count}")

# 3. Constant Columns (zero variance)
constant_cols = [c for c in df.columns if df[c].nunique() == 1]
print()
print(f"Constant Columns (nunique == 1): {constant_cols}")
for c in constant_cols:
    print(f"  - '{c}': Constant value = {df[c].unique()[0]}")

# 4. Near-Zero Variance Columns (binary columns with >= 98% in single class)
nzv_cols = []
for c in df.columns:
    top_freq = df[c].value_counts(normalize=True).iloc[0]
    if top_freq >= 0.98 and c != 'id':
        nzv_cols.append((c, round(top_freq * 100, 2)))
print()
print(f"Near-Zero Variance Columns (>= 98% dominant value):")
for col_name, dominant_pct in nzv_cols:
    print(f"  - '{col_name}': {dominant_pct}% dominant")

# 5. Physiological Range Check
print()
print("Clinical Value Boundaries Check:")
print(f"  Age Range                : [{df['Age(year)'].min()}, {df['Age(year)'].max()}] years")
print(f"  Fever Duration Range     : [{df['The duration of fever before hospitalization'].min()}, {df['The duration of fever before hospitalization'].max()}] days")
print(f"  Platelet (PLT) Range     : [{df['PLT'].min()}, {df['PLT'].max()}] x10^9/L")
print(f"  WBC Range                : [{df['WBC'].min()}, {df['WBC'].max()}] x10^9/L")
print(f"  ALT Range                : [{df['ALT'].min()}, {df['ALT'].max()}] U/L")
print("=" * 70)
"""

md_block6 = """## Block 6: Numerical Feature Analysis
"""
code_block6 = """# Continuous clinical lab and numerical features
numerical_features = [
    'Age(year)', 'The duration of fever before hospitalization',
    'Course of disease before doxycycline/Azithromycin used',
    'WBC', 'EO', 'Hb', 'PLT', 'CRP', 'ALT', 'AST', 'TBil', 'ALB',
    'SCr', 'BUN', 'UA', 'CKMB', 'LDH', 'PT', 'APTT'
]

# Calculate descriptive statistics
desc_stats = df[numerical_features].describe().T
desc_stats['median'] = df[numerical_features].median()
desc_stats['IQR'] = desc_stats['75%'] - desc_stats['25%']
desc_stats['lower_fence'] = desc_stats['25%'] - 1.5 * desc_stats['IQR']
desc_stats['upper_fence'] = desc_stats['75%'] + 1.5 * desc_stats['IQR']

# Calculate outlier counts using IQR
outlier_counts = []
outlier_pcts = []
for col in numerical_features:
    lf = desc_stats.loc[col, 'lower_fence']
    uf = desc_stats.loc[col, 'upper_fence']
    n_out = ((df[col] < lf) | (df[col] > uf)).sum()
    outlier_counts.append(n_out)
    outlier_pcts.append(round((n_out / len(df)) * 100, 2))

desc_stats['outliers_count'] = outlier_counts
desc_stats['outliers_pct'] = outlier_pcts

print("=" * 85)
print("NUMERICAL FEATURES DESCRIPTIVE STATISTICS & OUTLIER DETECTION (IQR)")
print("=" * 85)
cols_to_show = ['mean', 'std', 'median', 'min', '25%', '75%', 'max', 'IQR', 'outliers_count', 'outliers_pct']
print(desc_stats[cols_to_show].round(2).to_string())

# Histograms for key clinical biomarkers
key_labs = ['WBC', 'PLT', 'CRP', 'ALT', 'AST', 'ALB', 'TBil', 'SCr', 'LDH', 'PT', 'APTT', 'Age(year)']
fig, axes = plt.subplots(4, 3, figsize=(16, 14))
axes = axes.flatten()

for i, col in enumerate(key_labs):
    sns.histplot(df[col], kde=True, ax=axes[i], color="#1f77b4", bins=20, edgecolor="white")
    axes[i].set_title(f"Distribution of {col}", fontsize=11, fontweight="bold")
    axes[i].set_xlabel("")
    axes[i].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("results/numerical_histograms.png", dpi=150)
plt.show()

# Boxplots for outlier inspection
fig, axes = plt.subplots(4, 3, figsize=(16, 14))
axes = axes.flatten()

for i, col in enumerate(key_labs):
    sns.boxplot(x=df[col], ax=axes[i], color="#72b7b2")
    axes[i].set_title(f"Boxplot of {col}", fontsize=11, fontweight="bold")
    axes[i].set_xlabel("")

plt.tight_layout()
plt.savefig("results/numerical_boxplots.png", dpi=150)
plt.show()
"""

md_block7 = """## Block 7: Categorical Feature Analysis
"""
code_block7 = """# Categorical and binary clinical signs
cat_features = [
    'The season of onset(spring,summer.autumn,winter)',
    'Sex(male,female)', 'Field activities', 'Cough', 'Headache',
    'Vomiting', 'Abdominal pain', 'Ulcer or eschar',
    'Lymphadenopathy', 'Hepatomegaly', 'Splenomegaly', 'Edema'
]

print("=" * 75)
print("CATEGORICAL & BINARY CLINICAL FEATURES ANALYSIS")
print("=" * 75)
for col in cat_features:
    vc = df[col].value_counts()
    vp = df[col].value_counts(normalize=True) * 100
    print(f"Feature: '{col}'")
    summary_cat = pd.DataFrame({"Count": vc, "Percentage (%)": vp.round(2)})
    print(summary_cat.to_string())
    print()

# Visualizations of categorical distributions
fig, axes = plt.subplots(3, 4, figsize=(16, 11))
axes = axes.flatten()

for i, col in enumerate(cat_features):
    palette = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2"][:df[col].nunique()]
    sns.countplot(x=df[col], ax=axes[i], palette=palette)
    axes[i].set_title(f"{col[:25]}", fontsize=10, fontweight="bold")
    axes[i].set_xlabel("Category")
    axes[i].set_ylabel("Count")

plt.tight_layout()
plt.savefig("results/categorical_distributions.png", dpi=150)
plt.show()
"""

md_block8 = """## Block 8: Target Distribution Analysis
"""
code_block8 = """# Analyze target class counts and class imbalance
counts = df[TARGET_COL].value_counts().sort_index()
percentages = (df[TARGET_COL].value_counts(normalize=True).sort_index() * 100).round(2)
imbalance_ratio = counts[0] / counts[1]

print("=" * 70)
print("TARGET CLASS DISTRIBUTION & IMBALANCE METRICS")
print("=" * 70)
print(f"Non-Severe (Class 0) : {counts[0]} patients ({percentages[0]}%)")
print(f"Severe     (Class 1) : {counts[1]} patients ({percentages[1]}%)")
print(f"Class Imbalance Ratio: {imbalance_ratio:.2f} : 1")
print("=" * 70)

# Target visualization: Bar Chart + Donut Chart
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

palette = ["#2b5c8f", "#d95f02"]
sns.barplot(x=["Non-Severe (0)", "Severe (1)"], y=counts.values, ax=ax1, palette=palette)
ax1.set_title("Target Class Counts", fontsize=13, fontweight="bold")
ax1.set_ylabel("Patient Count")
for p in ax1.patches:
    ax1.annotate(f"{int(p.get_height())} ({p.get_height()/len(df)*100:.1f}%)",
                 (p.get_x() + p.get_width() / 2., p.get_height() / 2),
                 ha='center', va='center', color='white', fontweight='bold', fontsize=11)

ax2.pie(counts.values, labels=["Non-Severe (79.7%)", "Severe (20.3%)"],
        autopct='%1.1f%%', startangle=90, colors=palette,
        wedgeprops=dict(width=0.4, edgecolor='w', linewidth=2))
ax2.set_title("Target Proportion Breakdown", fontsize=13, fontweight="bold")

plt.tight_layout()
plt.savefig("results/target_distribution.png", dpi=150)
plt.show()
"""

md_block9 = """## Block 9: Exploratory Data Analysis (EDA)
"""
code_block9 = """# Correlation matrix among laboratory continuous features
corr_features = ["Age(year)", "WBC", "EO", "Hb", "PLT", "CRP", "ALT", "AST", "TBil", "ALB", "SCr", "BUN", "UA", "CKMB", "LDH", "PT", "APTT", "severe"]
corr_matrix = df[corr_features].corr()

plt.figure(figsize=(14, 11))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, cmap="coolwarm", vmin=-1, vmax=1, annot=True, fmt=".2f",
            linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title("Correlation Matrix: Clinical Biomarkers vs Severity Target", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("results/correlation_heatmap.png", dpi=150)
plt.show()

# Key biomarkers stratified by severity (severe=0 vs severe=1)
key_biomarkers = ["PLT", "CRP", "ALT", "AST", "ALB", "LDH", "PT", "APTT"]
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.flatten()

for i, col in enumerate(key_biomarkers):
    sns.boxplot(x=TARGET_COL, y=col, data=df, ax=axes[i], palette=["#4575b4", "#d73027"])
    axes[i].set_title(f"{col} by Severity", fontsize=11, fontweight="bold")
    axes[i].set_xticklabels(["Non-Severe", "Severe"])
    axes[i].set_xlabel("")

plt.tight_layout()
plt.savefig("results/biomarkers_by_severity.png", dpi=150)
plt.show()

# Association between key clinical signs and severity
print("=" * 70)
print("CLINICAL SIGNS vs SEVERITY CROSSTABULATION")
print("=" * 70)
for sign in ["Ulcer or eschar", "Hepatomegaly", "Splenomegaly", "Edema", "Cough"]:
    ct = pd.crosstab(df[sign], df[TARGET_COL], margins=True, normalize='index') * 100
    print(f"{sign} (% severe vs non-severe):")
    print(ct.round(2).to_string())
    print()
"""

md_block10 = """## Block 10: Clinical Feature & Data Leakage Investigation
"""
code_block10 = """# Classify columns into predictors vs target vs post-admission outcomes/leakage
print("=" * 75)
print("DATA LEAKAGE & FEATURE ELIGIBILITY AUDIT")
print("=" * 75)

leakage_complications = [
    "MODS", "Death", "Pmeumonia", "Liver function damage", "Liver function damage.1",
    "Electrolyte disturbance", "Meningoencephalitis or encephalitis", "Coagulation abnormalities",
    "Renal dysfunction", "Gastrointestinal bleeding", "Serous effusion", "Myocardial damage",
    "Hemophagocytic syndrome", "Shock"
]
leakage_outcomes = ["Length of stay"]
uninformative_identifiers = ["id"]
constant_zero_var = ["Fever"]

columns_to_exclude = uninformative_identifiers + constant_zero_var + leakage_outcomes + leakage_complications

print(f"Total Columns in Raw Data       : {len(df.columns)}")
print(f"Total Columns to Exclude        : {len(columns_to_exclude)}")
print()
print("Excluded Features Breakdown:")
print(f"1. Identifiers ({len(uninformative_identifiers)}): {uninformative_identifiers}")
print(f"   Reason: Non-predictive unique administrative ID.")
print(f"2. Constant / Zero-Variance ({len(constant_zero_var)}): {constant_zero_var}")
print(f"   Reason: Constant across all patients (100% fever), zero discriminatory capacity.")
print(f"3. Hospital Outcomes ({len(leakage_outcomes)}): {leakage_outcomes}")
print(f"   Reason: Known only at discharge; represents post-admission duration.")
print(f"4. Clinical Complications ({len(leakage_complications)}): {leakage_complications}")
print(f"   Reason: Target leakage / definition criteria of severe scrub typhus developed during hospital course.")

# Candidate Predictors
candidate_features = [c for c in df.columns if c not in columns_to_exclude and c != TARGET_COL]
print()
print(f"Retained Candidate Predictors ({len(candidate_features)}):")
for i, col in enumerate(candidate_features, 1):
    print(f"  {i:2d}. {col}")
print("=" * 75)
"""

md_block11 = """## Block 11: Data Cleaning
"""
code_block11 = """# Create clean dataframe by removing excluded leakage columns, constant columns, and identifiers
df_cleaned = df.drop(columns=columns_to_exclude).copy()

print("=" * 70)
print("DATA CLEANING CONFIRMATION")
print("=" * 70)
print(f"Raw DataFrame Shape     : {df.shape}")
print(f"Cleaned DataFrame Shape : {df_cleaned.shape}")
print(f"Total Missing in Cleaned: {df_cleaned.isnull().sum().sum()}")
print(f"Duplicates in Cleaned   : {df_cleaned.duplicated().sum()}")
print(f"Predictor Count         : {df_cleaned.shape[1] - 1} features + 1 target ('{TARGET_COL}')")
print("=" * 70)

# Save cleaned dataset
df_cleaned.to_csv("data/cleaned_scrub_typhus_data.csv", index=False)
print("Saved cleaned dataset to: data/cleaned_scrub_typhus_data.csv")
"""

md_block12 = """## Block 12 & 13: Stratified Train-Test Splitting, Encoding & Scaling
"""
code_block12 = """# Separate predictors (X) and target (y)
X = df_cleaned.drop(columns=[TARGET_COL])
y = df_cleaned[TARGET_COL]

# Stratified train-test split (80% train, 20% test)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
)

print("=" * 70)
print("STRATIFIED TRAIN-TEST SPLIT SUMMARY")
print("=" * 70)
print(f"Total Dataset       : {X.shape[0]} samples")
print(f"Training Set (80%)  : {X_train_raw.shape[0]} samples (Non-Severe: {(y_train==0).sum()}, Severe: {(y_train==1).sum()})")
print(f"Testing Set  (20%)  : {X_test_raw.shape[0]} samples (Non-Severe: {(y_test==0).sum()}, Severe: {(y_test==1).sum()})")
print(f"Train Severe Rate   : {(y_train==1).mean()*100:.2f}%")
print(f"Test Severe Rate    : {(y_test==1).mean()*100:.2f}%")
print("=" * 70)

# Define feature groups
season_col = ["The season of onset(spring,summer.autumn,winter)"]
binary_cols = [c for c in X.columns if X[c].nunique() == 2 and c not in season_col]
numerical_cols = [c for c in X.columns if c not in season_col and c not in binary_cols]

print()
print("Feature Type Breakdown:")
print(f"  - Nominal Seasonal Feature (1)  : {season_col}")
print(f"  - Binary Clinical Signs   ({len(binary_cols)}) : {binary_cols}")
print(f"  - Continuous Clinical Labs ({len(numerical_cols)}) : {numerical_cols}")

# Fit encoders and scalers strictly on training data
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer

# RobustScaler handles physiological outliers; OneHotEncoder handles nominal season
preprocessor = ColumnTransformer(
    transformers=[
        ("num", RobustScaler(), numerical_cols),
        ("season", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), season_col),
        ("bin", "passthrough", binary_cols)
    ]
)

# Fit on train only, transform both train and test
X_train_proc_arr = preprocessor.fit_transform(X_train_raw)
X_test_proc_arr = preprocessor.transform(X_test_raw)

# Extract transformed feature names
season_feature_names = preprocessor.named_transformers_["season"].get_feature_names_out(season_col).tolist()
all_transformed_feature_names = numerical_cols + season_feature_names + binary_cols

X_train_proc = pd.DataFrame(X_train_proc_arr, columns=all_transformed_feature_names, index=X_train_raw.index)
X_test_proc = pd.DataFrame(X_test_proc_arr, columns=all_transformed_feature_names, index=X_test_raw.index)

print()
print("=" * 70)
print(f"Transformed Training Shape: {X_train_proc.shape}")
print(f"Transformed Testing Shape : {X_test_proc.shape}")
print("Preprocessors fitted on training data only to prevent data leakage.")
print("=" * 70)
"""

md_block14 = """## Block 14: SMOTE Augmentation (Training Data Only)
"""
code_block14 = """# Apply SMOTE strictly to the training data
smote = SMOTE(random_state=RANDOM_SEED)
X_train_smote_arr, y_train_smote = smote.fit_resample(X_train_proc, y_train)

X_train_smote = pd.DataFrame(X_train_smote_arr, columns=X_train_proc.columns)

print("=" * 70)
print("SMOTE CLASS BALANCING (TRAINING DATA ONLY)")
print("=" * 70)
print("Before SMOTE:")
print(f"  Non-Severe (Class 0): {(y_train == 0).sum()}")
print(f"  Severe     (Class 1): {(y_train == 1).sum()}")
print(f"  Imbalance Ratio     : {(y_train == 0).sum() / (y_train == 1).sum():.2f} : 1")

print()
print("After SMOTE:")
print(f"  Non-Severe (Class 0): {(y_train_smote == 0).sum()}")
print(f"  Severe     (Class 1): {(y_train_smote == 1).sum()}")
print(f"  Balanced Ratio      : 1.00 : 1")
print(f"  Total Augmented Size: {X_train_smote.shape[0]} samples")

print()
print("Testing Data (Untouched):")
print(f"  Non-Severe (Class 0): {(y_test == 0).sum()}")
print(f"  Severe     (Class 1): {(y_test == 1).sum()}")
print("=" * 70)

# Class balance comparison plot
fig, ax = plt.subplots(figsize=(8, 4.5))
categories = ["Train Original", "Train SMOTE", "Test (Untouched)"]
class_0_counts = [(y_train == 0).sum(), (y_train_smote == 0).sum(), (y_test == 0).sum()]
class_1_counts = [(y_train == 1).sum(), (y_train_smote == 1).sum(), (y_test == 1).sum()]

x_pos = np.arange(len(categories))
width = 0.35

ax.bar(x_pos - width/2, class_0_counts, width, label='Non-Severe (0)', color='#2b5c8f')
ax.bar(x_pos + width/2, class_1_counts, width, label='Severe (1)', color='#d95f02')

ax.set_ylabel('Sample Count')
ax.set_title('Class Distribution: Original vs SMOTE Augmented', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(categories)
ax.legend()

for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(f"{int(h)}", (p.get_x() + p.get_width() / 2., h / 2),
                    ha='center', va='center', color='white', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig("results/smote_class_balance.png", dpi=150)
plt.show()
"""

md_block15 = """## Block 15: Preprocessing Pipeline Summary
"""
code_block15 = """# Generate structured preprocessing audit table
summary_data = [
    ("Raw Dataset Shape", f"{df_raw.shape[0]} rows x {df_raw.shape[1]} columns"),
    ("Target Variable", f"{TARGET_COL} (0: Non-Severe, 1: Severe)"),
    ("Initial Class Distribution", f"Non-Severe: {(df['severe']==0).sum()} (79.69%), Severe: {(df['severe']==1).sum()} (20.31%)"),
    ("Missing Values", "0 (0.00% across all columns)"),
    ("Duplicate Records", "0 duplicates detected"),
    ("Excluded Columns", f"{len(columns_to_exclude)} (id, Fever, 1 outcome, 14 complications)"),
    ("Cleaned Feature Count", f"{df_cleaned.shape[1] - 1} predictors"),
    ("Train/Test Split Strategy", "Stratified 80/20 split (random_state=42)"),
    ("Training Set Dimensions", f"{X_train_raw.shape[0]} rows x {X_train_raw.shape[1]} columns"),
    ("Testing Set Dimensions", f"{X_test_raw.shape[0]} rows x {X_test_raw.shape[1]} columns"),
    ("Numerical Scaling Method", "RobustScaler (fitted on train only)"),
    ("Categorical Encoding Method", "OneHotEncoder for season, passthrough binary signs"),
    ("Transformed Feature Count", f"{X_train_proc.shape[1]} features"),
    ("SMOTE Training Dimensions", f"{X_train_smote.shape[0]} rows x {X_train_smote.shape[1]} columns (1:1 balance)"),
    ("Test Set Integrity", "Untouched and unaugmented (52 samples)")
]

summary_df = pd.DataFrame(summary_data, columns=["Stage 1 Pipeline Step", "Configuration & Result"])
print("=" * 80)
print("STAGE 1: PREPROCESSING & DATA PREPARATION SUMMARY")
print("=" * 80)
print(summary_df.to_string(index=False))
print("=" * 80)
"""

md_block16 = """## Block 16: Save Intermediate Outputs & Preprocessing Report
"""
code_block16 = """# Save datasets to data/ directory
X_train_raw.to_csv("data/X_train_raw.csv", index=False)
y_train.to_csv("data/y_train.csv", index=False)
X_test_raw.to_csv("data/X_test_raw.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

X_train_proc.to_csv("data/X_train_preprocessed.csv", index=False)
X_test_proc.to_csv("data/X_test_preprocessed.csv", index=False)

X_train_smote.to_csv("data/X_train_smote.csv", index=False)
y_train_smote.to_csv("data/y_train_smote.csv", index=False)

# Save fitted preprocessor
joblib.dump(preprocessor, "models/preprocessor.joblib")

# Save structured preprocessing report
report_md = f\"\"\"# Stage 1 Preprocessing and EDA Report
**Project**: China Hospital Severe Scrub Typhus ML
**Dataset**: Kunming Children's Hospital Cohort (`pntd.0013090.s001.xlsx`)

## 1. Dataset Overview
- **Raw Cohort**: 256 pediatric patients, 49 columns.
- **Target**: `severe` (0 = Non-Severe, 1 = Severe Scrub Typhus).
- **Target Imbalance**: 204 non-severe (79.69%) vs 52 severe (20.31%), ratio 3.92 : 1.
- **Data Quality**: 0 missing values, 0 duplicate records.

## 2. Excluded Columns & Leakage Prevention
Total {len(columns_to_exclude)} columns excluded:
1. `id`: Non-predictive identifier.
2. `Fever`: Constant column (100% positive, zero variance).
3. `Length of stay`: Post-admission discharge outcome (target leakage).
4. `MODS`, `Death`, `Pmeumonia`, `Liver function damage`, `Liver function damage.1`, `Electrolyte disturbance`, `Meningoencephalitis or encephalitis`, `Coagulation abnormalities`, `Renal dysfunction`, `Gastrointestinal bleeding`, `Serous effusion`, `Myocardial damage`, `Hemophagocytic syndrome`, `Shock`: Clinical complication outcomes defining disease severity during hospital course.

## 3. Retained Predictors ({df_cleaned.shape[1] - 1} total)
- **Demographics & Exposure**: Season of onset, Age, Sex, Field activities.
- **Clinical Presentation**: Duration of fever before admission, Course of disease before targeted antibiotics, Cough, Headache, Vomiting, Abdominal pain, Ulcer/eschar, Lymphadenopathy, Hepatomegaly, Splenomegaly, Edema.
- **Admission Laboratory Biomarkers**: WBC, EO, Hb, PLT, CRP, ALT, AST, TBil, ALB, SCr, BUN, UA, CKMB, LDH, PT, APTT.

## 4. Preprocessing & Partitioning
- **Splitting**: Stratified 80/20 train/test split (`random_state=42`).
  - Train: 204 samples (163 non-severe, 41 severe).
  - Test: 52 samples (41 non-severe, 11 severe).
- **Scaling & Encoding**:
  - `RobustScaler` applied to continuous numerical lab features (fitted on train only).
  - `OneHotEncoder` applied to seasonal onset.
  - Binary signs passed through.
- **SMOTE Balancing**:
  - Applied strictly to transformed training set.
  - Augmented train size: 326 samples (163 non-severe, 163 severe).
  - Test set remains untouched (52 samples).

## 5. Artifacts Generated
- `data/cleaned_scrub_typhus_data.csv`
- `data/X_train_raw.csv`, `data/y_train.csv`
- `data/X_test_raw.csv`, `data/y_test.csv`
- `data/X_train_preprocessed.csv`, `data/X_test_preprocessed.csv`
- `data/X_train_smote.csv`, `data/y_train_smote.csv`
- `models/preprocessor.joblib`
- `results/numerical_histograms.png`
- `results/numerical_boxplots.png`
- `results/categorical_distributions.png`
- `results/target_distribution.png`
- `results/correlation_heatmap.png`
- `results/biomarkers_by_severity.png`
- `results/smote_class_balance.png`
\"\"\"

with open("reports/preprocessing_report.md", "w", encoding="utf-8") as f:
    f.write(report_md)

print("=" * 70)
print("STAGE 1 ARTIFACTS SUCCESSFULLY SAVED")
print("=" * 70)
print("1. Cleaned Data       : data/cleaned_scrub_typhus_data.csv")
print("2. Raw Partitions     : data/X_train_raw.csv, data/y_train.csv, etc.")
print("3. Preprocessed Data  : data/X_train_preprocessed.csv, data/X_test_preprocessed.csv")
print("4. SMOTE Training Data: data/X_train_smote.csv, data/y_train_smote.csv")
print("5. Fitted Preprocessor: models/preprocessor.joblib")
print("6. Preprocessing Doc  : reports/preprocessing_report.md")
print("7. Visualizations     : results/*.png (7 figures generated)")
print("=" * 70)
"""

all_stage1_blocks = [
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
    (md_block12, code_block12),
    (md_block14, code_block14),
    (md_block15, code_block15),
    (md_block16, code_block16),
]

if __name__ == "__main__":
    from execute_notebook import build_and_run
    print(f"Building and executing Stage 1 notebook ({len(all_stage1_blocks)} logical blocks)...")
    build_and_run(all_stage1_blocks)
    print("Stage 1 execution complete!")
