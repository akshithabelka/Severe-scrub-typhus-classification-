# Stage 1 Preprocessing and EDA Report
**Project**: China Hospital Severe Scrub Typhus ML
**Dataset**: Kunming Children's Hospital Cohort (`pntd.0013090.s001.xlsx`)

## 1. Dataset Overview
- **Raw Cohort**: 256 pediatric patients, 49 columns.
- **Target**: `severe` (0 = Non-Severe, 1 = Severe Scrub Typhus).
- **Target Imbalance**: 204 non-severe (79.69%) vs 52 severe (20.31%), ratio 3.92 : 1.
- **Data Quality**: 0 missing values, 0 duplicate records.

## 2. Excluded Columns & Leakage Prevention
Total 17 columns excluded:
1. `id`: Non-predictive identifier.
2. `Fever`: Constant column (100% positive, zero variance).
3. `Length of stay`: Post-admission discharge outcome (target leakage).
4. `MODS`, `Death`, `Pmeumonia`, `Liver function damage`, `Liver function damage.1`, `Electrolyte disturbance`, `Meningoencephalitis or encephalitis`, `Coagulation abnormalities`, `Renal dysfunction`, `Gastrointestinal bleeding`, `Serous effusion`, `Myocardial damage`, `Hemophagocytic syndrome`, `Shock`: Clinical complication outcomes defining disease severity during hospital course.

## 3. Retained Predictors (31 total)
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
