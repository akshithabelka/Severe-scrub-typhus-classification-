\# Severe Scrub Typhus Classification Using Machine Learning



\## Project Overview

This project focuses on predicting the severity of Scrub Typhus using machine learning classification algorithms. It analyzes clinical and laboratory features to classify patients into severe and non-severe categories.



The objective is to explore how machine learning can support research into early identification of severe cases.



\## Objectives

\- Perform data preprocessing and exploratory data analysis.

\- Handle missing values and class imbalance.

\- Implement multiple machine learning classification algorithms.

\- Compare baseline and advanced models.

\- Evaluate models using classification metrics and visualizations.



\## Technologies Used

\- \*\*Programming Language:\*\* Python

\- \*\*Libraries:\*\* Pandas, NumPy, Scikit-learn, Imbalanced-learn, XGBoost, Matplotlib

\- \*\*Environment:\*\* Jupyter Notebook



\## Machine Learning Algorithms



\### Baseline Models

\- Logistic Regression

\- K-Nearest Neighbors (KNN)

\- Decision Tree

\- Random Forest

\- Support Vector Machine (SVM)



\### Advanced Models

\- Random Forest

\- Gradient Boosting

\- XGBoost



\## Project Workflow

1\. Data Loading

2\. Data Cleaning and Preprocessing

3\. Exploratory Data Analysis (EDA)

4\. Feature Selection and Scaling

5\. Handling Class Imbalance using SMOTE

6\. Baseline Model Implementation

7\. Advanced Model Implementation

8\. Model Evaluation and Comparison



\## Evaluation Metrics

\- Accuracy

\- Precision

\- Recall (Sensitivity)

\- Specificity

\- F1-Score

\- ROC-AUC



\## Project Structure



```text

Severe\_Scrub\_Typhus\_Classification/

│

├── data/           # Dataset and processed data

├── models/         # Saved machine learning models

├── notebooks/      # EDA and model implementation

├── reports/        # Project reports

├── results/        # Evaluation metrics and plots

├── src/            # Python implementation scripts

├── .gitignore

└── README.md

```



\## Results

The advanced XGBoost model achieved the following results in the evaluated test set:



| Metric | Score |

|---|---:|

| Accuracy | 80.77% |

| Sensitivity | 45.45% |

| Specificity | 90.24% |

| F1-Score | 0.50 |

| ROC-AUC | 0.8271 |



These results show the importance of evaluating sensitivity alongside accuracy, particularly when identifying severe cases.



\## How to Run the Project



1\. Clone the repository:



```bash

git clone https://github.com/YOUR-USERNAME/Severe\_Scrub\_Typhus\_Classification.git

```



2\. Navigate to the project directory:



```bash

cd Severe\_Scrub\_Typhus\_Classification

```



3\. Install the required dependencies:



```bash

pip install pandas numpy scikit-learn imbalanced-learn xgboost matplotlib seaborn openpyxl joblib jupyter

```



4\. Open the notebooks:



```bash

jupyter notebook

```



\## Disclaimer

This project is developed for academic and research purposes only. The models are experimental and are not intended for clinical diagnosis or medical decision-making.



\## Author

\*\*Akshitha Belka\*\*



GitHub: https://github.com/akshithabelka

