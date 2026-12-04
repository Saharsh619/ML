# Employee Attrition Prediction using Random Forest

## Project Overview

This project uses Machine Learning to predict employee attrition using an IBM HR Analytics dataset.

The objective is to identify employees who are likely to leave an organization based on factors such as age, monthly income, job satisfaction, overtime, job role, and work experience.

A Random Forest Classifier is developed, optimized using GridSearchCV, and evaluated using multiple classification metrics.

## Objectives

- Analyze employee attrition patterns using Exploratory Data Analysis (EDA).
- Perform data preprocessing and feature engineering.
- Build a Random Forest classification model.
- Optimize hyperparameters using GridSearchCV.
- Evaluate model performance using classification metrics.
- Interpret predictions using feature importance and permutation importance.

## Dataset

**IBM HR Analytics Employee Attrition & Performance**

- Total Records: 1,470
- Original Features: 35
- Target Variable: `Attrition`
- Classification Type: Binary Classification

Target values:
- `Yes` → Employee leaves.
- `No` → Employee stays.

[Download Dataset from Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Project Workflow

1. Data Understanding
2. Exploratory Data Analysis (EDA)
3. Data Preprocessing
4. Feature Engineering
5. Train-Test Split
6. Random Forest Model Training
7. Hyperparameter Tuning using GridSearchCV
8. Threshold Optimization
9. Model Evaluation
10. Feature Importance and Explainability
11. Model Serialization using Joblib

## Model Development

### Algorithm: Random Forest Classifier

The Random Forest model combines multiple Decision Trees to perform binary classification.

### Hyperparameter Tuning

GridSearchCV was used with 5-fold cross-validation.

Best parameters:

| Parameter | Value |
|---|---:|
| n_estimators | 300 |
| max_depth | 10 |
| min_samples_split | 10 |
| min_samples_leaf | 4 |
| class_weight | balanced |

### Model Performance

The tuned Random Forest model achieved the following results on the test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 82.65% |
| Precision | 46.55% |
| Recall | 57.45% |
| F1-Score | 51.43% |
| ROC-AUC | 79.28% |

The model correctly identified 27 out of 47 employees who actually left.

### Feature Importance

Permutation importance identified the following important features:

1. OverTime
2. EnvironmentSatisfaction
3. NumCompaniesWorked
4. MaritalStatus
5. DistanceFromHome
6. YearsSinceLastPromotion
7. StockOptionLevel
8. MonthlyIncome

OverTime was the strongest predictor according to permutation importance.

## Project Structure

```text
Random Forest/
│
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── models/
│   └── random_forest_pipeline.joblib
│
├── 01_data_understanding.ipynb
├── 02_model_training.ipynb
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project

```bash
cd "Random Forest"
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks in sequence:

- `01_data_understanding.ipynb`
- `02_model_training.ipynb`

### 5. Load the Trained Model

```python
import joblib

model = joblib.load("models/random_forest_pipeline.joblib")
```

## Limitations

- The dataset is imbalanced, with fewer employees leaving than staying.
- The model does not identify every employee who leaves.
- Model predictions represent statistical patterns, not certainty about individual employees.
- Feature importance does not establish causal relationships.

## Future Improvements

- Experiment with XGBoost and other ensemble algorithms.
- Explore SMOTE and other class imbalance techniques.
- Perform SHAP-based model explainability.
- Build an interactive employee attrition prediction dashboard using Streamlit.

## Author

Saharsh Anand

Machine Learning Project | Employee Attrition Prediction