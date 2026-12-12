# Customer Churn Prediction Using XGBoost

## 📌 Project Overview

Customer Churn Prediction is a Machine Learning project that predicts whether a telecom customer is likely to leave a company (churn) or continue using its services.

This project uses the **XGBoost Classifier** to identify customers at risk of leaving based on their demographic information, account details, subscribed services, and billing information.

The goal is to help telecom companies identify high-risk customers and take proactive retention measures.

## 🎯 Objectives

- Understand and analyze customer data.
- Perform data cleaning and preprocessing.
- Apply Machine Learning using XGBoost.
- Handle class imbalance in the dataset.
- Optimize model performance using RandomizedSearchCV.
- Evaluate the model using multiple classification metrics.
- Predict churn probability for new customers.

## 📂 Project Structure

```text
XGBoost Customer Churn/
│
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── cleaned_customer_churn.csv
│
├── 01_data_understanding.ipynb
├── 02_model_training.ipynb
├── 03_model_testing.ipynb
│
├── xgboost_churn_model.pkl
├── xgboost_churn_optimized.pkl
│
└── README.md
```

## 📊 Dataset

**Dataset:** IBM Telco Customer Churn Dataset

The dataset contains customer information from a telecommunications company.

- Total Records: 7,043
- Total Features: 21
- Target Variable: `Churn`

The target variable contains two classes:

- `Yes` – Customer has churned.
- `No` – Customer has not churned.

### Data Preprocessing

The following preprocessing steps were performed:

- Removed the `customerID` column.
- Converted `TotalCharges` into a numerical data type.
- Handled missing values in `TotalCharges`.
- Separated numerical and categorical features.
- Applied One-Hot Encoding to categorical variables.
- Split the dataset into training and testing sets (80:20).
- Used stratified sampling to maintain class distribution.

## 🛠️ Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Jupyter Notebook

## 🤖 Machine Learning Workflow

### 1. Data Understanding
Explored the dataset to understand its structure, features, missing values, and customer distribution.

### 2. Data Cleaning
Handled missing values, converted data types, and removed unnecessary columns.

### 3. Feature Engineering & Preprocessing
Applied One-Hot Encoding to categorical variables using Scikit-learn's `ColumnTransformer`.

### 4. Model Training
Trained an XGBoost Classifier with parameters including:

- `n_estimators`
- `learning_rate`
- `max_depth`
- `subsample`
- `colsample_bytree`

### 5. Handling Class Imbalance
Used `scale_pos_weight` to account for the imbalance between churn and non-churn customers.

### 6. Hyperparameter Optimization
Used `RandomizedSearchCV` with Stratified K-Fold Cross-Validation to search for better model parameters.

### 7. Model Evaluation
Evaluated the model using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve

## 📈 Model Performance

The optimized XGBoost model achieved the following results on the test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 75.73% |
| Precision | 52.84% |
| Recall | 79.68% |
| F1-Score | 63.54% |
| ROC-AUC | 84.77% |

### Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| No Churn | 0.91 | 0.74 | 0.82 |
| Churn | 0.53 | 0.80 | 0.64 |

**Observation:** The model achieves approximately 80% recall for churn customers, meaning it identifies a substantial proportion of customers who actually churned.

## 🔍 New Customer Prediction

The trained model can predict churn for new customer records.

Example prediction:

```text
========================================
CUSTOMER CHURN PREDICTION
========================================
Prediction: Churn
Churn Probability: 87.5%
Customer Risk: High Risk
========================================
```

The customer risk categories are based on probability thresholds:

- **High Risk:** Churn probability ≥ 70%
- **Medium Risk:** Churn probability ≥ 40% and < 70%
- **Low Risk:** Churn probability < 40%

These thresholds are business-defined categories used to interpret model predictions.

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone <your-github-repository-link>
```

### 2. Navigate to the Project Directory

```bash
cd "XGBoost Customer Churn"
```

### 3. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Run the notebooks in the following order:

1. `01_data_understanding.ipynb`
2. `02_model_training.ipynb`
3. `03_model_testing.ipynb`

## 💾 Saved Models

Two trained models are saved in the project directory:

| File | Description |
|---|---|
| `xgboost_churn_model.pkl` | Baseline XGBoost pipeline |
| `xgboost_churn_optimized.pkl` | Hyperparameter-optimized XGBoost pipeline |

The optimized model includes preprocessing and classification steps in a single Scikit-learn Pipeline.

## 🚀 Future Improvements

- Develop an interactive web application using Streamlit.
- Improve model performance through further hyperparameter tuning.
- Explore feature selection techniques.
- Perform model explainability using SHAP.
- Deploy the model as a web application or API.
- Monitor model performance on new customer data.

## 👨‍💻 Author

**Saharsh Anand**

B.Tech Computer Science and Engineering Student

Interested in Machine Learning, Artificial Intelligence, and Data Science.

---

⭐ If you find this project useful, consider giving the repository a star!