# Customer Spending Prediction Using CatBoost

## 📌 Project Overview

Customer Spending Prediction is a Machine Learning regression project that predicts how much a customer is likely to spend based on their demographic information, income, purchasing behaviour, and customer engagement.

This project uses **CatBoost Regressor**, a gradient boosting algorithm that handles categorical features natively.

The objective is to understand customer spending patterns and estimate total customer spending to help businesses make better marketing and customer segmentation decisions.

## 🎯 Project Objectives

- Understand and analyze customer data.
- Perform data cleaning and preprocessing.
- Handle missing values and investigate outliers.
- Perform Exploratory Data Analysis (EDA).
- Create meaningful features using feature engineering.
- Train a CatBoost Regression model.
- Optimize hyperparameters using RandomizedSearchCV.
- Evaluate model performance using regression metrics.
- Predict spending for new customers.

## 📂 Project Structure

```text
Customer Spending Prediction/
│
├── data/
│   ├── marketing_campaign.csv
│   └── cleaned_customer_spending.csv
│
├── 01_data_understanding.ipynb
├── 02_model_training.ipynb
├── 03_model_testing.ipynb
│
├── catboost_spending_model.pkl
├── catboost_spending_optimized.pkl
│
├── catboost_info/
│
└── README.md
```

## 📊 Dataset Description

**Dataset:** Customer Personality Analysis

**Source:** Kaggle – Customer Personality Analysis

The dataset contains customer demographic information, purchasing behaviour, campaign responses, and product spending details.

### Dataset Information

| Parameter | Value |
|---|---:|
| Original Records | 2,240 |
| Original Columns | 29 |
| Final Records | 2,236 |
| Final Columns | 21 |
| Input Features | 20 |
| Target Variable | MntTotal |

### Important Features

| Feature | Description |
|---|---|
| Education | Customer education level |
| Marital_Status | Customer marital status |
| Income | Customer income |
| Kidhome | Number of children at home |
| Teenhome | Number of teenagers at home |
| Recency | Days since the last purchase |
| NumWebPurchases | Number of web purchases |
| NumCatalogPurchases | Number of catalog purchases |
| NumStorePurchases | Number of store purchases |
| NumWebVisitsMonth | Website visits per month |
| Age | Customer age |
| Customer_Tenure_Days | Customer relationship duration |

## 🧹 Data Preprocessing

The following preprocessing steps were performed:

1. Loaded and explored the dataset.
2. Identified missing values and duplicate records.
3. Handled 24 missing Income values using median imputation.
4. Investigated unusual birth years and income values.
5. Removed three records with birth years before 1940.
6. Removed one extreme income record (666666).
7. Retained other high-income and product-spending observations.
8. Removed the customer ID and constant columns.
9. Converted customer registration dates into datetime format.
10. Created new features using feature engineering.

### Feature Engineering

**1. Age**

Calculated customer age using:

```python
Age = 2014 - Year_Birth
```

**2. Customer Tenure**

Calculated the number of days since customer registration using December 31, 2014, as the reference date.

**3. Total Spending (Target Variable)**

Created a new target variable called `MntTotal` by adding spending across six product categories.

```python
MntTotal = (
    MntWines +
    MntFruits +
    MntMeatProducts +
    MntFishProducts +
    MntSweetProducts +
    MntGoldProds
)
```

The six original spending columns were excluded from the model inputs to prevent target leakage.

## 📈 Exploratory Data Analysis (EDA)

Performed multiple visualizations to understand customer spending patterns.

The analysis included:

- Distribution of total customer spending.
- Income distribution and outlier investigation.
- Customer spending by education.
- Customer spending by marital status.
- Relationship between age and total spending.
- Correlation analysis using a heatmap.
- Feature importance visualization.

### Key Findings

- Customer spending follows a right-skewed distribution.
- Income is the most important feature in the trained model.
- Catalog purchases and store purchases contribute significantly to spending predictions.
- Age alone does not explain customer spending patterns.
- Customer tenure also provides useful predictive information.

## 🤖 Machine Learning Model

### Algorithm: CatBoost Regressor

CatBoost is a gradient boosting algorithm based on decision trees.

It was selected because:

- It handles categorical features natively.
- It supports numerical and categorical data.
- It can capture nonlinear relationships.
- It uses regularization techniques to help control overfitting.

### Categorical Features

The following categorical features were passed directly to CatBoost:

- Education
- Marital_Status

No manual One-Hot Encoding was required.

### Model Training Configuration

The baseline model used the following parameters:

| Parameter | Value |
|---|---:|
| Iterations | 1000 |
| Learning Rate | 0.05 |
| Depth | 6 |
| Loss Function | RMSE |
| Evaluation Metric | RMSE |
| Random Seed | 42 |

### Train-Test Split

The dataset was divided into:

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 1,788 | 80% |
| Testing | 448 | 20% |

Random state: `42`

## ⚙️ Hyperparameter Optimization

Used `RandomizedSearchCV` with 3-fold cross-validation to explore different CatBoost hyperparameters.

The search included:

- Iterations
- Learning Rate
- Tree Depth
- L2 Leaf Regularization
- Random Strength

### Best Hyperparameters

| Parameter | Optimized Value |
|---|---:|
| Depth | 8 |
| Iterations | 989 |
| Learning Rate | 0.0204 |
| L2 Leaf Regularization | 4.2262 |
| Random Strength | 2.5893 |

Best Cross-Validation RMSE: **202.65**

## 📊 Model Performance

Two models were evaluated using the same test dataset.

### Baseline vs Optimized CatBoost

| Metric | Baseline Model | Optimized Model |
|---|---:|---:|
| MAE | **103.01** | 108.85 |
| RMSE | **196.06** | 197.04 |
| R² Score | **0.8980** | 0.8970 |

### Understanding the Metrics

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted spending.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors more heavily.
- **R² Score:** Measures how much variation in customer spending is explained by the model.

### Final Model Selection

The baseline CatBoost model performed slightly better than the optimized model across all three evaluation metrics.

Therefore, the baseline model was selected as the preferred model for new customer predictions.

The baseline model achieved an R² score of approximately **89.80%**.

## 🔍 Feature Importance

The top features influencing the baseline model's predictions were:

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | Income | 25.55 |
| 2 | NumCatalogPurchases | 22.33 |
| 3 | NumStorePurchases | 10.45 |
| 4 | Customer_Tenure_Days | 7.25 |
| 5 | NumWebPurchases | 6.27 |
| 6 | Teenhome | 4.19 |
| 7 | NumWebVisitsMonth | 3.85 |
| 8 | Recency | 3.12 |
| 9 | AcceptedCmp5 | 2.97 |
| 10 | Age | 2.71 |

**Observation:** Income and catalog purchases were the two most influential features in the model.

Feature importance indicates predictive contribution, not causation.

## 💡 New Customer Prediction

The trained model can predict total spending for a new customer using their demographic and purchasing information.

### Example Prediction

```text
========================================
CUSTOMER SPENDING PREDICTION
========================================
Predicted Spending: 962.44
Customer Category: Medium Spender
========================================
```

### Spending Categories

The predicted spending was divided into three business-defined categories:

| Category | Spending Range |
|---|---|
| Low Spender | Below 300 |
| Medium Spender | 300–999.99 |
| High Spender | 1000 and above |

These thresholds are illustrative business rules and are not learned by the regression model.

## 🛠️ Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- CatBoost
- SciPy
- Joblib
- Jupyter Notebook

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone <your-github-repository-link>
```

### 2. Navigate to the Project Directory

```bash
cd "Customer Spending Prediction"
```

### 3. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn catboost scipy joblib jupyter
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

| Model File | Description |
|---|---|
| `catboost_spending_model.pkl` | Baseline CatBoost model |
| `catboost_spending_optimized.pkl` | Hyperparameter-optimized CatBoost model |

The baseline model is the preferred model based on the observed test-set metrics.

## 🚀 Future Improvements

- Build an interactive application using Streamlit.
- Improve model performance through additional hyperparameter tuning.
- Apply SHAP for better model explainability.
- Investigate large prediction errors.
- Explore customer segmentation using clustering algorithms.
- Deploy the trained model as a web application or API.
- Monitor model performance on new customer data.

## 👨‍💻 Author

**Saharsh Anand**

B.Tech Computer Science and Engineering Student

Interested in Machine Learning, Artificial Intelligence, and Data Science.

---

⭐ If you find this project useful, consider giving the repository a star!