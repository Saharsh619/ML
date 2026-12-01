# 💳 Credit Card Defaulter Prediction

A Machine Learning project that predicts whether a credit card customer is likely to default on their next payment using a Decision Tree Classifier.

## 📌 Project Overview

The objective of this project is to analyze customer financial information and predict the likelihood of credit card payment default.

The project is divided into three major stages:

1. **Data Understanding & Cleaning**
2. **Model Training & Evaluation**
3. **Model Testing & Prediction**

## 📊 Dataset Information

**Dataset:** UCI Credit Card Default Dataset

- Total Records: 30,000
- Total Features: 25
- Missing Values: 0
- Duplicate Records: 0
- Target Variable: `default.payment.next.month`

### Target Distribution

| Class | Customers | Percentage |
|---|---:|---:|
| Non-Defaulters (0) | 23,364 | 77.88% |
| Defaulters (1) | 6,636 | 22.12% |

### Important Features

- `LIMIT_BAL`: Credit limit
- `AGE`: Customer age
- `EDUCATION`: Education level
- `MARRIAGE`: Marital status
- `PAY_0` to `PAY_6`: Previous payment status
- `BILL_AMT1` to `BILL_AMT6`: Previous bill amounts
- `PAY_AMT1` to `PAY_AMT6`: Previous payment amounts

## ⚙️ Project Workflow

### Part 1: Data Understanding & Cleaning

- Load and inspect the raw dataset.
- Analyze data types and statistical distributions.
- Check missing values and duplicate records.
- Identify invalid categorical values.
- Perform exploratory data analysis.
- Analyze correlations and outliers.
- Clean the dataset and save it as `cleaned_credit_data.csv`.

### Part 2: Model Training & Evaluation

- Load the cleaned dataset.
- Separate independent and dependent variables.
- Exclude customer ID from model training.
- Split the dataset into training and testing sets.
- Train a Decision Tree Classifier.
- Evaluate model performance using:
  - Accuracy
  - Precision
  - Recall
  - F1-Score
  - Confusion Matrix
  - ROC-AUC Score
- Visualize the Decision Tree.
- Analyze feature importance.
- Save the trained model as `decision_tree_model.pkl`.

### Part 3: Model Testing & Prediction

- Load the saved Decision Tree model.
- Generate predictions for customer records.
- Calculate default probabilities.
- Display Defaulter or Non-Defaulter predictions.
- Compare predictions with actual labels when available.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## 📁 Project Structure

```text
Credit-Card-Defaulter/
│
├── data/
│   ├── UCI_Credit_Card.csv
│   └── cleaned_credit_data.csv
│
├── models/
│   └── decision_tree_model.pkl
│
├── notebooks/
│   └── Credit_Card_Defaulter.ipynb
│
├── README.md
└── requirements.txt
```

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the project directory

```bash
cd Credit-Card-Defaulter
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Execute the notebook

Run the notebook cells sequentially, starting with data understanding and cleaning, followed by model training and testing.

## 🎯 Project Objectives

- Understand real-world financial datasets.
- Apply data preprocessing techniques.
- Implement a Decision Tree classification algorithm.
- Evaluate classification performance.
- Generate predictions using a trained ML model.
- Understand the practical application of Machine Learning in financial risk assessment.

## 🔮 Future Improvements

- Compare Decision Tree with Random Forest and XGBoost.
- Perform hyperparameter optimization.
- Handle class imbalance more effectively.
- Develop an interactive prediction interface using Streamlit.
- Improve model interpretability.

## ⚠️ Disclaimer

This project is developed for educational and research purposes. Predictions are statistical estimates and should not be used as the sole basis for real-world credit approval or financial decisions.

## 👨‍💻 Author

**Saharsh Anand**

B.Tech Computer Science Engineering

Interested in Machine Learning, Artificial Intelligence and Data Science.
