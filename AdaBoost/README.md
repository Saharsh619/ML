# Credit Card Fraud Detection Using AdaBoost

A Machine Learning project that detects fraudulent credit card transactions using the AdaBoost (Adaptive Boosting) classification algorithm.

The project focuses on handling highly imbalanced transaction data, improving fraud detection performance through SMOTE, and optimizing classification thresholds to reduce false-positive predictions.

## Project Overview

Credit card fraud detection is a binary classification problem where the objective is to distinguish between legitimate and fraudulent transactions.

The dataset contains 284,807 transactions, of which only 492 are fraudulent, making it a highly imbalanced classification problem.

This project implements an AdaBoost classifier to identify suspicious transactions while evaluating the trade-off between Precision and Recall.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Joblib
- Jupyter Notebook

## Project Structure

```text
AdaBoost/
│
├── data/
│   ├── creditcard.csv
│   └── processed_data.csv
│
├── 01_data_understanding.ipynb
├── 02_model_training.ipynb
├── 03_model_testing.ipynb
│
├── adaboost_model.pkl
├── model_config.pkl
│
├── README.md
└── .gitignore
```

## Dataset Information

The project uses the Credit Card Fraud Detection dataset.

Dataset characteristics:

| Attribute | Value |
|---|---:|
| Total Transactions | 284,807 |
| Legitimate Transactions | 284,315 |
| Fraudulent Transactions | 492 |
| Total Features | 30 |
| Target Variable | Class |

The target variable:

- `0` – Legitimate transaction
- `1` – Fraudulent transaction

The dataset contains anonymized PCA-transformed features (V1–V28), along with Time and Amount.

## Project Workflow

### 1. Data Understanding

- Loaded and inspected the dataset.
- Checked missing values and duplicate records.
- Analyzed the distribution of legitimate and fraudulent transactions.
- Visualized feature distributions.
- Examined transaction amount and time distributions.

### 2. Data Cleaning

- Identified duplicate records.
- Removed duplicate observations.
- Checked missing values.
- Prepared the cleaned dataset for model training.

### 3. Handling Class Imbalance

The dataset contains significantly fewer fraudulent transactions than legitimate transactions.

SMOTE (Synthetic Minority Over-sampling Technique) was applied to the training dataset to balance the classes.

Class distribution after SMOTE:

| Class | Transactions |
|---|---:|
| Legitimate | 226,602 |
| Fraud | 226,602 |

SMOTE was applied only to training data to prevent data leakage.

### 4. Model Training

The AdaBoost classifier was trained using Decision Tree estimators.

Initial model parameters:

- Base estimator: Decision Tree
- Maximum depth: 1
- Number of estimators: 100
- Learning rate: 0.5

### 5. Hyperparameter Tuning

RandomizedSearchCV was used to identify suitable hyperparameters.

Best parameters:

| Parameter | Value |
|---|---:|
| n_estimators | 200 |
| learning_rate | 0.5 |
| max_depth | 3 |

Best Cross-Validation PR-AUC: **0.8636**

### 6. Model Testing

The trained model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve

### 7. Decision Threshold Optimization

The default classification threshold of 0.5 was investigated using a separate validation dataset.

The threshold was selected by maximizing the validation F1-score.

This helped reduce false-positive predictions while maintaining useful fraud detection performance.

## Model Performance

### Baseline vs Tuned vs Threshold Optimized

| Metric | Baseline | Tuned | Threshold Optimized |
|---|---:|---:|---:|
| Accuracy | 98.43% | 99.72% | 99.96% |
| Precision | 8.35% | 35.87% | 98.61% |
| Recall | 84.21% | 84.21% | 74.74% |
| F1-score | 15.19% | 50.31% | 85.03% |
| ROC-AUC | 96.52% | 97.47% | - |
| PR-AUC | 69.60% | 81.59% | - |

### Final Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,650 | 1 |
| Actual Fraud | 24 | 71 |

### Key Observations

- Achieved 98.61% Precision after threshold optimization.
- Detected 74.74% of fraudulent transactions.
- Reduced false-positive predictions to just one transaction in the test set.
- Improved F1-score from 15.19% to 85.03%.
- Achieved a strong PR-AUC of 0.8159 with the tuned model.

The final threshold prioritizes high precision. However, the reduction in Recall means some fraudulent transactions remain undetected.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Saharsh619/ML.git
```

### 2. Navigate to the Project

```bash
cd ML/AdaBoost
```

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib jupyter
```

### 6. Run Jupyter Notebook

```bash
jupyter notebook
```

Execute the notebooks in the following order:

1. `01_data_understanding.ipynb`
2. `02_model_training.ipynb`
3. `03_model_testing.ipynb`

## Model Files

The trained model and configuration are saved using Joblib:

- `adaboost_model.pkl` – Trained AdaBoost pipeline.
- `model_config.pkl` – Selected decision threshold and evaluation metrics.

## Future Improvements

- Develop a Streamlit-based fraud detection interface.
- Experiment with XGBoost and other ensemble algorithms.
- Explore different sampling techniques.
- Improve Recall while maintaining high Precision.
- Perform additional validation on unseen transaction data.
- Implement real-time fraud prediction.

## Author

**Saharsh Anand**

B.Tech Computer Science Engineering  
Interested in Machine Learning, Artificial Intelligence and Data Science.

GitHub: [Saharsh619](https://github.com/Saharsh619)

---

*This project is developed for educational and experimental purposes. The reported test results should not be interpreted as evidence of production readiness.*