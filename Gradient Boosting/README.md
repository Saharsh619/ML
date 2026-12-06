# Medical Insurance Cost Prediction Using Gradient Boosting

## 📌 Project Overview

This project uses Machine Learning to predict individual medical insurance charges based on customer information such as age, gender, BMI, smoking status, number of children, and geographical region.

A Gradient Boosting Regressor is trained and optimized using GridSearchCV to improve prediction accuracy.

The project covers the complete Machine Learning workflow, from data understanding and preprocessing to model training, evaluation, and prediction.

## 🎯 Objectives

- Understand and analyze medical insurance data.
- Perform data cleaning and exploratory data analysis (EDA).
- Prepare data for Machine Learning.
- Train a Gradient Boosting Regression model.
- Optimize hyperparameters using GridSearchCV.
- Evaluate model performance using regression metrics.
- Predict insurance charges for new customers.

## 📂 Project Structure

```text
Insurance_Claim_Cost/
│
├── data/
│   ├── insurance.csv
│   ├── new_insurance.csv
│   └── prediction_results.csv
│
├── 01_data_understanding.ipynb
├── 02_model_training.ipynb
├── 03_model_testing.ipynb
│
├── gradient_boosting_model.pkl
│
└── README.md
```

## 📊 Dataset Information

**Dataset:** Medical Cost Personal Dataset

**Source:** [Kaggle - Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)

- Total Records: 1,338
- Total Features: 7
- Target Variable: `charges`

### Features

| Feature | Description |
|---|---|
| age | Age of the individual |
| sex | Gender |
| bmi | Body Mass Index |
| children | Number of children |
| smoker | Smoking status |
| region | Residential region |
| charges | Individual medical insurance charges |

## ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## 🔄 Project Workflow

### 1. Data Understanding and Cleaning

Notebook: `01_data_understanding.ipynb`

- Load and inspect the original dataset.
- Analyze data types and statistical information.
- Check missing values and duplicate records.
- Clean categorical variables.
- Perform exploratory data analysis.
- Visualize numerical distributions and outliers.
- Analyze correlations and feature relationships.
- Save the cleaned dataset as `new_insurance.csv`.

### 2. Model Training

Notebook: `02_model_training.ipynb`

- Load the cleaned dataset.
- Separate independent variables (X) and target variable (y).
- Split data into training and testing sets.
- Encode categorical features using One-Hot Encoding.
- Build a preprocessing and modeling Pipeline.
- Train Gradient Boosting Regressor.
- Optimize hyperparameters using GridSearchCV.
- Evaluate initial and optimized models.
- Save the trained model using Joblib.

### 3. Model Testing and Prediction

Notebook: `03_model_testing.ipynb`

- Load the saved Gradient Boosting model.
- Evaluate predictions on unseen test data.
- Compare actual and predicted charges.
- Analyze residual errors.
- Predict insurance charges for new customers.
- Visualize feature importance.
- Save prediction results as `prediction_results.csv`.

## 🧠 Machine Learning Algorithm

### Gradient Boosting Regressor

Gradient Boosting is an ensemble Machine Learning algorithm that combines multiple decision trees sequentially.

Each new tree attempts to correct the errors made by the previous ensemble.

The final prediction is obtained by combining the contributions of all the trees.

### Best Hyperparameters

After applying GridSearchCV with 5-fold cross-validation, the best parameters were:

| Parameter | Optimized Value |
|---|---:|
| n_estimators | 100 |
| learning_rate | 0.05 |
| max_depth | 4 |

## 📈 Model Performance

The optimized Gradient Boosting model achieved the following results on the test dataset:

| Evaluation Metric | Result |
|---|---:|
| MAE | 2470.66 |
| RMSE | 4257.97 |
| R² Score | 0.9013 |

### Evaluation Metrics

- **MAE:** Measures the average absolute difference between actual and predicted insurance charges.
- **RMSE:** Measures prediction error while penalizing larger errors.
- **R² Score:** Measures how much variation in insurance charges is explained by the model.

The model achieved an R² score of approximately 90.13% on the test dataset.

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### 2. Navigate to the project directory

```bash
cd Insurance_Claim_Cost
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

### 4. Run Jupyter Notebook

```bash
jupyter notebook
```

### 5. Execute notebooks in order

1. `01_data_understanding.ipynb`
2. `02_model_training.ipynb`
3. `03_model_testing.ipynb`

**Important:** Keep the dataset inside the `data/` directory and execute notebooks from the project root directory.

## 🔮 Future Improvements

- Compare Gradient Boosting with Random Forest and XGBoost.
- Perform advanced feature engineering.
- Experiment with additional hyperparameter optimization.
- Build an interactive prediction interface using Streamlit.
- Deploy the trained model as a web application.
- Improve model performance on high-cost observations.

## ⚠️ Limitations

This project predicts individual medical insurance charges using a public medical insurance dataset. It does not predict actual insurance claim settlement amounts or claim approval decisions.

Model predictions are estimates based on the patterns learned from the available dataset.

## 👨‍💻 Author

**Saharsh Anand**

B.Tech Computer Science and Engineering Student

Interested in Machine Learning, Artificial Intelligence, and Software Development.

---

⭐ If you find this project interesting, consider giving the repository a star!