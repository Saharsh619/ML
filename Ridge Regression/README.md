# 🏠 House Price Prediction Using Machine Learning

A Machine Learning project that predicts residential house prices using **Ridge Regression**. The project follows an end-to-end ML workflow, including data understanding, exploratory data analysis (EDA), data preprocessing, model training, hyperparameter tuning, evaluation, and deployment through a Streamlit web application.

---

## 📌 Project Overview

House prices depend on several factors, including the property's location, quality, living area, construction year, garage capacity, and other characteristics.

The objective of this project is to develop a Machine Learning model that learns relationships between these features and house prices to generate price predictions.

I implemented **Ridge Regression**, a regularized linear regression algorithm, to predict house prices while managing multicollinearity among input features.

The trained model is integrated into a Streamlit application that allows users to enter house details and receive an estimated price.

---

## 🎯 Project Objectives

- Understand and analyze a real-world housing dataset.
- Perform Exploratory Data Analysis (EDA).
- Handle missing values and clean the dataset.
- Identify important numerical and categorical features.
- Apply feature scaling and categorical encoding.
- Build a Ridge Regression model.
- Optimize model hyperparameters using GridSearchCV.
- Evaluate model performance using regression metrics.
- Develop an interactive web application using Streamlit.

---

## 📂 Dataset Information

**Dataset:** Ames Housing Dataset  
**Source:** Kaggle – House Prices: Advanced Regression Techniques

The dataset contains information about residential properties in Ames, Iowa.

| Dataset Property | Value |
|---|---|
| Original Rows | 1,460 |
| Original Columns | 81 |
| Independent Features | 79 |
| Target Variable | SalePrice |
| Numerical Features | 38 |
| Categorical Features | 43 |
| Missing Values | Present in original dataset |
| Duplicate Rows | 0 |

### Target Variable

`SalePrice` – The sale price of a residential property.

### Important Features

Some of the important features explored during the project include:

| Feature | Description |
|---|---|
| OverallQual | Overall material and finish quality |
| GrLivArea | Above-ground living area |
| GarageCars | Garage capacity in cars |
| GarageArea | Garage area |
| TotalBsmtSF | Total basement area |
| YearBuilt | Original construction year |
| FullBath | Number of full bathrooms |
| Neighborhood | Physical location within Ames |

---

## 🔍 Exploratory Data Analysis (EDA)

EDA was performed to understand the dataset, identify patterns, examine feature relationships, and investigate missing values.

The following analyses were performed:

- Dataset structure and statistical summaries.
- Numerical and categorical feature identification.
- Missing-value analysis.
- Duplicate-value detection.
- SalePrice distribution analysis.
- Outlier visualization using boxplots.
- Correlation analysis.
- Categorical feature analysis using boxplots.
- Identification of highly correlated independent features.

### Key Findings

**1. SalePrice Distribution**

- Mean SalePrice: $180,921.20
- Median SalePrice: $163,000
- Minimum SalePrice: $34,900
- Maximum SalePrice: $755,000

The target variable showed a right-skewed distribution.

**2. Features Most Correlated with SalePrice**

| Feature | Correlation |
|---|---:|
| OverallQual | 0.7910 |
| GrLivArea | 0.7086 |
| GarageCars | 0.6404 |
| GarageArea | 0.6234 |
| TotalBsmtSF | 0.6136 |
| 1stFlrSF | 0.6059 |
| FullBath | 0.5607 |
| TotRmsAbvGrd | 0.5337 |
| YearBuilt | 0.5229 |
| YearRemodAdd | 0.5071 |

**3. Multicollinearity**

Some highly correlated feature pairs were identified:

- GarageCars and GarageArea
- YearBuilt and GarageYrBlt
- GrLivArea and TotRmsAbvGrd
- TotalBsmtSF and 1stFlrSF

Ridge Regression was selected partly because L2 regularization helps manage multicollinearity.

---

## 🧹 Data Cleaning and Preprocessing

Data cleaning was performed to prepare the dataset for Machine Learning.

### 1. Missing Value Treatment

Different strategies were used depending on the meaning of missing values.

| Feature Type | Treatment |
|---|---|
| Missing categorical facility information | Filled with `None` |
| LotFrontage | Neighborhood-wise median |
| GarageYrBlt | Filled with 0 |
| MasVnrArea | Filled with 0 |
| Electrical | Mode imputation |

After cleaning, the dataset contained:

- 1,460 rows
- 81 columns
- 0 missing values
- 0 duplicate rows

### 2. Feature Selection

- `SalePrice` was selected as the target variable.
- `Id` was removed because it is a unique identifier.
- The remaining 79 columns were used as independent features.

`MSSubClass` was converted into a categorical feature because its numerical values represent building classes rather than continuous measurements.

### 3. Train-Test Split

The dataset was divided into training and testing sets.

| Dataset | Samples | Percentage |
|---|---:|---:|
| Training | 1,168 | 80% |
| Testing | 292 | 20% |
| Total | 1,460 | 100% |

`random_state=42` was used to ensure reproducibility.

### 4. Feature Preprocessing

A Scikit-learn Pipeline and ColumnTransformer were implemented.

**Numerical Features:**
- SimpleImputer using median strategy.
- StandardScaler for feature standardization.

**Categorical Features:**
- SimpleImputer using most frequent strategy.
- OneHotEncoder for categorical encoding.
- `handle_unknown='ignore'` to handle previously unseen categories.

The preprocessing and model were combined into a single pipeline to prevent data leakage and ensure consistent transformations.

---

## 🤖 Model Development

### Algorithm: Ridge Regression

Ridge Regression is a regularized version of Linear Regression that uses L2 regularization to reduce the impact of large coefficients.

It was selected because:

- It helps manage multicollinearity.
- It reduces coefficient magnitudes.
- It helps control model complexity.
- It works well with standardized numerical features and one-hot encoded categorical features.

### 1. Baseline Model

The initial Ridge Regression model was trained using the default alpha value.

**Baseline Alpha:** 1.0

### 2. Hyperparameter Tuning

GridSearchCV was used to identify a suitable regularization parameter.

**Alpha values tested:**

```python
[0.01, 0.1, 1, 10, 50, 100, 200, 500, 1000]
```

**Configuration:**

- Cross-validation: 5 folds
- Scoring: Negative Root Mean Squared Error
- Parallel processing: All available CPU cores

**Best Alpha:** 10

**Best Cross-Validation RMSE:** 32,596.35

### 3. Model Comparison

Both models were evaluated on the same test dataset.

| Metric | Baseline Ridge (α = 1) | Tuned Ridge (α = 10) |
|---|---:|---:|
| MAE | 19,209.67 | 19,199.72 |
| MSE | 893,609,161.19 | 937,815,891.91 |
| RMSE | 29,893.30 | 30,623.78 |
| R² Score | 0.8835 | 0.8777 |

**Final Model Selected:** Baseline Ridge Regression (α = 1)

The baseline model was selected because it achieved a lower RMSE and higher R² score than the tuned model.

Although the tuned model achieved a marginally lower MAE, its overall test performance was slightly weaker.

---

## 📊 Final Model Performance

The final selected Ridge Regression model achieved the following results:

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 19,209.67 |
| Mean Squared Error (MSE) | 893,609,161.19 |
| Root Mean Squared Error (RMSE) | 29,893.30 |
| R² Score | 0.8835 |

### Understanding the Results

- **MAE:** The average absolute prediction error is approximately $19,210.
- **RMSE:** The root mean squared prediction error is approximately $29,893.
- **R² Score:** The model explains approximately 88.35% of the variation in house prices on the test dataset.

Overall, the model demonstrates good predictive performance on the test dataset.

---

## 📈 Model Evaluation and Visualization

The model was evaluated using multiple visualizations.

### 1. Actual vs Predicted Prices

A scatter plot was created to compare actual house prices with predicted house prices.

The majority of predictions were relatively close to the ideal prediction line.

However, the model showed some underprediction for expensive properties.

### 2. Residual Distribution

A histogram with a KDE curve was used to examine the distribution of prediction errors.

Most residuals were concentrated around zero, although a positive tail was observed.

### 3. Residuals vs Predicted Prices

This visualization was used to examine prediction errors across different price ranges.

Some variation in residual spread was observed at higher predicted prices, suggesting possible heteroscedasticity.

---

## 🌐 Streamlit Web Application

The trained model was integrated into an interactive web application using Streamlit.

### Application Features

Users can enter the following house characteristics:

- Overall Quality
- Above-ground Living Area
- Garage Capacity
- Garage Area
- Basement Area
- Year Built
- Full Bathrooms
- Neighborhood

After submitting the details, the application generates and displays an estimated house price.

### Application Workflow

1. Load the saved Ridge Regression pipeline.
2. Collect user inputs through Streamlit widgets.
3. Populate remaining features using representative dataset defaults.
4. Convert the input into a Pandas DataFrame.
5. Pass the input through the trained preprocessing pipeline.
6. Generate a house price prediction.
7. Display the estimated price.

**Important:** The current application asks users to provide 8 features. The remaining 71 features are populated using median values for numerical features and most frequent values for categorical features. Therefore, predictions are conditional estimates based on these default assumptions.

---

## 🛠️ Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning and preprocessing |
| Ridge Regression | Predictive modeling |
| GridSearchCV | Hyperparameter tuning |
| Joblib | Model serialization |
| Jupyter Notebook | Model development and experimentation |
| Streamlit | Web application |

---

## 📁 Project Structure

```text
House Price Prediction/
│
├── data/
│   ├── house_prices.csv
│   ├── house_prices_clean.csv
│   └── prediction_results.csv
│
├── models/
│   └── ridge_model.pkl
│
├── 01_data_understanding.ipynb
├── 02_model_training.ipynb
├── 03_model_testing.ipynb
│
├── app.py
│
└── README.md
```

### Notebook Descriptions

| File | Description |
|---|---|
| 01_data_understanding.ipynb | Data understanding, EDA, missing-value analysis, and cleaning |
| 02_model_training.ipynb | Feature preprocessing, Ridge Regression, hyperparameter tuning, and model evaluation |
| 03_model_testing.ipynb | Loading the saved model, testing predictions, and residual analysis |
| app.py | Interactive Streamlit application |

---

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### 2. Navigate to the Project Directory

```bash
cd "House Price Prediction"
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib streamlit jupyter
```

### 5. Run the Jupyter Notebooks

```bash
jupyter notebook
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

**Note:** The `data/` and `models/` directories must contain the required CSV and model files for the application to run.

---

## 🚀 Future Improvements

Although the current model achieves an R² score of approximately 0.8835, several improvements can be explored:

- Experiment with log transformation of the target variable.
- Perform advanced feature engineering.
- Experiment with ElasticNet and Lasso Regression.
- Compare Ridge Regression with Random Forest, XGBoost, and CatBoost.
- Perform more extensive hyperparameter optimization.
- Improve predictions for high-value properties.
- Add more input fields to the Streamlit application.
- Improve input validation and error handling.
- Deploy the application using Streamlit Community Cloud.
- Add interactive visualizations and prediction insights.

---

## 📚 Learning Outcomes

Through this project, I gained practical experience in:

- Working with real-world datasets.
- Performing Exploratory Data Analysis.
- Handling missing values.
- Understanding numerical and categorical features.
- Building Scikit-learn preprocessing pipelines.
- Understanding Ridge Regression and L2 regularization.
- Performing hyperparameter tuning using GridSearchCV.
- Evaluating regression models.
- Performing residual analysis.
- Saving and loading trained Machine Learning pipelines.
- Building interactive ML applications using Streamlit.

---

## 👨‍💻 Author

**Saharsh Anand**

B.Tech Computer Science and Engineering Student

Interested in Machine Learning, Artificial Intelligence, and Software Development.

---

## ⭐ Acknowledgements

- Kaggle for providing the Ames Housing dataset.
- Scikit-learn for Machine Learning tools and preprocessing utilities.
- Streamlit for providing the framework to build the interactive application.

---

If you found this project interesting, consider giving the repository a ⭐!