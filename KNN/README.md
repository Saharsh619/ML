# Cardiovascular Disease Prediction using Machine Learning (KNN)

A Machine Learning project that predicts the presence of cardiovascular disease in patients based on medical and lifestyle-related features such as age, BMI, blood pressure, cholesterol, glucose level, smoking status, and physical activity.

The project follows an end-to-end Machine Learning workflow, starting from data understanding and preprocessing to feature engineering, KNN model training, hyperparameter tuning, and evaluation.

## Project Overview

The objective of this project is to build a classification model that predicts whether a patient has cardiovascular disease using the K-Nearest Neighbors (KNN) algorithm.

Using a cardiovascular disease dataset from Kaggle, I performed data exploration, handled invalid records, engineered relevant features, optimized KNN hyperparameters, and evaluated the model using classification metrics and ROC-AUC.

## Project Structure

```text
KNN/
│
├── data/
│   ├── cardio_train.csv
│   ├── cardio_cleaned.csv
│   └── final_knn_model.pkl
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   └── 02_model_training.ipynb
│
└── README.md
```

## Project Workflow

### 1. Data Understanding and Exploratory Data Analysis

Notebook: `01_data_understanding.ipynb`

- Loaded and explored the cardiovascular disease dataset.
- Analysed dataset shape and data types.
- Checked missing values and duplicate records.
- Examined statistical distributions of numerical features.
- Identified suspicious and invalid blood pressure readings.
- Visualized numerical features using boxplots.
- Analysed relationships between patient health indicators.

### 2. Data Cleaning and Preprocessing

- Removed the irrelevant `id` column.
- Checked and handled duplicate records.
- Verified missing values.
- Converted age from days into years.
- Identified invalid systolic and diastolic blood pressure readings.
- Removed records with invalid blood pressure values using predefined data-quality conditions.
- Created a separate cleaned dataset for model development.

Blood pressure filtering criteria:

- Systolic BP between 50 and 250.
- Diastolic BP between 30 and 200.
- Systolic BP must be greater than diastolic BP.

### 3. Feature Engineering

Created a new feature called `bmi` (Body Mass Index).

Formula:

BMI = Weight (kg) / Height (m)²

Compared three feature configurations:

- **Original Features:** Used height and weight separately.
- **BMI Replacement:** Replaced height and weight with BMI.
- **BMI Addition:** Added BMI while retaining height and weight.

#### Feature Comparison Results

Five-fold Stratified Cross-Validation:

| Feature Set | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Original Features | 72.59% | 74.45% | 67.91% | 71.03% |
| BMI Replacement | 72.75% | 74.35% | 68.58% | 71.35% |
| BMI Addition | 72.43% | 74.48% | 67.34% | 70.73% |

**Observation:** BMI Replacement achieved the best accuracy, recall, and F1-score among the three configurations. Therefore, it was selected for further model training.

### 4. Model Training

Notebook: `02_model_training.ipynb`

- Loaded the cleaned dataset.
- Separated independent features (X) and target variable (y).
- Used an 80:20 train-test split.
- Applied Stratified Sampling to maintain class distribution.
- Standardized numerical features using StandardScaler.
- Trained the K-Nearest Neighbors classification model.
- Experimented with different K values.
- Evaluated model performance using accuracy and classification metrics.

**Algorithm:** K-Nearest Neighbors (KNN)

**Train-Test Split:**
- Training data: 80%
- Testing data: 20%

### 5. Hyperparameter Tuning

Used `GridSearchCV` with 5-fold cross-validation to find the optimal KNN parameters.

Parameters explored:

- `n_neighbors`
- `metric`
- `weights`

**Best Parameters:**

| Parameter | Value |
|---|---|
| Number of Neighbors | 31 |
| Distance Metric | Manhattan |
| Voting Weights | Uniform |

**Best Cross-Validation F1 Score:** 0.7148

### 6. Baseline Comparison

Compared the KNN model against simple baseline classifiers.

| Model | Accuracy |
|---|---:|
| Random Classifier | Approximately 50% |
| Majority Classifier | Approximately 50% |
| KNN with BMI | 72.75% |

**Observation:** The KNN model performed significantly better than the baseline classifiers, indicating that the dataset contains useful patterns for cardiovascular disease classification.

## Model Evaluation

The final KNN model was evaluated using classification metrics, a confusion matrix, and an ROC curve.

### Confusion Matrix

| | Predicted: No Disease | Predicted: Disease |
|---|---:|---:|
| Actual: No Disease | 5,364 | 1,577 |
| Actual: Disease | 2,160 | 4,635 |

### ROC-AUC Score

| Evaluation Metric | Result |
|---|---:|
| ROC-AUC | 0.789 |

### Results Interpretation

- The model correctly classified 5,364 patients without cardiovascular disease.
- The model correctly classified 4,635 patients with cardiovascular disease.
- 1,577 patients were incorrectly classified as having cardiovascular disease.
- 2,160 patients with cardiovascular disease were incorrectly classified as not having the disease.
- The ROC-AUC score of 0.789 indicates useful classification and discrimination capability.

The false-negative predictions indicate an important area for further improvement, particularly in identifying positive cardiovascular disease cases.

## Technologies Used

- **Python** – Programming language
- **Pandas** – Data manipulation and preprocessing
- **NumPy** – Numerical operations
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical data visualization
- **Scikit-learn** – Machine Learning, preprocessing, hyperparameter tuning, and model evaluation
- **Joblib** – Saving and loading the trained model
- **Jupyter Notebook** – Development environment

## How to Run the Project

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the Project Directory

```bash
cd KNN
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

### 5. Download the Dataset

Download the cardiovascular disease dataset from Kaggle:

https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset

Place `cardio_train.csv` inside the `data` directory.

### 6. Run Jupyter Notebook

```bash
jupyter notebook
```

### 7. Execute the Notebooks in Order

1. Open `01_data_understanding.ipynb` to explore, clean, and preprocess the dataset.
2. Open `02_model_training.ipynb` to perform feature engineering, train the KNN model, optimize hyperparameters, and evaluate performance.

## Future Improvements

- Further optimize KNN hyperparameters.
- Perform feature selection and permutation importance analysis.
- Experiment with different distance metrics.
- Optimize classification thresholds to improve positive-class recall.
- Analyse and reduce false-negative predictions.
- Evaluate the model using an untouched holdout dataset.
- Improve model interpretability and prediction reliability.

## Limitations

- The model is trained using a single publicly available dataset.
- KNN performance depends on feature selection, scaling, and distance calculations.
- The model produces false-positive and false-negative predictions.
- Results may not generalize to different patient populations.
- The model has not undergone clinical validation and should not be used for medical diagnosis.

## Conclusion

This project demonstrates the implementation of the K-Nearest Neighbors algorithm for cardiovascular disease classification using patient health indicators.

Through data cleaning, exploratory data analysis, feature engineering, feature scaling, and hyperparameter tuning, the KNN model achieved a cross-validation accuracy of approximately **72.75%** and a final reported ROC-AUC score of **0.789**.

The project highlights the importance of feature engineering, distance-based classification, and systematic model evaluation in developing Machine Learning classification systems.

## Author

**Saharsh Anand**

B.Tech Computer Science Engineering

Interested in Machine Learning, Artificial Intelligence, and Data Science.

GitHub: [Saharsh619](https://github.com/Saharsh619)