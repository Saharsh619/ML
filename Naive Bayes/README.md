# 📧 Email Spam Detection Using Naive Bayes

## Overview

This project uses Machine Learning and Natural Language Processing (NLP) to classify emails as **Spam** or **Ham (Not Spam)** using the Multinomial Naive Bayes algorithm.

The goal is to build a model that learns patterns from email text and predicts whether a new email is spam or legitimate.

## Objectives

- Understand and clean the email dataset.
- Perform Exploratory Data Analysis (EDA).
- Convert text into numerical features using NLP techniques.
- Train a Multinomial Naive Bayes classifier.
- Compare CountVectorizer and TF-IDF.
- Evaluate model performance.
- Predict whether custom emails are spam or ham.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| NLTK | NLP (optional for future experiments) |
| Joblib | Model serialization |

## Project Structure

```text
Naive-Bayes/
│
├── data/
│   ├── spam_ham_dataset.csv
│   └── cleaned_spam_ham.csv
│
├── model/
│   ├── spam_model.pkl
│   └── vectorizer.pkl
│
├── 01_data_understanding.ipynb
├── 02_model_training.ipynb
├── 03_model_testing.ipynb
│
├── README.md
└── requirements.txt
```

## Project Workflow

### 1. Data Understanding and Cleaning

Notebook: `01_data_understanding.ipynb`

- Load and inspect the dataset.
- Check missing values and duplicates.
- Remove unnecessary columns.
- Validate spam and ham labels.
- Convert text to lowercase.
- Remove HTML tags and URLs.
- Remove unnecessary whitespace.
- Save the cleaned dataset.

### 2. Model Training

Notebook: `02_model_training.ipynb`

**Exploratory Data Analysis (EDA)**
- Analyze spam and ham distribution.
- Analyze email length.
- Identify frequently occurring words.

**Feature Engineering**
- Split dataset into training and testing sets.
- Apply CountVectorizer (Bag of Words).
- Apply TF-IDF Vectorizer.

**Model Building**
- Train Multinomial Naive Bayes using Bag of Words.
- Train Multinomial Naive Bayes using TF-IDF.

**Model Evaluation**
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Compare both models and select the best-performing model based on F1-score.

### 3. Model Testing

Notebook: `03_model_testing.ipynb`

- Load the saved model and vectorizer.
- Evaluate the selected model on the test dataset.
- Create a custom email prediction function.
- Test individual emails.
- Test multiple emails.
- Display spam and ham probabilities.
- Visualize prediction results.

## Machine Learning Algorithm

### Naive Bayes Classifier

Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem.

Bayes' theorem:

P(A|B) = P(B|A) × P(A) / P(B)

For email classification, the algorithm calculates the probability of an email belonging to the Spam or Ham category based on the words present in the email.

### Feature Extraction Techniques

**1. CountVectorizer (Bag of Words)**

Converts email text into numerical vectors based on word frequency.

**2. TF-IDF (Term Frequency-Inverse Document Frequency)**

Converts text into numerical vectors by considering the importance of words across documents.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the project directory

```bash
cd Naive-Bayes
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Jupyter Notebook

```bash
jupyter notebook
```

Execute the notebooks in the following order:

1. `01_data_understanding.ipynb`
2. `02_model_training.ipynb`
3. `03_model_testing.ipynb`

Run the model-saving cell in notebook 02 before running notebook 03.

## Model Evaluation Metrics

The model is evaluated using:

- **Accuracy:** Overall percentage of correct predictions.
- **Precision:** Percentage of predicted spam emails that are actually spam.
- **Recall:** Percentage of actual spam emails correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Shows correct and incorrect classifications.

Actual evaluation results will be added after model training.

## Future Improvements

- Build an interactive web application using Streamlit.
- Improve text preprocessing techniques.
- Perform hyperparameter tuning.
- Experiment with other classification algorithms.
- Test the model on larger and more diverse email datasets.

## Author

**Saharsh Anand**

B.Tech Computer Science Engineering

## License

This project is created for educational and learning purposes.