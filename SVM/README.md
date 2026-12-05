# Handwritten Digit Classification using SVM

A Machine Learning project that recognizes handwritten digits (0–9) using a Support Vector Machine (SVM) classifier. The project includes data preprocessing, model training, hyperparameter optimization, model evaluation, and an interactive Streamlit application for digit prediction.

## Project Overview

The objective of this project is to build a classification model capable of identifying handwritten digits from images.

The model uses the Scikit-learn Digits dataset and Support Vector Machine (SVM) with an RBF kernel to classify handwritten digits.

## Dataset

**Source:** Scikit-learn Digits Dataset

- Total Samples: 1,797
- Image Dimensions: 8 × 8 pixels
- Number of Classes: 10 (0–9)
- Features: 64 pixels per image
- Pixel Intensity: 0–16

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Support Vector Machine (SVM)
- Streamlit
- Pillow
- Joblib

## Project Workflow

### 1. Data Understanding
- Loaded the handwritten digits dataset.
- Explored dataset dimensions and class distribution.
- Visualized handwritten digit samples.
- Analyzed pixel intensity values.

### 2. Data Preprocessing
- Split the dataset into training and testing sets (80:20).
- Applied StandardScaler for feature standardization.
- Prepared data for SVM classification.

### 3. Model Training
- Implemented Linear SVM.
- Implemented RBF Kernel SVM.
- Compared model performance.

### 4. Hyperparameter Tuning
- Used GridSearchCV for hyperparameter optimization.
- Applied 5-fold cross-validation.
- Optimized C and Gamma parameters.
- Selected the best-performing model.

### 5. Model Evaluation
Evaluated the model using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

### 6. Interactive Prediction
Developed a Streamlit application that allows users to:
- Draw handwritten digits using a mouse.
- Convert drawings into 8 × 8 pixel images.
- Predict digits using the trained SVM model.
- View the processed image and prediction.

## Project Structure

```text
SVM/
│
├── 01_data_understanding.ipynb
├── 02_data_preprocessing.ipynb
├── 03_model_training.ipynb
├── 04_model_evaluation.ipynb
│
├── models/
│   └── best_svm_model.pkl
│
├── app.py
├── processed_digits.npz
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Handwritten-Digit-Classification.git
```

### 2. Navigate to the project directory

```bash
cd Handwritten-Digit-Classification
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

Draw a handwritten digit and click the Predict Digit button to see the model's prediction.

## Model Architecture

The classification pipeline consists of:

1. Input handwritten digit image.
2. Image preprocessing and feature extraction.
3. StandardScaler for feature standardization.
4. SVM classifier with RBF kernel.
5. Predicted digit output.

## Results

Model performance is evaluated using accuracy, precision, recall, F1-score and confusion matrix.

Actual evaluation scores and optimized hyperparameters will be added after final model evaluation.

## Future Improvements

- Upgrade from the 8 × 8 Digits dataset to the MNIST dataset (28 × 28).
- Improve image preprocessing and digit centering.
- Experiment with additional SVM kernels.
- Improve prediction performance on user-drawn digits.
- Deploy the application online.

## Learning Outcomes

Through this project, I explored:

- Supervised Machine Learning.
- Support Vector Machine classification.
- Feature scaling and preprocessing.
- Kernel-based learning.
- Hyperparameter optimization.
- Cross-validation.
- Model evaluation.
- Building interactive ML applications using Streamlit.

---

**Developed as a Machine Learning project using Python and Scikit-learn.**