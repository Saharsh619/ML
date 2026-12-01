# Customer Segmentation Using K-Means

An Unsupervised Machine Learning project that groups customers based on their purchasing behaviour using **K-Means Clustering** and **RFM (Recency, Frequency, Monetary) Analysis**.

## Project Overview

The objective of this project is to identify different customer groups based on their purchasing patterns. By applying K-Means clustering, we can group customers with similar behaviours and help businesses develop targeted marketing strategies.

## Objectives

- Clean and preprocess raw retail transaction data.
- Perform Exploratory Data Analysis (EDA).
- Extract customer purchasing behaviour using RFM analysis.
- Apply feature scaling and transformation.
- Determine the optimal number of clusters using the Elbow Method and Silhouette Score.
- Train a K-Means clustering model.
- Evaluate the model using testing data.
- Analyze and visualize different customer segments.

## Dataset

**Dataset Name:** Online Retail Dataset

**Input File:** `OnlineRetail.csv`

The dataset contains online retail transaction records with the following attributes:

| Column | Description |
|---|---|
| InvoiceNo | Transaction or invoice identifier |
| StockCode | Product identifier |
| Description | Product description |
| Quantity | Number of products purchased |
| InvoiceDate | Date and time of purchase |
| UnitPrice | Price per unit |
| CustomerID | Unique customer identifier |
| Country | Customer's country |

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Machine Learning Algorithm

### K-Means Clustering

K-Means is an unsupervised machine learning algorithm that divides data points into K clusters based on their similarity.

The algorithm works by:
1. Selecting K initial cluster centroids.
2. Assigning each data point to its nearest centroid.
3. Recalculating cluster centroids.
4. Repeating the process until the clusters converge.

### RFM Analysis

RFM analysis is used to understand customer purchasing behaviour.

| Feature | Meaning | Interpretation |
|---|---|---|
| Recency | Days since the last purchase | Lower value indicates more recent purchases |
| Frequency | Number of unique invoices | Higher value indicates frequent purchases |
| Monetary | Total amount spent | Higher value indicates greater spending |

These three features are used as inputs for the K-Means model.

## Project Workflow

The project is divided into three major parts.

### Part 1: Data Cleaning and Preprocessing

**Notebook:** `01_Data_Cleaning.ipynb`

Tasks performed:

- Load the original dataset.
- Explore dataset structure and statistics.
- Identify and remove duplicate records.
- Handle missing CustomerID values.
- Convert columns into appropriate data types.
- Remove cancelled transactions.
- Remove transactions with non-positive quantities and prices.
- Calculate total transaction amount.
- Save the cleaned dataset.

**Output:** `cleaned_transactions.csv`

### Part 2: Feature Engineering and Model Training

**Notebook:** `02_Model_Training.ipynb`

Tasks performed:

- Load the cleaned dataset.
- Calculate customer-level RFM features.
- Apply logarithmic transformation using `log1p()`.
- Split the dataset into training and testing sets.
- Apply StandardScaler.
- Determine the optimal K using the Elbow Method.
- Evaluate candidate clusters using Silhouette Score.
- Train the final K-Means model.
- Save the trained model and scaler.

**Output Files:**
- `kmeans_model.pkl`
- `scaler.pkl`
- `train_customers.csv`
- `test_customers.csv`

### Part 3: Model Testing and Customer Segmentation

**Notebook:** `03_Model_Testing.ipynb`

Tasks performed:

- Load the saved K-Means model.
- Load the saved scaler.
- Load testing customer data.
- Apply the same feature transformations.
- Predict customer clusters.
- Evaluate clustering performance using Silhouette Score.
- Visualize customer segments.
- Analyze cluster-wise RFM values.
- Save customer segmentation results.

**Output:** `customer_segments.csv`

## Project Structure

```text
Customer_Segmentation/
│
├── OnlineRetail.csv
│
├── 01_Data_Cleaning.ipynb
├── 02_Model_Training.ipynb
├── 03_Model_Testing.ipynb
│
├── cleaned_transactions.csv
│
├── kmeans_model.pkl
├── scaler.pkl
│
├── train_customers.csv
├── test_customers.csv
│
└── customer_segments.csv
```

## Installation and Setup

Clone the repository:

```bash
git clone <your-repository-link>
```

Navigate to the project directory:

```bash
cd Customer_Segmentation
```

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

Start Jupyter Notebook:

```bash
jupyter notebook
```

## How to Run the Project

Execute the notebooks in the following order:

**Step 1:** Run `01_Data_Cleaning.ipynb` to clean the original dataset and generate `cleaned_transactions.csv`.

**Step 2:** Run `02_Model_Training.ipynb` to generate RFM features, train the K-Means model, and save the model and scaler.

**Step 3:** Run `03_Model_Testing.ipynb` to predict customer clusters, evaluate results, and generate customer segmentation output.

## Model Evaluation

The following techniques are used to evaluate the clustering model:

**1. Elbow Method**

Used to identify a suitable number of clusters by analyzing the Within-Cluster Sum of Squares (WCSS), also called inertia.

**2. Silhouette Score**

Measures how well-separated the clusters are.

- Close to +1: Well-separated clusters.
- Close to 0: Overlapping clusters.
- Negative: Potentially incorrect cluster assignments.

## Expected Results

The model groups customers according to their purchasing behaviour.

Possible customer segments include:

- High-value customers
- Frequent customers
- Low-spending customers
- Occasional customers

The actual number and characteristics of the segments depend on the trained model and the resulting cluster profiles.

## Future Improvements

- Develop an interactive Streamlit dashboard.
- Compare K-Means with other clustering algorithms.
- Improve customer segmentation using additional purchasing features.
- Apply PCA for dimensionality reduction and visualization.
- Develop targeted marketing recommendations for each customer segment.

## Author

**Saharsh Anand**

B.Tech Computer Science and Engineering

## Project Domain

Machine Learning | Unsupervised Learning | Customer Analytics | Data Science

---

**If you find this project useful, feel free to star the repository!**