# Customer Segmentation Using Hierarchical Clustering

## 1. Project Overview

This project focuses on segmenting customers based on their purchasing behaviour using Unsupervised Machine Learning.

The main objective is to identify different groups of customers based on their Annual Income and Spending Score using Agglomerative Hierarchical Clustering.

The project also includes an interactive Streamlit web application where users can enter customer details and identify their corresponding customer segment.

## 2. Project Objectives

- Identify different customer purchasing behaviour patterns.
- Group customers based on annual income and spending score.
- Implement Agglomerative Hierarchical Clustering.
- Determine the optimal number of clusters using Dendrogram and Silhouette Score.
- Evaluate clustering performance using different evaluation metrics.
- Build an interactive frontend using Streamlit.

## 3. Dataset Information

**Dataset:** Mall Customers Dataset

The dataset contains 200 customer records and 5 features.

| Feature | Description |
|---|---|
| CustomerID | Unique customer identifier |
| Gender | Customer gender |
| Age | Customer age |
| Annual Income (k$) | Customer's annual income in thousands |
| Spending Score (1-100) | Customer spending behaviour score |

### Data Preprocessing

- Checked missing values.
- Checked duplicate records.
- Analyzed numerical and categorical features.
- Performed Exploratory Data Analysis (EDA).
- Selected Annual Income and Spending Score for clustering.
- Applied StandardScaler for feature scaling.

## 4. Exploratory Data Analysis (EDA)

Performed the following visualizations:

- Gender Distribution
- Age Distribution
- Annual Income Distribution
- Spending Score Distribution
- Annual Income vs Spending Score
- Feature Correlation Heatmap

### Key Observations

- The dataset contains 200 customers.
- No missing values were found.
- No duplicate records were found.
- Annual Income and Spending Score show different customer behaviour patterns.
- Customers can be grouped into different purchasing behaviour categories.

## 5. Machine Learning Algorithm

**Algorithm:** Agglomerative Hierarchical Clustering

**Approach:** Bottom-up clustering

**Linkage Methods Explored:**
- Single Linkage
- Complete Linkage
- Average Linkage
- Ward Linkage

Ward Linkage was selected for the final model because it minimizes the increase in within-cluster variance during cluster merging.

### Feature Scaling

Used StandardScaler to standardize the selected features.

Formula:

Z = (X - Mean) / Standard Deviation

This ensures that both features contribute appropriately to distance calculations.

## 6. Optimal Number of Clusters

Used Dendrogram Analysis and Silhouette Score to determine the number of clusters.

Tested cluster counts from 2 to 10.

The highest Silhouette Score was obtained with 5 clusters.

**Selected Parameters:**

- Number of Clusters: 5
- Linkage Method: Ward
- Distance Metric: Euclidean Distance

### Silhouette Score Results

| Number of Clusters | Silhouette Score |
|---|---:|
| 2 | 0.3842 |
| 3 | 0.4610 |
| 4 | 0.4926 |
| 5 | 0.5538 |
| 6 | 0.5387 |
| 7 | 0.5198 |
| 8 | 0.4309 |
| 9 | 0.4377 |
| 10 | 0.4339 |

## 7. Model Evaluation

Evaluated the clustering results using three metrics.

| Evaluation Metric | Score |
|---|---:|
| Silhouette Score | 0.5538 |
| Davies-Bouldin Index | 0.5779 |
| Calinski-Harabasz Score | 244.4103 |

These metrics help evaluate cluster separation and compactness.

## 8. Customer Segmentation Results

The model identified five customer segments.

| Cluster | Customer Segment | Customers |
|---|---|---:|
| 0 | High Income - Low Spending | 32 |
| 1 | High Income - High Spending | 39 |
| 2 | Medium Income - Medium Spending | 85 |
| 3 | Low Income - High Spending | 21 |
| 4 | Low Income - Low Spending | 23 |

### Business Insights

**High Income - High Spending**
- Customers with relatively high income and spending scores.
- Potentially valuable customers for retention strategies.

**High Income - Low Spending**
- Customers with high income but lower spending scores.
- Potential opportunity for targeted marketing.

**Medium Income - Medium Spending**
- The largest customer segment.
- Represents customers with moderate income and spending behaviour.

**Low Income - High Spending**
- Customers with comparatively lower income but high spending scores.

**Low Income - Low Spending**
- Customers with lower income and spending scores.

## 9. Model Testing

Tested the saved model components using different customer inputs.

Since Agglomerative Clustering does not provide a native predict() method, a nearest-centroid approach was implemented to assign new customers to the closest learned cluster centroid.

### Test Results

| Annual Income | Spending Score | Predicted Segment |
|---:|---:|---|
| 90 | 85 | High Income - High Spending |
| 90 | 15 | High Income - Low Spending |
| 25 | 80 | Low Income - High Spending |
| 25 | 20 | Low Income - Low Spending |
| 55 | 50 | Medium Income - Medium Spending |

All five test scenarios produced the expected customer segments.

## 10. Streamlit Application

Developed an interactive frontend using Streamlit.

### Application Features

- Input Annual Income.
- Input Spending Score.
- Predict Customer Segment.
- Display predicted cluster.
- Display customer category.
- Visualize customer segmentation.
- Display customer segment statistics.

The application uses the saved scaler and cluster centroids to assign new customers.

## 11. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Joblib
- Streamlit
- Jupyter Notebook

## 12. Project Structure

```text
Hierarchical Clustering/
│
├── data/
│   ├── Mall_Customers.csv
│   └── clustered_customers.csv
│
├── models/
│   └── hierarchical_clustering_model.pkl
│
├── 01_data_understanding.ipynb
├── 02_model_training.ipynb
├── 03_model_testing.ipynb
│
├── app.py
├── requirements.txt
└── README.md
```

## 13. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### Step 2: Navigate to Project Directory

```bash
cd "Hierarchical Clustering"
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run Streamlit Application

```bash
streamlit run app.py
```

The application will open in your web browser.

## 14. Future Improvements

- Include additional customer characteristics.
- Experiment with other clustering algorithms.
- Improve customer segmentation visualization.
- Add interactive customer analytics.
- Deploy the application online.

## 15. Conclusion

This project demonstrates how Unsupervised Machine Learning can be used to identify meaningful customer segments based on income and spending behaviour.

Using Agglomerative Hierarchical Clustering, five distinct customer groups were identified and analyzed.

The project also demonstrates the complete machine learning workflow, from data understanding and preprocessing to model evaluation, testing, and frontend development using Streamlit.

---

**Project Domain:** Machine Learning | Unsupervised Learning | Customer Segmentation

**Algorithm:** Agglomerative Hierarchical Clustering