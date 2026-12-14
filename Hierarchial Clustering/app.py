import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)


# ==========================================
# 2. LOAD MODEL AND DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "hierarchical_clustering_model.pkl"
DATA_PATH = BASE_DIR / "data" / "clustered_customers.csv"

if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("Model or dataset file not found. Please check your project folders.")
    st.stop()

model_bundle = joblib.load(MODEL_PATH)

scaler = model_bundle['scaler']
centroids = model_bundle['centroids']
cluster_names = model_bundle['cluster_names']

df = pd.read_csv(DATA_PATH)


# ==========================================
# 3. PREDICTION FUNCTION
# ==========================================

def predict_customer(income, spending_score):

    customer = np.array([[income, spending_score]])

    customer_scaled = scaler.transform(customer)

    distances = {}

    for cluster, centroid in centroids.items():

        distance = np.linalg.norm(
            customer_scaled - centroid
        )

        distances[cluster] = distance

    predicted_cluster = min(distances, key=distances.get)

    predicted_segment = cluster_names[predicted_cluster]

    return predicted_cluster, predicted_segment


# ==========================================
# 4. APPLICATION HEADER
# ==========================================

st.title("🛍️ Customer Purchasing Power Segmentation")

st.markdown(
    """
    Identify customer purchasing behaviour using
    **Hierarchical Clustering (Agglomerative Clustering).**

    Enter customer details below to discover their customer segment.
    """
)

st.divider()


# ==========================================
# 5. CUSTOMER INPUT SECTION
# ==========================================

st.subheader("👤 Customer Information")

col1, col2 = st.columns(2)

with col1:

    income = st.number_input(
        "Annual Income (k$)",
        min_value=0.0,
        max_value=500.0,
        value=60.0,
        step=1.0
    )

with col2:

    spending_score = st.number_input(
        "Spending Score (1-100)",
        min_value=1.0,
        max_value=100.0,
        value=50.0,
        step=1.0
    )


predict_button = st.button(
    "🔍 Predict Customer Segment",
    use_container_width=True,
    type="primary"
)


# ==========================================
# 6. DISPLAY PREDICTION
# ==========================================

if predict_button:

    cluster, segment = predict_customer(
        income,
        spending_score
    )

    st.divider()

    st.subheader("📊 Prediction Results")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Cluster",
            f"Cluster {cluster}"
        )

    with col2:

        st.metric(
            "Customer Segment",
            segment
        )

    st.success(f"Customer belongs to: {segment}")

    result = pd.DataFrame({

        "Feature": [
            "Annual Income",
            "Spending Score",
            "Predicted Cluster",
            "Customer Segment"
        ],

        "Value": [
            income,
            spending_score,
            cluster,
            segment
        ]

    })

    st.dataframe(
        result,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 7. CUSTOMER SEGMENTATION VISUALIZATION
# ==========================================

st.divider()

st.subheader("📈 Customer Segmentation Visualization")

fig, ax = plt.subplots(figsize=(11, 6))

sns.scatterplot(
    data=df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Customer Segment',
    palette='viridis',
    s=80,
    ax=ax
)

# Display new customer when prediction is made

if predict_button:

    ax.scatter(
        income,
        spending_score,
        marker='*',
        s=350,
        color='red',
        edgecolor='black',
        label='New Customer',
        zorder=5
    )

ax.set_title("Customer Segments Based on Income and Spending")

ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")

ax.legend(
    bbox_to_anchor=(1.05, 1),
    loc='upper left'
)

plt.tight_layout()

st.pyplot(fig)

plt.close(fig)


# ==========================================
# 8. CUSTOMER SEGMENT STATISTICS
# ==========================================

st.divider()

st.subheader("📋 Customer Segment Statistics")

cluster_stats = df.groupby('Customer Segment').agg(

    Total_Customers=('CustomerID', 'count'),

    Average_Income=('Annual Income (k$)', 'mean'),

    Average_Spending=('Spending Score (1-100)', 'mean')

).round(2)

st.dataframe(
    cluster_stats,
    use_container_width=True
)


# ==========================================
# 9. PROJECT INFORMATION
# ==========================================

st.divider()

st.markdown(
    """
    ### About This Project

    - **Algorithm:** Agglomerative Hierarchical Clustering
    - **Linkage:** Ward
    - **Number of Clusters:** 5
    - **Features:** Annual Income and Spending Score
    - **Evaluation:** Silhouette Score, Davies-Bouldin Index
      and Calinski-Harabasz Score

    ---
    Developed using Python, Scikit-learn and Streamlit.
    """
)