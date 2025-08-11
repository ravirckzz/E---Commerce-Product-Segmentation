
import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ----------------------------
# App Title
# ----------------------------
st.title("🛒 E-Commerce Products Segmentation")
st.write("Upload your dataset and see the product segmentation")

# ----------------------------
# File Upload
# ----------------------------
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # Show raw data
    st.subheader("Raw Dataset")
    st.dataframe(df.head())

    # ----------------------------
    # Select Features
    # ----------------------------
    features = [
        'Age', 'Gender', 'Region', 'Category', 'Unit Price', 'Quantity', 'Total Price', 'Shipping Fee','Product Name'
    ]
    X = df[features]

    # ----------------------------
    # Scaling
    # ----------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ----------------------------
    # K-Means Clustering
    # ----------------------------
    kmeans = KMeans(n_clusters=4, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)

    # Map cluster numbers to names
    cluster_names = cluster_names = {
    0: 'Luxury & High-End Products',
    1: 'Low-Cost Daily Essentials',
    2: 'Popular Mid-Range Products',
    3: 'Niche or Impulse Products'
    }
    df["Cluster"] = [cluster_names[c] for c in clusters]

    # ----------------------------
    # Show Results
    # ----------------------------
    st.subheader("Clustered Dataset")
    st.dataframe(df)

    # Cluster counts
    st.subheader("Cluster Counts")
    st.write(df["Cluster"].value_counts())

else:
    st.info("Please upload a dataset to start.")
