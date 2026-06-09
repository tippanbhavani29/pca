import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="PCA Breast Cancer Analysis",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# LOAD DATA
# ==========================================

pca = joblib.load("models/pca.pkl")

df = pd.read_csv(
    "models/pca_transformed_data.csv"
)

# ==========================================
# TITLE
# ==========================================

st.title("📊 Breast Cancer Dimensionality Reduction using PCA")

st.markdown("""
### Principal Component Analysis (PCA)

This project demonstrates:

✅ Dimensionality Reduction

✅ Variance Retention

✅ Feature Compression

✅ Data Visualization

Original Features: **30**

Reduced Features: **2 Principal Components**
""")

# ==========================================
# PROJECT INFO
# ==========================================

st.sidebar.header("Project Information")

st.sidebar.info("""
Dataset:
Breast Cancer Wisconsin Dataset

Algorithm:
Principal Component Analysis (PCA)

Original Dimensions:
30 Features

Reduced Dimensions:
2 Features
""")

# ==========================================
# EXPLAINED VARIANCE
# ==========================================

st.subheader("Explained Variance")

variance_df = pd.DataFrame({
    "Component": ["PC1", "PC2"],
    "Variance": pca.explained_variance_ratio_
})

st.dataframe(
    variance_df,
    use_container_width=True
)

total_variance = (
    pca.explained_variance_ratio_.sum()
    * 100
)

st.metric(
    "Total Variance Retained",
    f"{total_variance:.2f}%"
)

# ==========================================
# VARIANCE BAR CHART
# ==========================================

fig = px.bar(
    variance_df,
    x="Component",
    y="Variance",
    title="Explained Variance Ratio"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================
# PCA VISUALIZATION
# ==========================================

st.markdown("---")

st.subheader(
    "PCA Projection"
)

fig = px.scatter(
    df,
    x="PC1",
    y="PC2",
    color="target",
    title="PCA Scatter Plot"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================
# TARGET DISTRIBUTION
# ==========================================

st.markdown("---")

st.subheader(
    "Target Distribution"
)

target_counts = (
    df["target"]
    .value_counts()
    .reset_index()
)

target_counts.columns = [
    "Target",
    "Count"
]

fig = px.pie(
    target_counts,
    names="Target",
    values="Count"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================
# DATASET PREVIEW
# ==========================================

st.markdown("---")

st.subheader(
    "PCA Transformed Dataset"
)

st.dataframe(
    df.head(20),
    use_container_width=True
)

# ==========================================
# PCA INSIGHTS
# ==========================================

st.markdown("---")

st.subheader(
    "Project Insights"
)

st.success(f"""
Original Features: 30

Reduced Features: 2

Variance Retained:
{total_variance:.2f}%

PCA successfully reduced the dimensionality
while preserving most of the information.
""")