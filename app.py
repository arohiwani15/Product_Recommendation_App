# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# ------------------------------
# Page Configuration
# ------------------------------
st.set_page_config(page_title="Product Recommendation System", layout="wide")
st.title("🛍 Product Recommendation via Customer Clustering")
st.markdown("### ML Project: Accurate Clustering & Recommendations")

# ------------------------------
# Load Dataset
# ------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("ecommerce_orders_10k_updated.csv")
    df.columns = [col.strip() for col in df.columns]  # clean column names
    return df

df = load_data()
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# ------------------------------
# Feature Engineering: Category-level Spending
# ------------------------------
st.subheader("🧠 Feature Engineering: Category-wise Spending")

# Pivot table: rows = user_id, columns = category, values = total_price
pivot_spending = df.pivot_table(
    index='user_id',
    columns='category',
    values='total_price',
    aggfunc='sum',
    fill_value=0
)

# Optional: add quantity per category
pivot_qty = df.pivot_table(
    index='user_id',
    columns='category',
    values='qty',
    aggfunc='sum',
    fill_value=0
)

# Combine spending and quantity as features
features = pd.concat([pivot_spending, pivot_qty.add_suffix("_qty")], axis=1)

st.write("Sample features for clustering:")
st.dataframe(features.head())

# ------------------------------
# Feature Scaling
# ------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

# ------------------------------
# KMeans Clustering
# ------------------------------
n_clusters = 4  # you can adjust
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)
features['Cluster'] = cluster_labels

st.subheader("📌 Clustered Customer Data")
st.dataframe(features.head())

# ------------------------------
# Merge Cluster Labels back to original df
# ------------------------------
df = df.merge(features[['Cluster']], left_on='user_id', right_index=True)

# ------------------------------
# Visualization - Cluster Distribution
# ------------------------------
st.subheader("📊 Cluster Distribution")
cluster_counts = features['Cluster'].value_counts().sort_index()
fig1, ax1 = plt.subplots()
ax1.bar(cluster_counts.index, cluster_counts.values, color='skyblue')
ax1.set_xlabel("Cluster")
ax1.set_ylabel("Number of Customers")
ax1.set_title("Customer Distribution Across Clusters")
st.pyplot(fig1)

# ------------------------------
# Visualization - Top Spending per Cluster
# ------------------------------
st.subheader("📈 Cluster-wise Category Spending")
for cluster in range(n_clusters):
    cluster_data = pivot_spending[features['Cluster']==cluster]
    top_categories = cluster_data.sum().sort_values(ascending=False)
    fig, ax = plt.subplots()
    top_categories.plot(kind='bar', ax=ax, color='lightgreen')
    ax.set_title(f"Cluster {cluster} - Total Spending by Category")
    ax.set_ylabel("Total Spending ($)")
    st.pyplot(fig)

# ------------------------------
# Cluster-wise Product Recommendations
# ------------------------------
st.subheader("🎯 Cluster-wise Product Recommendations")

cluster_recommendations = {}
for cluster in range(n_clusters):
    cluster_data = df[df['Cluster']==cluster]
    top_categories = cluster_data['category'].value_counts().head(3).index.tolist()
    cluster_recommendations[cluster] = top_categories
    st.write(f"### Cluster {cluster}")
    st.success(", ".join(top_categories))

# ------------------------------
# Predict Cluster for New Customer
# ------------------------------
st.subheader("🔮 Predict Cluster for New Customer")

st.markdown("Enter spending and quantity per category:")

new_input = {}
for col in pivot_spending.columns:
    new_input[col] = st.number_input(f"{col} Spending ($)", min_value=0.0, value=100.0)
for col in pivot_qty.columns:
    new_input[col+"_qty"] = st.number_input(f"{col} Quantity", min_value=0, value=1)

if st.button("Predict Cluster & Recommend"):
    new_data = pd.DataFrame([new_input])
    new_scaled = scaler.transform(new_data)
    predicted_cluster = kmeans.predict(new_scaled)[0]
    
    st.success(f"Predicted Cluster: {predicted_cluster}")
    st.write("### Recommended Product Categories:")
    st.info(", ".join(cluster_recommendations[predicted_cluster]))