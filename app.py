import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import pickle

st.set_page_config(page_title="DBSCAN Clustering", page_icon="📊", layout="wide")

st.title("📊 DBSCAN Clustering on Mall Customers Dataset")
st.write("Upload the Mall Customers dataset and perform DBSCAN clustering.")

uploaded_file = st.file_uploader("Upload Mall_Customers.csv", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.sidebar.header("DBSCAN Parameters")

    eps = st.sidebar.slider(
        "EPS (Neighborhood Radius)",
        min_value=0.1,
        max_value=2.0,
        value=0.5,
        step=0.1
    )

    min_samples = st.sidebar.slider(
        "Minimum Samples",
        min_value=2,
        max_value=20,
        value=5
    )

    if st.button("Run DBSCAN"):

        X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )

        clusters = model.fit_predict(X_scaled)

        df["Cluster"] = clusters

        st.subheader("Clustered Data")
        st.dataframe(df)

        n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
        noise_points = list(clusters).count(-1)

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Number of Clusters", n_clusters)

        with col2:
            st.metric("Noise Points", noise_points)

        st.subheader("Cluster Visualization")

        fig, ax = plt.subplots(figsize=(8,6))

        scatter = ax.scatter(
            df['Annual Income (k$)'],
            df['Spending Score (1-100)'],
            c=df['Cluster'],
            cmap='viridis',
            s=80
        )

        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score (1-100)")
        ax.set_title("DBSCAN Clustering")

        plt.colorbar(scatter)

        st.pyplot(fig)

        st.subheader("Cluster Distribution")
        st.bar_chart(df["Cluster"].value_counts())

        model_bytes = pickle.dumps(model)

        st.download_button(
            label="Download DBSCAN Model (.pkl)",
            data=model_bytes,
            file_name="dbscan_model.pkl",
            mime="application/octet-stream"
        )

        csv = df.to_csv(index=False).encode('utf-8')

        st.download_button(
            label="Download Clustered Dataset",
            data=csv,
            file_name="clustered_mall_customers.csv",
            mime="text/csv"
        )

else:
    st.info("Please upload Mall_Customers.csv to begin.")