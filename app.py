import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, normalize

st.set_page_config(page_title="Hierarchical Clustering", layout="wide")

st.title("Hierarchical Clustering App")

# Load model from model folder
model = joblib.load("model/model.pkl")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        data = df.copy()

        if "CustomerID" in data.columns:
            data.drop("CustomerID", axis=1, inplace=True)

        # Encode categorical columns
        for col in data.select_dtypes(include="object").columns:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col])

        # Normalize
        data_scaled = normalize(data)

        # Predict clusters
        clusters = model.fit_predict(data_scaled)

        result_df = df.copy()
        result_df["Cluster"] = clusters

        st.subheader("Clustered Data")
        st.dataframe(result_df)

        st.subheader("Cluster Distribution")
        st.bar_chart(result_df["Cluster"].value_counts())

        csv = result_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Results",
            csv,
            "clustered_data.csv",
            "text/csv"
        )

    except Exception as e:
        st.error(f"Error: {e}")