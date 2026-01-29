import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(page_title="Economic Stress Prediction", layout="wide")
st.title("📊 Cluster & Economic Stress Prediction")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -----------------------------
# Load models
# -----------------------------
cluster_model = pickle.load(open(os.path.join(BASE_DIR, "model_cluster.pkl"), "rb"))
stress_model  = pickle.load(open(os.path.join(BASE_DIR, "model_stress.pkl"), "rb"))
scaler        = pickle.load(open(os.path.join(BASE_DIR, "scaler.pkl"), "rb"))

# -----------------------------
# Load feature lists
# -----------------------------
cluster_features = pickle.load(open(os.path.join(BASE_DIR, "cluster_features.pkl"), "rb"))
stress_features  = pickle.load(open(os.path.join(BASE_DIR, "stress_features.pkl"), "rb"))

# -----------------------------
# Load data (for mean defaults)
# -----------------------------
data = pd.read_csv(os.path.join(BASE_DIR, "Global Economy Indicators.csv"))
numeric_data = data.select_dtypes(include="number")

# Stress level mapping
stress_map = {
    0: "High Stress",
    2: "Moderate Stress",
    1: "Stable"
}

# -----------------------------
# Main inputs with 3 columns
# -----------------------------
st.header("🔢 Feature Inputs")

user_inputs = {}
cols = st.columns(3)

for idx, col in enumerate(cluster_features):
    if col in numeric_data.columns:
        default = float(numeric_data[col].mean())
    else:
        default = 0.0
    
    with cols[idx % 3]:
        user_inputs[col] = st.number_input(col, value=default)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict"):

    # ---- Step 1: Cluster prediction ----
    cluster_df = pd.DataFrame([[user_inputs[f] for f in cluster_features]],
                              columns=cluster_features)

    cluster_scaled = scaler.transform(cluster_df)
    cluster_pred = cluster_model.predict(cluster_scaled)[0]

    # ---- Step 2: Economic stress prediction ----
    stress_input = cluster_df.copy()
    stress_input["Cluster"] = cluster_pred   # ADD cluster AFTER scaling

    stress_pred = stress_model.predict(stress_input)[0]
    stress_label = stress_map.get(stress_pred, "Unknown")

    # -----------------------------
    # Output
    # -----------------------------
    st.success("✅ Prediction Completed")

    col1, col2 = st.columns(2)
    col1.metric("Predicted Cluster", cluster_pred)
    col2.metric("Economic Stress Level", stress_label)
