import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from data_generator import generate_transactions
from train_model import main as train_models
from detect import load_models, detect

st.set_page_config(
    page_title="Audit Anomaly Detector",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Audit Process Anomaly Detector")
st.markdown(
    "ML-powered financial transaction anomaly detection — "
    "Isolation Forest + XGBoost ensemble"
)

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Setup")

    if not os.path.exists("models/scaler.pkl"):
        st.warning("Models not trained yet.")
        if st.button("🚀 Generate Data + Train Models", use_container_width=True):
            with st.spinner("Generating data and training models (~30 sec)..."):
                generate_transactions()
                train_models()
            st.success("Models trained! Refresh the page.")
            st.rerun()
    else:
        st.success("✅ Models loaded")

    st.divider()
    threshold = st.slider(
        "XGBoost threshold", 0.1, 0.9, 0.5, 0.05,
        help="Lower = more sensitive (more flags)"
    )

    st.divider()
    data_source = st.radio(
        "Data source",
        ["Use generated sample data", "Upload CSV"],
    )

# ── Load models ───────────────────────────────────────────────────
if not os.path.exists("models/scaler.pkl"):
    st.info("👈 Click 'Generate Data + Train Models' in the sidebar to start.")
    st.stop()

models = load_models()

# ── Load data ─────────────────────────────────────────────────────
if data_source == "Upload CSV":
    uploaded = st.file_uploader(
        "Upload transaction CSV",
        type="csv",
        help="Must have columns: amount, hour_of_day, day_of_week, vendor_frequency, dept_code",
    )
    if not uploaded:
        st.stop()
    df_raw = pd.read_csv(uploaded)
else:
    if not os.path.exists("data/transactions.csv"):
        generate_transactions()
    df_raw = pd.read_csv("data/transactions.csv")

# ── Detect ────────────────────────────────────────────────────────
df = detect(df_raw, models, threshold=threshold)

# ── Summary metrics ───────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
total = len(df)
high = (df["risk_level"] == "HIGH").sum()
medium = (df["risk_level"] == "MEDIUM").sum()
xgb_flags = df["xgb_flag"].sum()
iso_flags = df["iso_flag"].sum()

col1.metric("Total Transactions", f"{total:,}")
col2.metric("🔴 HIGH Risk", f"{high}", delta=f"{high/total*100:.1f}%")
col3.metric("🟡 MEDIUM Risk", f"{medium}", delta=f"{medium/total*100:.1f}%")
col4.metric("XGBoost Flags", f"{xgb_flags}")
col5.metric("Isolation Forest Flags", f"{iso_flags}")

st.divider()

# ── Charts ────────────────────────────────────────────────────────
col_a, col_b = st.columns(2)

with col_a:
    fig1 = px.scatter(
        df,
        x="transaction_id",
        y="amount",
        color="risk_level",
        color_discrete_map={
            "HIGH": "#ef4444",
            "MEDIUM": "#f59e0b",
            "LOW": "#10b981",
        },
        title="Transaction Amounts by Risk Level",
        log_y=True,
        hover_data=["amount", "hour_of_day", "vendor_frequency"],
    )
    st.plotly_chart(fig1, use_container_width=True)

with col_b:
    fig2 = px.histogram(
        df,
        x="xgb_proba",
        color="risk_level",
        nbins=50,
        color_discrete_map={
            "HIGH": "#ef4444",
            "MEDIUM": "#f59e0b",
            "LOW": "#10b981",
        },
        title="XGBoost Anomaly Probability Distribution",
    )
    fig2.add_vline(x=threshold, line_dash="dash", line_color="gray",
                   annotation_text=f"Threshold: {threshold}")
    st.plotly_chart(fig2, use_container_width=True)

# Anomaly by hour
col_c, col_d = st.columns(2)
with col_c:
    hourly = df.groupby("hour_of_day")["ensemble_flag"].mean().reset_index()
    fig3 = px.bar(
        hourly, x="hour_of_day", y="ensemble_flag",
        title="Anomaly Rate by Hour of Day",
        labels={"ensemble_flag": "Anomaly Rate", "hour_of_day": "Hour"},
    )
    st.plotly_chart(fig3, use_container_width=True)

with col_d:
    if "anomaly_type" in df.columns:
        type_counts = df[df["ensemble_flag"] == 1]["anomaly_type"].value_counts()
        fig4 = px.pie(
            values=type_counts.values,
            names=type_counts.index,
            title="Flagged Anomalies by Type",
        )
        st.plotly_chart(fig4, use_container_width=True)

# ── Flagged transactions table ────────────────────────────────────
st.subheader("🚨 Flagged Transactions")
flagged = df[df["ensemble_flag"] == 1].sort_values("xgb_proba", ascending=False)

display_cols = [
    "transaction_id", "amount", "hour_of_day", "day_of_week",
    "vendor_frequency", "risk_level", "xgb_proba", "iso_score",
]
available = [c for c in display_cols if c in flagged.columns]

st.dataframe(
    flagged[available].style.background_gradient(
        subset=["xgb_proba"], cmap="Reds"
    ),
    use_container_width=True,
)

# Download
csv = flagged[available].to_csv(index=False)
st.download_button(
    "📥 Download Flagged Transactions",
    csv,
    file_name="anomalies_detected.csv",
    mime="text/csv",
)
