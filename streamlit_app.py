"""Interactive Streamlit demo for the fraud-detection project.

Run:  streamlit run streamlit_app.py
"""
import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st

st.set_page_config(page_title="Fraud Fingerprint Explorer", layout="centered")
st.title("Behavioral Fingerprinting of Financial Fraud")
st.caption("Detecting illicit Bitcoin transactions via graph embeddings")

# --- Model comparison table ---
if os.path.exists("results_summary.csv"):
    st.subheader("Model comparison")
    st.dataframe(pd.read_csv("results_summary.csv", index_col=0))

# --- Detected fraud ring ---
if os.path.exists("fraud_ring.png"):
    st.subheader("Largest detected fraud ring")
    st.image("fraud_ring.png")

# --- Behavioral drift ---
if os.path.exists("drift.png"):
    st.subheader("Behavioral drift over time")
    st.image("drift.png")

# --- Live scorer ---
st.subheader("Score a transaction")
model = joblib.load("fraud_model.pkl") if os.path.exists("fraud_model.pkl") else None

if model is None:
    st.info("Run the notebook first to create fraud_model.pkl.")
else:
    txt = st.text_area("Paste 165 comma-separated feature values")
    if st.button("Check transaction") and txt.strip():
        try:
            feats = np.array([float(v) for v in txt.split(",")]).reshape(1, -1)
            prob = float(model.predict_proba(feats)[0, 1])
            st.metric("Fraud probability", f"{prob:.1%}")
            st.progress(min(prob, 1.0))
            st.write("**Flagged as fraud**" if prob > 0.5 else "Looks clean")
        except Exception as ex:
            st.error(f"Could not read features: {ex}")
