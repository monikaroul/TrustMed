import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import joblib

st.title("TrustMed — Demo")

# Example feature list for PIMA diabetes dataset
features = ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']

st.sidebar.header("Patient input")
input_vals = {}
for f in features:
    input_vals[f] = st.sidebar.number_input(f, value=0.0)

if st.sidebar.button("Predict (example)"):
    X = pd.DataFrame([input_vals])
    scaler = joblib.load("models/diabetes_scaler.pkl")
    Xs = scaler.transform(X)
    model = load_model("models/diabetes_model.h5")
    prob = float(model.predict(Xs)[0][0])
    st.write(f"Predicted probability: {prob:.3f}")

    # Show a placeholder image (if you have results/shap_waterfall_case0.png)
    try:
        st.image("results/shap_summary.png", caption="Example SHAP summary (global)")
    except Exception:
        st.write("No explanation image found. Run explain.py to generate SHAP plots.")
