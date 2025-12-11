import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import shap
import matplotlib.pyplot as plt

from src.config import DISEASE_CONFIG

st.title("TrustMed — Multi-Disease Chronic Risk Prediction")

disease_key = st.sidebar.selectbox(
    "Select disease",
    list(DISEASE_CONFIG.keys()),
    format_func=lambda k: DISEASE_CONFIG[k]["display_name"]
)

cfg = DISEASE_CONFIG[disease_key]
features = cfg["features"]

# load model & scaler for selected disease
model = tf.keras.models.load_model(cfg["model_path"])
scaler = joblib.load(cfg["scaler_path"])
background = np.load(cfg["background_path"])


st.sidebar.header(f"Patient input — {cfg['display_name']}")
inputs = {}

# -------- Diabetes: patient + doctor friendly --------
if disease_key == "diabetes":
    st.sidebar.subheader("Basic Information")
    inputs["Age"] = st.sidebar.slider(
        "Age (years)",
        min_value=18, max_value=90, value=40,
        help="Patient age in years."
    )
    inputs["Pregnancies"] = st.sidebar.slider(
        "Number of Pregnancies",
        min_value=0, max_value=15, value=1,
        help="Total number of times the patient has been pregnant (0 for males)."
    )

    st.sidebar.subheader("Lab Values / Vitals")
    inputs["Glucose"] = st.sidebar.slider(
        "Fasting Blood Sugar (Glucose, mg/dL)",
        min_value=50, max_value=250, value=120,
        help="Plasma glucose concentration after fasting. Higher values increase diabetes risk."
    )
    inputs["BloodPressure"] = st.sidebar.slider(
        "Resting Blood Pressure (mm Hg)",
        min_value=50, max_value=200, value=80,
        help="Diastolic blood pressure at rest."
    )
    inputs["SkinThickness"] = st.sidebar.slider(
        "Skin Fold Thickness (mm)",
        min_value=0, max_value=99, value=20,
        help="Triceps skin fold thickness measured in millimeters."
    )
    inputs["Insulin"] = st.sidebar.slider(
        "2-Hour Serum Insulin (mu U/mL)",
        min_value=0, max_value=900, value=80,
        help="Serum insulin level two hours after glucose intake."
    )
    inputs["BMI"] = st.sidebar.slider(
        "Body Mass Index (BMI)",
        min_value=10.0, max_value=60.0, value=27.0, step=0.1,
        help="BMI = weight (kg) / height² (m²). Overweight/obesity increases diabetes risk."
    )

    st.sidebar.subheader("Family / Genetic Risk")
    inputs["DiabetesPedigreeFunction"] = st.sidebar.slider(
        "Diabetes Pedigree Function",
        min_value=0.0, max_value=2.5, value=0.5, step=0.01,
        help="Score summarizing how many close relatives have diabetes and how severe it is."
    )

# -------- Heart Disease: patient + doctor friendly --------
elif disease_key == "heart":
    st.sidebar.subheader("Basic Information")
    inputs["age"] = st.sidebar.slider(
        "Age (years)",
        min_value=18, max_value=100, value=50,
        help="Patient age in years."
    )

    sex_option = st.sidebar.radio(
        "Sex",
        ["Male", "Female"],
        help="Biological sex."
    )
    inputs["sex"] = 1 if sex_option == "Male" else 0  # must match training

    st.sidebar.subheader("Symptoms & History")
    cp_option = st.sidebar.selectbox(
        "Chest Pain Type",
        [
            "Typical Angina (exertional, relieved by rest)",
            "Atypical Angina (unusual pattern)",
            "Non-Anginal Chest Pain",
            "Asymptomatic (no chest pain)"
        ],
        help="Type of chest pain or discomfort."
    )
    # mapping must match your train_heart.py encoding
    cp_map = {
        "Typical Angina (exertional, relieved by rest)": 0,
        "Atypical Angina (unusual pattern)": 1,
        "Non-Anginal Chest Pain": 2,
        "Asymptomatic (no chest pain)": 3,
    }
    inputs["cp"] = cp_map[cp_option]

    st.sidebar.subheader("Vital Signs & Labs")
    inputs["trestbps"] = st.sidebar.slider(
        "Resting Blood Pressure (mm Hg)",
        min_value=80, max_value=220, value=130,
        help="Resting systolic blood pressure measured in the clinic."
    )
    inputs["chol"] = st.sidebar.slider(
        "Serum Cholesterol (mg/dL)",
        min_value=100, max_value=600, value=240,
        help="Total serum cholesterol level."
    )

    fbs_option = st.sidebar.radio(
        "Fasting Blood Sugar > 120 mg/dL?",
        ["No", "Yes"],
        help="High fasting blood sugar suggests diabetes risk."
    )
    inputs["fbs"] = 1 if fbs_option == "Yes" else 0

    restecg_option = st.sidebar.selectbox(
        "Resting ECG Result",
        ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"],
        help="Resting electrocardiogram findings."
    )
    restecg_map = {
        "Normal": 0,
        "ST-T Wave Abnormality": 1,
        "Left Ventricular Hypertrophy": 2,
    }
    inputs["restecg"] = restecg_map[restecg_option]

    st.sidebar.subheader("Exercise Test")
    inputs["thalch"] = st.sidebar.slider(
        "Max Heart Rate Achieved (bpm)",
        min_value=60, max_value=220, value=150,
        help="Maximum heart rate reached during exercise test."
    )

    exang_option = st.sidebar.radio(
        "Exercise-Induced Angina",
        ["No", "Yes"],
        help="Chest pain triggered or worsened by exercise."
    )
    inputs["exang"] = 1 if exang_option == "Yes" else 0

    inputs["oldpeak"] = st.sidebar.slider(
        "ST Depression (oldpeak)",
        min_value=0.0, max_value=10.0, value=1.0, step=0.1,
        help="ST depression induced by exercise relative to rest."
    )

    slope_option = st.sidebar.selectbox(
        "Slope of Peak Exercise ST Segment",
        ["Upsloping", "Flat", "Downsloping"],
        help="ST segment slope during peak exercise."
    )
    slope_map = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}
    inputs["slope"] = slope_map[slope_option]

    inputs["ca"] = st.sidebar.slider(
        "Number of Major Vessels (0–3) seen on fluoroscopy",
        min_value=0, max_value=3, value=0,
        help="Number of major coronary vessels colored by fluoroscopy."
    )

    thal_option = st.sidebar.selectbox(
        "Thalassemia / Thallium Test Result",
        ["Normal", "Fixed Defect", "Reversible Defect"],
        help="Thallium heart scan result."
    )
    thal_map = {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3}
    inputs["thal"] = thal_map[thal_option]

# -------- Fallback for other diseases (if you add more later) --------
else:
    for feat in features:
        inputs[feat] = st.sidebar.number_input(feat, value=0.0)

# -------- Shared predict button + SHAP --------
if st.sidebar.button("Predict"):
    # Build dataframe in correct order
    X = pd.DataFrame([[inputs[f] for f in features]], columns=features)

    # Scale
    Xs = scaler.transform(X)

    # Convert scaled array back to DataFrame
    Xs_df = pd.DataFrame(Xs, columns=features)

    # Predict
    prob = float(model.predict(Xs)[0][0])
    label = "High risk" if prob >= 0.5 else "Low risk"

    st.subheader("Risk Prediction")
    st.write(f"**{cfg['display_name']} risk: {prob:.3f} — {label}**")

    # SHAP explanation with proper labels
    explainer = shap.Explainer(model.predict, background, feature_names=features)
    shap_vals = explainer(Xs_df)

    st.write("### 🔍 Feature contributions for this patient")
    fig, ax = plt.subplots(figsize=(8, 4))
    shap.plots.waterfall(shap_vals[0], max_display=len(features), show=False)
    st.pyplot(fig)
    plt.close(fig)
