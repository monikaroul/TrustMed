# src/config.py

DISEASE_CONFIG = {
    "diabetes": {
        "display_name": "Type 2 Diabetes",
        "data_path": "data/diabetes.csv",
        "target": "Outcome",
        "features": [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
        ],
        "model_path": "models/diabetes_model.h5",
        "scaler_path": "models/diabetes_scaler.pkl",
        "background_path": "data/diabetes_background.npy",
    },

    "heart": {
    "display_name": "Heart Disease",
    "data_path": "data/heart.csv",
    "target": "target",
    "features": [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalch",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
    ],
    "model_path": "models/heart_model.h5",
    "scaler_path": "models/heart_scaler.pkl",
    "background_path": "data/heart_background.npy",
},

}
   