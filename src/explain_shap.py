import shap
import joblib
import pandas as pd
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from src.utils import load_data_csv

def shap_explain(model_path, scaler_path, data_csv_path, target_col, out_prefix="results/"):
    model = load_model(model_path)
    scaler = joblib.load(scaler_path)
    X, y = load_data_csv(data_csv_path, target_col)
    X_scaled = scaler.transform(X)

    # wrapper function for SHAP (returns 1-d array)
    def model_predict(x):
        preds = model.predict(x)
        # Keras returns shape (n,1) for binary; flatten to (n,)
        return preds.reshape(-1,)

    # use a small background sample for speed
    background = X_scaled[:100]
    # Create DataFrame version of Xs with feature names
    Xs_df = pd.DataFrame(Xs, columns=features)

    # SHAP explainer with feature names
    explainer = shap.Explainer(model.predict, background, feature_names=features)
    shap_vals = explainer(Xs_df)


    plt.figure()
    shap.summary_plot(shap_values, X_scaled, feature_names=X.columns, show=False)
    plt.savefig(out_prefix + "shap_summary.png", bbox_inches='tight')
    plt.close()
    print("Saved SHAP summary to", out_prefix + "shap_summary.png")

if __name__ == "__main__":
    shap_explain("models/diabetes_model.h5", "models/diabetes_scaler.pkl", "data/diabetes.csv", "Outcome")
