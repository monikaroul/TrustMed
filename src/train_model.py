# src/train_model.py
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import joblib

from src.utils import load_data_csv, split_and_scale
from src.config import DISEASE_CONFIG

def build_model(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    return model

def train_one_disease(key, cfg, epochs=50):
    print(f"\n=== Training model for {cfg['display_name']} ({key}) ===")

    # 1) Load dataset and select features
    X, y = load_data_csv(cfg["data_path"], cfg["target"])
    X = X[cfg["features"]]   # ensure correct column order

    # 2) Split + scale
    X_train_s, X_test_s, y_train, y_test, scaler = split_and_scale(X, y)

    # 3) Save background sample for SHAP
    os.makedirs("data", exist_ok=True)
    np.save(cfg["background_path"], X_train_s[:200])

    # 4) Build + train model
    model = build_model(X_train_s.shape[1])
    es = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    model.fit(
        X_train_s, y_train,
        validation_data=(X_test_s, y_test),
        epochs=epochs,
        batch_size=32,
        callbacks=[es],
        verbose=1
    )

    # 5) Save model & scaler
    os.makedirs("models", exist_ok=True)
    model.save(cfg["model_path"])
    joblib.dump(scaler, cfg["scaler_path"])

    print(f"Saved model to {cfg['model_path']} and scaler to {cfg['scaler_path']}")

if __name__ == "__main__":
    for key, cfg in DISEASE_CONFIG.items():
        train_one_disease(key, cfg, epochs=50)
