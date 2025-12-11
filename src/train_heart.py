# src/train_heart.py

import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras import models, layers, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# 1. Load data
df = pd.read_csv("data/heart.csv")

print("Raw columns:", df.columns.tolist())
print("Sample rows:")
print(df.head())

# ---- 2. Basic cleaning / encoding ----

# Drop columns we don't want as features
# 'id' is just an identifier, 'dataset' is like source label (Cleveland, etc.)
df = df.drop(columns=["id", "dataset"])

# Convert True/False-like strings to 0/1
bool_map = {"TRUE": 1, "FALSE": 0}
if df["fbs"].dtype == object:
    df["fbs"] = df["fbs"].map(bool_map)
if df["exang"].dtype == object:
    df["exang"] = df["exang"].map(bool_map)

# Convert sex to 0/1
sex_map = {"Male": 1, "Female": 0}
if df["sex"].dtype == object:
    df["sex"] = df["sex"].map(sex_map)

# For categorical string columns (cp, restecg, slope, thal), use category codes
for col in ["cp", "restecg", "slope", "thal"]:
    if df[col].dtype == object:
        df[col] = df[col].astype("category").cat.codes

# ---- 3. Create binary target: disease vs no-disease ----
# Original 'num' is 0,1,2,3,4 — we convert to 0 (no disease) / 1 (any disease)
df["target"] = (df["num"] > 0).astype(int)
df = df.drop(columns=["num"])

# Define target and features
TARGET = "target"
FEATURES = [c for c in df.columns if c != TARGET]

print("Final features:", FEATURES)
print("Target:", TARGET)

X = df[FEATURES]
y = df[TARGET]

# ---- 4. Train-test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- 5. Scale data ----
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Save scaler
os.makedirs("models", exist_ok=True)
joblib.dump(scaler, "models/heart_scaler.pkl")

# Save background data for SHAP
os.makedirs("data", exist_ok=True)
np.save("data/heart_background.npy", X_train_s[:200])

# ---- 6. Build model ----
model = models.Sequential([
    layers.Input(shape=(X_train_s.shape[1],)),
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

# ---- 7. Train model ----
es = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

model.fit(
    X_train_s, y_train,
    validation_data=(X_test_s, y_test),
    epochs=50,
    batch_size=32,
    callbacks=[es],
    verbose=1
)

# ---- 8. Save model ----
model.save("models/heart_model.h5")
print("✅ Heart model and scaler saved successfully!")
