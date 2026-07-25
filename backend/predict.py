import os
import joblib
import pandas as pd

# ==============================================================================
# Project Paths
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "model")

# ==============================================================================
# Load Saved Objects
# ==============================================================================
model = joblib.load(os.path.join(MODEL_DIR, "heart_disease_model.pkl"))
imputer = joblib.load(os.path.join(MODEL_DIR, "imputer.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))

# ==============================================================================
# Prediction Function
# ==============================================================================
def predict_heart_disease(patient_data):

    # Create DataFrame
    df = pd.DataFrame([patient_data])

    # Ensure correct column order
    df = df[feature_columns]

    # Handle Missing Values
    X = imputer.transform(df)

    # Scale Features
    X = scaler.transform(X)

    # Prediction
    prediction = int(model.predict(X)[0])

    probability = None

    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(X)[0][1])

    return prediction, probability