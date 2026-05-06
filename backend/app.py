from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd

# ✅ FIRST create app
app = FastAPI()

# ✅ THEN load model
model = pickle.load(open('../models/heart_disease_model.pkl', 'rb'))
scaler = pickle.load(open('../models/scaler.pkl', 'rb'))

# ✅ Input schema
class InputData(BaseModel):
    Age: float
    Sex: int
    Chest_pain_type: int
    BP: float
    Cholesterol: float
    FBS_over_120: int
    EKG_results: int
    Max_HR: float
    Exercise_angina: int
    ST_depression: float
    Slope_of_ST: int
    Number_of_vessels_fluro: int
    Thallium: int

# ✅ Root route
@app.get("/")
def home():
    return {"message": "FastAPI running"}

# ✅ Prediction route
@app.post("/predict")
def predict(data: InputData):
    
    input_df = pd.DataFrame([{
        'Age': data.Age,
        'Sex': data.Sex,
        'Chest pain type': data.Chest_pain_type,
        'BP': data.BP,
        'Cholesterol': data.Cholesterol,
        'FBS over 120': data.FBS_over_120,
        'EKG results': data.EKG_results,
        'Max HR': data.Max_HR,
        'Exercise angina': data.Exercise_angina,
        'ST depression': data.ST_depression,
        'Slope of ST': data.Slope_of_ST,
        'Number of vessels fluro': data.Number_of_vessels_fluro,
        'Thallium': data.Thallium
    }])

    # 🔥 Fix feature mismatch
    try:
        input_df = input_df[scaler.feature_names_in_]
    except:
        input_df = input_df.values

    # Scale
    scaled = scaler.transform(input_df)

    # Predict
    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1]

    result = "Heart Disease" if pred == 1 else "No Heart Disease"

    return {
        "prediction": result,
        "probability": float(prob)
    }