import traceback
import joblib

try:
    model = joblib.load("model/heart_disease_model.pkl")
    print("SUCCESS")
    print(type(model))
except Exception:
    traceback.print_exc()