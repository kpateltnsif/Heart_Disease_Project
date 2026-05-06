import streamlit as st
import requests

st.title("❤️ Heart Disease Prediction")

age = st.number_input("Age", 1, 120, 45)
sex = st.selectbox("Sex", ["Male", "Female"])
cp = st.selectbox("Chest Pain Type", [0,1,2,3])
bp = st.number_input("BP", value=120)
chol = st.number_input("Cholesterol", value=200)
fbs = st.selectbox("FBS over 120", [0,1])
ekg = st.selectbox("EKG Results", [0,1,2])
hr = st.number_input("Max HR", value=150)
exang = st.selectbox("Exercise Angina", [0,1])
st_dep = st.number_input("ST Depression", value=1.0)
slope = st.selectbox("Slope of ST", [0,1,2])
vessels = st.selectbox("Vessels", [0,1,2,3])
thal = st.selectbox("Thallium", [0,1,2])

sex = 1 if sex == "Male" else 0

if st.button("Predict"):
    data = {
        "Age": age,
        "Sex": sex,
        "Chest_pain_type": cp,
        "BP": bp,
        "Cholesterol": chol,
        "FBS_over_120": fbs,
        "EKG_results": ekg,
        "Max_HR": hr,
        "Exercise_angina": exang,
        "ST_depression": st_dep,
        "Slope_of_ST": slope,
        "Number_of_vessels_fluro": vessels,
        "Thallium": thal
    }

    try:
        response = requests.post("http://127.0.0.1:8000/predict", json=data)
        result = response.json()

        if result["prediction"] == "Heart Disease":
            st.error(f"⚠️ {result['prediction']} ({result['probability']:.2%})")
        else:
            st.success(f"✅ {result['prediction']} ({1-result['probability']:.2%})")

    except:
        st.warning("⚠️ Backend not running")