import streamlit as st
import os
import sys

# ==============================================================================
# Add Project Root to Python Path
# ==============================================================================
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.predict import predict_heart_disease
from backend.utils import get_result

# ==============================================================================
# Page Configuration
# ==============================================================================
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Heart Disease Prediction System")
st.markdown(
    "Enter the patient's clinical information below and click **Predict Heart Disease**."
)

st.divider()

# ==============================================================================
# Input Form
# ==============================================================================
with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=45
        )

        sex = st.selectbox(
            "Gender",
            options=[1, 0],
            format_func=lambda x: "Male" if x == 1 else "Female"
        )

        cp = st.selectbox(
            "Chest Pain Type",
            options=[0, 1, 2, 3],
            help="""
0 = Typical Angina

1 = Atypical Angina

2 = Non-anginal Pain

3 = Asymptomatic
"""
        )

        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=80,
            max_value=250,
            value=120
        )

        chol = st.number_input(
            "Serum Cholesterol (mg/dl)",
            min_value=100,
            max_value=600,
            value=240
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        restecg = st.selectbox(
            "Resting ECG",
            options=[0, 1, 2]
        )

    with col2:

        thalach = st.number_input(
            "Maximum Heart Rate Achieved",
            min_value=50,
            max_value=250,
            value=150
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        oldpeak = st.number_input(
            "Old Peak",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

        slope = st.selectbox(
            "Slope of Peak Exercise ST Segment",
            options=[0, 1, 2]
        )

        ca = st.selectbox(
            "Number of Major Vessels",
            options=[0, 1, 2, 3, 4]
        )

        thal = st.selectbox(
            "Thalassemia",
            options=[0, 1, 2, 3]
        )

    predict_button = st.form_submit_button(
        "Predict Heart Disease",
        use_container_width=True
    )

# ==============================================================================
# Prediction
# ==============================================================================
if predict_button:

    patient_data = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }

    prediction, probability = predict_heart_disease(patient_data)

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")

    if probability is not None:
        st.metric(
            "Prediction Probability",
            f"{probability * 100:.2f}%"
        )

    with st.expander("View Input Data"):
        st.json(patient_data)