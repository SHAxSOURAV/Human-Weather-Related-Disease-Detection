import streamlit as st
import joblib
import numpy as np

import utils.transport
import utils.session
# Load model and preprocessing tools
model = joblib.load('disease_model.pkl')
scaler = joblib.load('scaler.pkl')
label_encoder = joblib.load('label_encoder.pkl')

# Title
st.title("🌦 Weather-Related Disease Predictor")
st.markdown("Enter patient symptoms and weather conditions to predict the disease.")

# Basic inputs
temperature = st.slider("Temperature (°C)", 0.0, 50.0, 25.0)
humidity = st.slider("Humidity (%)", 0.0, 100.0, 50.0)
wind_speed = st.slider("Wind Speed (km/h)", 0.0, 50.0, 10.0)
age = st.slider("Age", 0, 100, 30)
gender = st.radio("Gender", ["Male", "Female"])
gender_val = 1 if gender == "Male" else 0

# Symptoms checkboxes (based on dataset)
symptom_names = [
    "nausea", "joint_pain", "abdominal_pain", "high_fever", "chills", "fatigue",
    "runny_nose", "pain_behind_the_eyes", "dizziness", "headache", "chest_pain",
    "vomiting", "cough", "hiv_aids", "nasal_polyps", "asthma", "high_blood_pressure", "severe_headache",
    "weakness", "trouble_seeing", "fever", "body_aches", "sore_throat", "sneezing", "diarrhea",
    "rapid_breathing", "rapid_heart_rate", "pain_behind_eyes", "swollen_glands", "rashes",
    "sinus_headache", "facial_pain", "shortness_of_breath", "reduced_smell_and_taste",
    "skin_irritation", "itchiness", "throbbing_headache", "confusion", "back_pain", "knee_ache"
]

# Store checkbox values
symptom_values = []
for symptom in symptom_names:
    value = st.checkbox(symptom.replace("_", " ").capitalize())
    symptom_values.append(int(value))

# Combine all features
features = np.array([[age, gender_val, temperature, humidity, wind_speed] + symptom_values])

# Scale features
features_scaled = scaler.transform(features)

# Predict
if st.button("Predict Disease"):
    prediction = model.predict(features_scaled)
    disease = label_encoder.inverse_transform(prediction)[0]
    st.success(f"🩺 Predicted Disease: {disease}")