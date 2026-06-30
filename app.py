import streamlit as st
import joblib
import numpy as np

# Load Model
model = joblib.load("models/heart_model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.title("❤️ Heart Disease Prediction System")

st.write("Enter Patient Details")

age = st.number_input("Age", min_value=1)
sex = st.selectbox("Sex", [0, 1])

cp = st.number_input("Chest Pain Type")
trestbps = st.number_input("Resting Blood Pressure")
chol = st.number_input("Cholesterol")
fbs = st.number_input("Fasting Blood Sugar")
restecg = st.number_input("Rest ECG")
thalach = st.number_input("Maximum Heart Rate")
exang = st.number_input("Exercise Induced Angina")
oldpeak = st.number_input("Old Peak")
slope = st.number_input("Slope")
ca = st.number_input("Number of Major Vessels")
thal = st.number_input("Thal")

if st.button("Predict"):

    data = np.array([[age, sex, cp, trestbps,
                      chol, fbs, restecg,
                      thalach, exang,
                      oldpeak, slope,
                      ca, thal]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("⚠️ Heart Disease Detected")
    else:
        st.success("✅ No Heart Disease Detected")