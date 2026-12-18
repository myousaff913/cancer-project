import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Lung Cancer AI", page_icon="🫁", layout="centered")

@st.cache_resource
def load_assets():
    model = joblib.load('stable_model.pkl')
    scaler = joblib.load('stable_scaler.pkl')
    return model, scaler

model, scaler = load_assets()

st.title("🫁 Lung Cancer Risk Predictor")
st.write("Enter details to get an accurate AI-based risk assessment.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", 18, 100, 30)
        gender = st.selectbox("Gender", [0, 1], format_func=lambda x: "Male" if x==1 else "Female")
        smoking = st.number_input("Pack Years (Smoking)", 0.0, 100.0, 0.0)
    with col2:
        alcohol = st.number_input("Alcohol Consumption", 0.0, 10.0, 0.5)
        radon = st.number_input("Radon Exposure", 0.0, 10.0, 0.5)
        asbestos = st.number_input("Asbestos Exposure", 0.0, 10.0, 0.2)
    
    submit = st.form_submit_button("Predict Now")

if submit:

    raw_data = np.array([[age, gender, smoking, radon, asbestos, alcohol]])
    scaled_data = scaler.transform(raw_data)
    

    prob = float(model.predict_proba(scaled_data)[0][1])
    

    threshold = 0.75 
    
    st.markdown("---")
    if prob > threshold:
        st.error(f"###  HIGH RISK DETECTED")
        st.write(f"Confidence: **{prob*100:.1f}%**")
        st.progress(prob)
    else:
        st.success(f"###  LOW RISK / CLEAR")
        st.write(f"Confidence: **{(1-prob)*100:.1f}%**")
        st.progress(prob)

st.sidebar.markdown("### How it works?")
st.sidebar.info("The model analyzes lifestyle and environmental data. For young non-smokers, it should show Low Risk.")