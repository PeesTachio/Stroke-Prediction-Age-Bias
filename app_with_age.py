import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load model
try:
    model = joblib.load("svm_model_with_age.pkl")
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}. Please ensure 'svm_model_with_age.pkl' is in the correct directory.")
    st.stop()

st.title("Prediksi Risiko Penyakit Stroke")

age = st.number_input("Umur", min_value=1, max_value=120, value=30)
gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])

def convert_to_binary(value):
    return 1 if value == "Ya" else 0

chest_pain = st.selectbox("Nyeri Dada", ["No", "Yes"])
high_blood_pressure = st.selectbox("Hipertensi", ["No", "Yes"])
irregular_heartbeat = st.selectbox("Detak Jantung No Teratur", ["No", "Yes"])
shortness_of_breath = st.selectbox("Sesak Napas", ["No", "Yes"])
fatigue_weakness = st.selectbox("Kelelahan", ["No", "Yes"])
dizziness = st.selectbox("Pusing", ["No", "Yes"])
swelling_edema = st.selectbox("Bengkak/Edema", ["No", "Yes"])
neck_jaw_pain = st.selectbox("Nyeri Leher/Rahang", ["No", "Yes"])
excessive_sweating = st.selectbox("Berkeringat Berlebihan", ["No", "Yes"])
persistent_cough = st.selectbox("Batuk Kronis", ["No", "Yes"])
nausea_vomiting = st.selectbox("Mual/Muntah", ["No", "Yes"])
chest_discomfort = st.selectbox("KetidaknYesmanan Dada", ["No", "Yes"])
cold_hands_feet = st.selectbox("Tangan/Kaki Dingin", ["No", "Yes"])
snoring_sleep_apnea = st.selectbox("Mendengkur/Sleep Apnea", ["No", "Yes"])
anxiety_doom = st.selectbox("Kecemasan", ["No", "Yes"])

if st.button("Prediksi"):
    input_data = {
        'age': int(age),
        'gender': gender,
        'chest_pain': convert_to_binary(chest_pain),
        'high_blood_pressure': convert_to_binary(high_blood_pressure),
        'irregular_heartbeat': convert_to_binary(irregular_heartbeat),
        'shortness_of_breath': convert_to_binary(shortness_of_breath),
        'fatigue_weakness': convert_to_binary(fatigue_weakness),
        'dizziness': convert_to_binary(dizziness),
        'swelling_edema': convert_to_binary(swelling_edema),
        'neck_jaw_pain': convert_to_binary(neck_jaw_pain),
        'excessive_sweating': convert_to_binary(excessive_sweating),
        'persistent_cough': convert_to_binary(persistent_cough),
        'nausea_vomiting': convert_to_binary(nausea_vomiting),
        'chest_discomfort': convert_to_binary(chest_discomfort),
        'cold_hands_feet': convert_to_binary(cold_hands_feet),
        'snoring_sleep_apnea': convert_to_binary(snoring_sleep_apnea),
        'anxiety_doom': convert_to_binary(anxiety_doom)
    }

    feature_names = [
        'age', 'gender', 'chest_pain', 'high_blood_pressure',
        'irregular_heartbeat', 'shortness_of_breath', 'fatigue_weakness',
        'dizziness', 'swelling_edema', 'neck_jaw_pain', 'excessive_sweating',
        'persistent_cough', 'nausea_vomiting', 'chest_discomfort',
        'cold_hands_feet', 'snoring_sleep_apnea', 'anxiety_doom'
    ]
    
    input_df = pd.DataFrame([input_data], columns=feature_names)

    try:
        proba = model.predict_proba(input_df)[0]
        risk_score = proba[1]

        st.write("--- Prediksi Hasil ---")
        if risk_score > 0.5:
            st.error("⚠️ Pasien BERISIKO penyakit stroke!")
        else:
            st.success("✅ Pasien TIDAK berisiko penyakit stroke.")

        st.write(f"Probabilitas No berisiko: {proba[0]:.2%}")
        st.write(f"Probabilitas berisiko: {proba[1]:.2%}")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.write("Please check your input values and the model's expected format.")
