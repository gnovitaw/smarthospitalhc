import streamlit as st
import pickle
import pandas as pd
st.title("Smart Hospital")
with open("hospital_model.pkl", "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]
dept_map = bundle["dept_map"]

reverse_dept_map = {v: k for k, v in dept_map.items()}
st.header("Patient information")
age = st.number_input("Age",min_value=1,max_value=100,value=13)
gender = st.selectbox("Gender", ["Male", "Female"])
temperature = st.selectbox("Temperature",["Low", "Normal","High"])
heart_rate = st.number_input("Heart Rate",min_value=40,max_value=200,
                          value=80)
duration_days = st.number_input("Duration of Sympotms (Days)",
                                min_value=1, max_value=30, value=1)

#symptoms
st.header("Symptoms")

fever = st.checkbox("Fever")
cough = st.checkbox("Cough")
headache = st.checkbox("Headache")
chest_pain = st.checkbox("Chest Pain")
stomach_pain = st.checkbox("Stomach Pain")
shortness_breath = st.checkbox("Shortness of Breath")
nausea_vomiting = st.checkbox("Nausea / Vomiting")
dizziness = st.checkbox("Dizziness")
skin_rash = st.checkbox("Skin Rash")

#medical history
st.header("Medical History")

asthma = st.checkbox("Asthma")
hypertension = st.checkbox("Hypertension")
heart_disease = st.checkbox("Heart Disease")

#convert text input into numbers
gender_value = 1 if gender == "Male" else 0

temperature_map = {
    "Low": 0,
    "Normal": 1,
    "High": 2
}

temperature_value = temperature_map[temperature]

#collect all patient input
patient_data = {
    "age": age,
    "gender": gender_value,
    "temperature": temperature_value,
    "heart_rate": heart_rate,
    "duration_days": duration_days,
    "fever": int(fever),
    "cough": int(cough),
    "headache": int(headache),
    "chest_pain": int(chest_pain),
    "stomach_pain": int(stomach_pain),
    "shortness_breath": int(shortness_breath),
    "nausea_vomiting": int(nausea_vomiting),
    "dizziness": int(dizziness),
    "skin_rash": int(skin_rash),
    "asthma": int(asthma),
    "hypertension": int(hypertension),
    "heart_disease": int(heart_disease)
}
department_info = {
    "Respiratory Medicine": "Please visit the respiratory department. This is related to breathing, cough, or lung symptoms.",
    "Cardiology": "Please visit the cardiology department. This is related to heart or chest pain symptoms.",
    "Gastroenterology": "Please visit the gastroenterology department. This is related to stomach or digestion problems.",
    "Neurology": "Please visit the neurology department. This is related to headache, dizziness, or nerve problems.",
    "General Medicine": "Please visit the general medicine department for general health checking.",
    "Dermatology": "Please visit the dermatology department. This is related to skin problems or rashes."
}
#predict button
if st.button("Predict Department"):
    input_df = pd.DataFrame([patient_data])

    #make sure the input columns match the training columns
    input_df = input_df.reindex(columns=features, fill_value=0)

    #scale the new patient data
    input_scaled = scaler.transform(input_df)

    #make prediction
    prediction = model.predict(input_scaled)[0]

    #convert prediction number back to department name
    department = reverse_dept_map[prediction]
    st.success(f"Recommended Department: {department}")
    st.write(department_info.get(department))
    st.caption("Note: This is an AI recommendation, not a medical diagnosis.")
