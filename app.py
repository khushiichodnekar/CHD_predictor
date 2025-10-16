import streamlit as st
import pandas as pd
import pickle

#  Load Model and Feature Order 
try:
    with open('model.pkl', 'rb') as file:
        model = pickle.load(file)
    with open('feature_order.pkl', 'rb') as f:
        FEATURE_ORDER = pickle.load(f)
except Exception as e:
    st.error(f"Error loading model files: {e}. Please run model_trainer.py first.")
    st.stop()

# Streamlit Setup 
st.set_page_config(page_title="CHD Risk Predictor", layout="wide")
st.title("💓 Coronary Heart Disease (CHD) Risk Prediction")
st.markdown("---")
st.sidebar.header("Patient Input Parameters")

# User Input Function 
def user_input_features():
    # Helper function for binary inputs
    def binary_select(label):
        return st.sidebar.selectbox(label, options=['No', 'Yes'])

    st.sidebar.subheader("Demographics & Lifestyle")
    male = st.sidebar.selectbox('Sex (1 = Male, 0 = Female)', options=[1, 0])
    age = st.sidebar.slider('Age (years)', 30, 70, 45)
    currentSmoker_input = binary_select('Current Smoker?')
    cigsPerDay = st.sidebar.slider('Cigarettes Per Day', 0, 70, 0)

    st.sidebar.subheader("Medical History")
    BPMeds = binary_select('On BP Medication?')
    prevalentStroke = binary_select('History of Stroke?')
    prevalentHyp = binary_select('History of Hypertension?')
    diabetes = binary_select('Has Diabetes?')

    st.sidebar.subheader("Current Vitals & Labs")
    totChol = st.sidebar.slider('Total Cholesterol (mg/dL)', 100, 700, 240)
    sysBP = st.sidebar.slider('Systolic BP (mmHg)', 80.0, 300.0, 130.0)
    diaBP = st.sidebar.slider('Diastolic BP (mmHg)', 50.0, 160.0, 85.0)
    BMI = st.sidebar.slider('BMI (kg/m²)', 15.0, 50.0, 25.0)
    heartRate = st.sidebar.slider('Heart Rate (bpm)', 40, 150, 75)
    glucose = st.sidebar.slider('Glucose (mg/dL)', 50, 450, 90)

    # Convert Yes/No to 1/0
    mapping = {'Yes': 1, 'No': 0}

    data = {
        'male': male,
        'age': age,
        'currentSmoker': mapping[currentSmoker_input],
        'cigsPerDay': cigsPerDay if mapping[currentSmoker_input] == 1 else 0,
        'BPMeds': mapping[BPMeds],
        'prevalentStroke': mapping[prevalentStroke],
        'prevalentHyp': mapping[prevalentHyp],
        'diabetes': mapping[diabetes],
        'totChol': totChol,
        'sysBP': sysBP,
        'diaBP': diaBP,
        'BMI': BMI,
        'heartRate': heartRate,
        'glucose': glucose
    }

    # Create DataFrame in expected order
    features = pd.DataFrame(data, index=[0])
    features = features[FEATURE_ORDER]  # Reorder to match training
    return features

#Input Collection 
input_df = user_input_features()
st.subheader('🧾 Your Input Profile')
st.dataframe(input_df)
st.markdown("---")

#  Prediction & Output 
if st.button("🔍 Calculate CHD Risk"):
    prediction_proba = model.predict_proba(input_df)[0][1] * 100
    prediction = model.predict(input_df)[0]

    st.subheader('Prediction Result')
    st.metric("10-Year CHD Risk", f"{prediction_proba:.2f}%")

    if prediction == 1:
        st.error("🚨 **High Risk:** Likely to develop CHD within 10 years.")
    else:
        st.success("✅ **Low Risk:** Unlikely to develop CHD within 10 years.")

    st.subheader("Model Reflection")
    st.markdown("""
    * **Most Influential Factors:** Age, Systolic BP, Total Cholesterol, Smoking.
    * **Ethical Note:** Model trained on Framingham dataset (limited diversity) — not for clinical use.
    """)
    st.balloons()
