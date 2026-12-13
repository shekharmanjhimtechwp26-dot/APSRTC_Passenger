import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="APSRTC Passenger Predictor", layout="centered")

st.title("🚌 APSRTC Passenger Predictor")
st.write("Enter the bus trip details below to predict the estimated passenger count.")

@st.cache_resource
def load_model():
    return joblib.load('apsrtc_pax.sav')

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model file 'apsrtc_pax.sav': {e}")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    capacity = st.number_input("Capacity", min_value=1, max_value=120, value=49)
    occupancy_rate = st.slider("Occupancy Rate (%)", min_value=0.0, max_value=100.0, value=65.0)
    distance_km = st.number_input("Distance (km)", min_value=1.0, value=300.0)
    fare_per_passenger = st.number_input("Fare per Passenger (₹)", min_value=0.0, value=500.0)

with col2:
    revenue = st.number_input("Revenue (₹)", min_value=0.0, value=15000.0)
    fuel_consumed_liters = st.number_input("Fuel Consumed (Liters)", min_value=1.0, value=80.0)
    month = st.number_input("Month (1-12)", min_value=1, max_value=12, value=11)
    day_of_week = st.number_input("Day of Week (1-7)", min_value=1, max_value=7, value=2)

if st.button("Predict Passengers", type="primary"):
    input_data = pd.DataFrame({
        'capacity': [capacity],
        'occupancy_rate': [occupancy_rate],
        'distance_km': [distance_km],
        'fare_per_passenger': [fare_per_passenger],
        'revenue': [revenue],
        'fuel_consumed_liters': [fuel_consumed_liters],
        'month': [month],
        'day_of_week': [day_of_week]
    })
    
    try:
        prediction = model.predict(input_data)[0]
        predicted_passengers = int(np.round(prediction))
        st.success(f"🎯 Predicted Passengers: **{predicted_passengers}** (Exact value: {prediction:.2f})")
    except Exception as e:
        st.error(f"Error making prediction: {e}")
