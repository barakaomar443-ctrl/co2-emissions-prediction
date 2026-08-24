"""
Streamlit App - CO2 Emissions Prediction
Bonus: Interactive UI using the trained ML model
Run with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="CO2 Emissions Predictor", page_icon="🌍", layout="centered")

import os

model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
model = joblib.load(model_path)
features = joblib.load('feature_names.pkl')

st.title("🌍 CO2 Emissions Predictor")
st.markdown("""
Predict a country's **annual CO2 emissions (million tonnes)** from socio-economic and energy indicators.
Built for SDG 13 (Climate Action) — supports climate policy awareness and emissions monitoring.
""")

st.sidebar.header("Input Country Indicators")

population = st.sidebar.number_input("Population", min_value=10000, max_value=1_500_000_000, value=10_000_000, step=100000)
gdp = st.sidebar.number_input("GDP (current US$)", min_value=1e8, max_value=3e13, value=5e11, step=1e9, format="%.0f")
energy_per_capita = st.sidebar.number_input("Energy use per capita (kWh)", min_value=0.0, max_value=300000.0, value=20000.0)
primary_energy_consumption = st.sidebar.number_input("Primary energy consumption (TWh)", min_value=0.0, max_value=45000.0, value=500.0)
methane = st.sidebar.number_input("Methane emissions (Mt CO2eq)", min_value=0.0, max_value=1600.0, value=50.0)
nitrous_oxide = st.sidebar.number_input("Nitrous oxide emissions (Mt CO2eq)", min_value=0.0, max_value=500.0, value=15.0)

gdp_per_capita = gdp / population
energy_intensity = primary_energy_consumption / population

input_df = pd.DataFrame([{
    'population': population,
    'gdp': gdp,
    'energy_per_capita': energy_per_capita,
    'primary_energy_consumption': primary_energy_consumption,
    'methane': methane,
    'nitrous_oxide': nitrous_oxide,
    'gdp_per_capita': gdp_per_capita,
    'energy_intensity': energy_intensity
}])[features]

if st.sidebar.button("Predict CO2 Emissions", type="primary"):
    pred = model.predict(input_df)[0]
    st.metric("Predicted CO2 Emissions", f"{pred:,.2f} Million Tonnes")

    st.subheader("Input Summary")
    st.dataframe(input_df.T.rename(columns={0: "Value"}))

    st.info("This prediction is based on a KNN Regressor trained on OWID CO2 & Greenhouse Gas Emissions data (1995–2022, 164 countries). Predictions are estimates, not exact measurements.")
else:
    st.write("👈 Enter country indicators in the sidebar and click **Predict**.")

st.markdown("---")
st.caption("Data source: Our World in Data (OWID) CO2 and Greenhouse Gas Emissions Dataset | Aligned with UN SDG 13: Climate Action")
