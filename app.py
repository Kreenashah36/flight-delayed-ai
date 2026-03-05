import streamlit as st
import pandas as pd
import pickle
import shap
import requests
import json
import numpy as np

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="Flight Delay Prediction System",
    layout="wide"
)

st.title("✈️ Smart Flight Delay Prediction & AI Explanation")
st.write("Book your flight and get AI-powered delay insights.")

# --------------------------------------------------
# Load Gemini API Key
# --------------------------------------------------
gemini_key = st.secrets.get("GEMINI_API_KEY", None)

# --------------------------------------------------
# Load Hybrid Models & Features
# --------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open("classifier.pkl", "rb") as f:
        clf_model = pickle.load(f)

    with open("regressor.pkl", "rb") as f:
        reg_model = pickle.load(f)

    with open("features.pkl", "rb") as f:
        features = pickle.load(f)

    return clf_model, reg_model, features


clf_model, reg_model, feature_columns = load_artifacts()

# --------------------------------------------------
# UI SECTION
# --------------------------------------------------

st.header("🛫 Flight Details")

col1, col2 = st.columns(2)

with col1:
    month = st.selectbox("Month", list(range(1, 13)))
    day_of_month = st.slider("Day of Month", 1, 31, 15)
    day_of_week = st.selectbox("Day of Week (1=Mon)", list(range(1, 8)))

with col2:
    distance = st.number_input("Distance (miles)", value=800.0)
    duration = st.number_input("Scheduled Duration (minutes)", value=120.0)

st.header("🌦 Weather Conditions")

col3, col4 = st.columns(2)

with col3:
    max_temp = st.slider("Max Temperature (°F)", -10, 120, 75)
    precip = st.slider("Precipitation (inches)", 0.0, 5.0, 0.0)

with col4:
    wind_speed = st.slider("Wind Speed (knots)", 0, 60, 10)
    snow = st.slider("Snow (inches)", 0.0, 20.0, 0.0)

st.header("📊 Airport Traffic")

dep_prev = st.slider("Departures Previous Hour", 0, 50, 5)
arr_prev = st.slider("Arrivals Previous Hour", 0, 50, 5)

emoji_mode = st.toggle("😊 Passenger-Friendly Mode", value=True)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("🚀 Predict Flight Delay"):

    # Create empty row with correct schema
    input_df = pd.DataFrame(columns=feature_columns)
    input_df.loc[0] = 0

    # Fill values
    mapping = {
        "MONTH": month,
        "DAY_OF_MONTH": day_of_month,
        "day_of_week": day_of_week,
        "DISTANCE": distance,
        "CRS_ELAPSED_TIME": duration,
        "max_temp_f": max_temp,
        "precip_in": precip,
        "avg_wind_speed_kts": wind_speed,
        "snow_in": snow,
        "DEP_1hrpre_num": dep_prev,
        "Arr_1hrpre_num": arr_prev
    }

    for col, val in mapping.items():
        if col in feature_columns:
            input_df.at[0, col] = val

    input_df = input_df[feature_columns]

    # ---------------------------------------------
    # Stage 1: Classification
    # ---------------------------------------------
    delay_probability = clf_model.predict_proba(input_df)[0][1]
    is_predicted_delayed = delay_probability >= 0.5

    # ---------------------------------------------
    # Stage 2: Regression
    # ---------------------------------------------
    if is_predicted_delayed:
        predicted_log = reg_model.predict(input_df)[0]
        delay_minutes = np.expm1(predicted_log)
    else:
        delay_minutes = np.random.uniform(0, 8)

    delay_minutes = int(round(delay_minutes))

 
    if delay_probability >= 0.60:
        status = "Delayed"
    else:
        status = "On-Time"

    # ---------------------------------------------
    # Display Results
    # ---------------------------------------------
    st.subheader("📈 Prediction Result")

    delay_prob_percent = round(delay_probability * 100, 2)

    # st.metric("Predicted Delay", f"{delay_minutes} min")
    st.metric("Delay Probability", f"{delay_prob_percent:.2f}%")

    if status == "Delayed":
        st.error(f"Flight Status: {status}")
    else:
        st.success(f"Flight Status: {status}")

    # ---------------------------------------------
    # SHAP Explanation
    # ---------------------------------------------
    model_for_shap = reg_model if is_predicted_delayed else clf_model
    explainer = shap.Explainer(model_for_shap)
    shap_values = explainer(input_df)

    shap_df = pd.DataFrame({
        "feature": feature_columns,
        "shap_value": shap_values.values[0]
    })

    shap_df["importance"] = shap_df["shap_value"].abs()

    top_features = shap_df.sort_values(
        by="importance",
        ascending=False
    ).head(5)

    important_features = top_features["feature"].tolist()

    # ---------------------------------------------
    # Severity Based On Minutes
    # ---------------------------------------------
    if delay_minutes <= 15:
        severity = "minor"
    elif delay_minutes <= 45:
        severity = "moderate"
    elif delay_minutes <= 120:
        severity = "significant"
    else:
        severity = "severe"

    # ---------------------------------------------
    # Gemini Explanation
    # ---------------------------------------------
    explanation = None

    if gemini_key:

        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}"

        prompt = f"""
You are an airline customer service assistant.

Flight delay prediction:
- Estimated delay: {delay_minutes} minutes
- Official status: {status}
- Probability of delay: {delay_prob_percent}%
- Key contributing factors: {', '.join(important_features[:3])}

Adjust tone based on severity:
- Minor: calm
- Moderate: reassuring
- Significant: apologetic
- Severe: serious and empathetic

Generate a short passenger-friendly explanation.
"""

        headers = {"Content-Type": "application/json"}

        data = {
            "contents": [{
                "parts": [{"text": prompt}]
            }]
        }

        try:
            response = requests.post(
                url,
                headers=headers,
                data=json.dumps(data)
            )

            result = response.json()

            if "candidates" in result:
                explanation = result["candidates"][0]["content"]["parts"][0]["text"]

        except Exception:
            pass

    # ---------------------------------------------
    # Fallback Explanation
    # ---------------------------------------------
    if not explanation:

        explanation = (
            f"This flight is expected to be {status.lower()} "
            f"with an estimated delay of {delay_minutes} minutes. "
            f"Our team is monitoring the situation."
        )

    # ---------------------------------------------
    # Emoji Mode
    # ---------------------------------------------
    if emoji_mode:

        emoji_map = {
            "minor": "🟢✈️",
            "moderate": "🟡⏳",
            "significant": "🟠⚠️",
            "severe": "🔴🚨"
        }

        explanation = f"{emoji_map[severity]} {explanation}"

    st.subheader("🧠 AI-Generated Passenger Explanation")
    st.info(explanation)