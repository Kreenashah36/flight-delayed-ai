import streamlit as st
import pandas as pd
import pickle
import shap
import requests
import json
import numpy as np

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Flight Delay Prediction System",
    page_icon="✈️",
    layout="wide"
)

# --------------------------------------------------
# MODERN FONT + UI STYLE
# --------------------------------------------------

st.markdown("""
<style>

/* Import modern SaaS font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Background */
.main {
    background-color:#0E1117;
}

/* Main title */
h1 {
    font-size:42px;
    font-weight:700;
    color:#F0F2F6;
}

/* Section headers */
h2 {
    font-size:30px;
    font-weight:600;
    color:#F0F2F6;
}

/* Sub headers */
h3 {
    font-size:22px;
    font-weight:500;
    color:#E0E0E0;
}

/* Paragraph text */
p {
    font-size:16px;
    color:#D1D5DB;
}

/* Button styling */
.stButton>button {
    background-color:#1f77ff;
    color:white;
    border-radius:10px;
    height:3em;
    width:100%;
    font-size:18px;
    font-weight:600;
    border:none;
}

/* Metric value styling */
[data-testid="stMetricValue"] {
    font-size:30px;
    font-weight:700;
}

/* Metric label styling */
[data-testid="stMetricLabel"] {
    font-size:16px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("✈️ Smart Flight Delay Prediction & AI Explanation")

st.markdown("""
<div style="
background: linear-gradient(90deg,#1f77ff,#4f9cff);
padding:15px;
border-radius:10px;
text-align:center;
color:white;
font-size:18px;
">
✈️ AI Powered Aviation Analytics System
</div>
""", unsafe_allow_html=True)

st.write("Book your flight and get AI-powered delay insights.")

st.divider()

# --------------------------------------------------
# GEMINI KEY
# --------------------------------------------------

gemini_key = st.secrets.get("GEMINI_API_KEY", None)

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_artifacts():

    with open("classifier.pkl","rb") as f:
        clf_model = pickle.load(f)

    with open("regressor.pkl","rb") as f:
        reg_model = pickle.load(f)

    with open("features.pkl","rb") as f:
        features = pickle.load(f)

    return clf_model, reg_model, features


clf_model, reg_model, feature_columns = load_artifacts()

# --------------------------------------------------
# GLASS CARD FUNCTION
# --------------------------------------------------

def glass_card(title,value):

    st.markdown(
        f"""
        <div style="
        background: rgba(255,255,255,0.06);
        padding:25px;
        border-radius:18px;
        backdrop-filter: blur(18px);
        border:1px solid rgba(255,255,255,0.12);
        box-shadow: 0 8px 32px rgba(0,0,0,0.35);
        text-align:center;
        transition: all 0.3s ease;">
        
        <h4 style="margin-bottom:5px; opacity:0.8;">{title}</h4>
        <h2 style="font-size:36px; font-weight:700;">{value}</h2>
        
        </div>
        """,
        unsafe_allow_html=True
    )

# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.header("🛫 Flight Details")

col1,col2 = st.columns(2)

with col1:

    month = st.selectbox("Month",list(range(1,13)))
    day_of_month = st.slider("Day of Month",1,31,15)
    day_of_week = st.selectbox("Day of Week (1=Mon)",list(range(1,8)))

with col2:

    distance = st.number_input("Distance (miles)",value=800.0)
    duration = st.number_input("Scheduled Duration (minutes)",value=120.0)

st.header("🌦 Weather Conditions")

col3,col4 = st.columns(2)

with col3:

    max_temp = st.slider("Max Temperature (°F)",-10,120,75)
    precip = st.slider("Precipitation (inches)",0.0,5.0,0.0)

with col4:

    wind_speed = st.slider("Wind Speed (knots)",0,60,10)
    snow = st.slider("Snow (inches)",0.0,20.0,0.0)

st.header("📊 Airport Traffic")

dep_prev = st.slider("Departures Previous Hour",0,50,5)
arr_prev = st.slider("Arrivals Previous Hour",0,50,5)

emoji_mode = st.toggle("😊 Passenger-Friendly Mode",value=True)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("🚀 Predict Flight Delay"):

    with st.spinner("Analyzing flight data with AI... ✈️"):

        input_df = pd.DataFrame(columns=feature_columns)
        input_df.loc[0] = 0

        mapping = {

            "MONTH":month,
            "DAY_OF_MONTH":day_of_month,
            "day_of_week":day_of_week,
            "DISTANCE":distance,
            "CRS_ELAPSED_TIME":duration,
            "max_temp_f":max_temp,
            "precip_in":precip,
            "avg_wind_speed_kts":wind_speed,
            "snow_in":snow,
            "DEP_1hrpre_num":dep_prev,
            "Arr_1hrpre_num":arr_prev
        }

        for col,val in mapping.items():

            if col in feature_columns:

                input_df.at[0,col] = val

        input_df = input_df[feature_columns]

        # CLASSIFICATION

        delay_probability = clf_model.predict_proba(input_df)[0][1]
        delay_prob_percent = round(delay_probability*100,2)

        is_predicted_delayed = delay_probability >= 0.5

        # REGRESSION

        if is_predicted_delayed:

            predicted_log = reg_model.predict(input_df)[0]
            delay_minutes = np.expm1(predicted_log)

        else:

            delay_minutes = np.random.uniform(0,8)

        delay_minutes = int(round(delay_minutes))

        # STATUS RULE

        if delay_probability >= 0.70:

            status = "Delayed"

        else:

            status = "On-Time"

        # --------------------------------------------------
        # RESULTS
        # --------------------------------------------------

        st.divider()
        st.header("📊 Flight Prediction Result")

        colA,colB = st.columns(2)

        with colA:
            glass_card("Predicted Delay",f"{delay_minutes} min")

        with colB:
            glass_card("Delay Probability",f"{delay_prob_percent}%")

        # STATUS INDICATOR

        if status == "Delayed":
            st.markdown("## 🔴 Delayed Flight Detected")
        else:
            st.markdown("## 🟢 Flight On Time")

        st.progress(int(delay_prob_percent))

        # --------------------------------------------------
        # SHAP EXPLANATION
        # --------------------------------------------------

        model_for_shap = reg_model if is_predicted_delayed else clf_model

        explainer = shap.Explainer(model_for_shap)
        shap_values = explainer(input_df)

        shap_df = pd.DataFrame({
            "feature":feature_columns,
            "shap_value":shap_values.values[0]
        })

        shap_df["importance"] = shap_df["shap_value"].abs()

        top_features = shap_df.sort_values(
            by="importance",
            ascending=False
        ).head(5)

        important_features = top_features["feature"].tolist()

        # --------------------------------------------------
        # AI EXPLANATION
        # --------------------------------------------------

        explanation = None

        if gemini_key:

            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}"

            prompt = f"""
You are an airline assistant.

Estimated delay: {delay_minutes} minutes
Flight status: {status}
Probability of delay: {delay_prob_percent}%

Key factors:
{', '.join(important_features[:3])}

Generate a short passenger explanation.
"""

            headers = {"Content-Type":"application/json"}

            data = {
                "contents":[
                    {
                        "parts":[{"text":prompt}]
                    }
                ]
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

            except:
                pass

        if not explanation:
            explanation = f"This flight is expected to be {status.lower()} with about {delay_minutes} minutes delay."

        st.subheader("🧠 AI Passenger Explanation")
        st.info(explanation)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
"Built by Kreena Shah | AI Flight Delay Prediction System | Streamlit + Machine Learning"
)