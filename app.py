from datetime import date
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st

from recommendations import get_aqi_category, get_aqi_color, get_recommendations

# Streamlit Cloud: copy keys from st.secrets into environment variables
import os
try:
    for _key in ("AQI_LLM_PROVIDER", "GEMINI_API_KEY"):
        if _key in st.secrets:
            os.environ.setdefault(_key, str(st.secrets[_key]))
except Exception:
    pass  # no secrets file locally: that is fine

from Assistant import (
    NO_FORECAST_FACTS, build_facts, explain_forecast, answer_question,
    fallback_explanation,
)
import Assistant as ai
ai.load_config()      # picks up a new .env / key without restarting the app

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "aqi_model.pkl"
DATA_FILE = BASE_DIR / "data" / "air_quality_clean.csv"

st.set_page_config(
    page_title="AQI Forecast System",
    page_icon="🌫️",
    layout="wide"
)


@st.cache_resource
def load_model():
    with MODEL_FILE.open("rb") as file:
        return pickle.load(file)


st.title("Air Quality Index (AQI) Forecast System")

st.write(
    "Predict tomorrow's Air Quality Index for an Indian city and receive "
    "health recommendations."
)

st.info(
    "The model is trained on CPCB city-wise daily data (2015-2020). "
    "Predictions are estimates, not official forecasts."
)

if not MODEL_FILE.exists():
    st.error(
        "Trained model not found. Please run eda.py "
        "and train_model.py before starting the application."
    )
    st.stop()

try:
    model_data = load_model()
    model = model_data["model"]
    features = model_data["features"]
    cities = model_data["cities"]
except (OSError, pickle.UnpicklingError, KeyError, EOFError) as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()

st.subheader("Enter Today's Air Quality Details:")

with st.form("aqi_form"):
    col1, col2 = st.columns(2)

    with col1:
        city = st.selectbox("City", cities, index=cities.index("Delhi") if "Delhi" in cities else 0)

        today_date = st.date_input("Today's Date", value=date.today())

        aqi_today = st.number_input(
            "AQI Today",
            min_value=0.0, max_value=500.0, value=180.0, step=1.0
        )
        aqi_lag1 = st.number_input(
            "AQI Yesterday",
            min_value=0.0, max_value=500.0, value=170.0, step=1.0
        )
        aqi_lag2 = st.number_input(
            "AQI Two Days Ago",
            min_value=0.0, max_value=500.0, value=160.0, step=1.0
        )

    with col2:
        pm25 = st.number_input(
            "PM2.5 (µg/m³)",
            min_value=0.0, max_value=1000.0, value=90.0, step=1.0
        )
        no2 = st.number_input(
            "NO2 (µg/m³)",
            min_value=0.0, max_value=400.0, value=30.0, step=1.0
        )
        so2 = st.number_input(
            "SO2 (µg/m³)",
            min_value=0.0, max_value=200.0, value=10.0, step=1.0
        )
        co = st.number_input(
            "CO (mg/m³)",
            min_value=0.0, max_value=50.0, value=1.0, step=0.1
        )
        o3 = st.number_input(
            "O3 (µg/m³)",
            min_value=0.0, max_value=300.0, value=35.0, step=1.0
        )

    submitted = st.form_submit_button(
        "Predict Tomorrow's AQI",
        type="primary",
        use_container_width=True
    )

if submitted:
    month = today_date.month
    row = {
        "aqi_today": aqi_today,
        "aqi_lag1": aqi_lag1,
        "aqi_lag2": aqi_lag2,
        "aqi_roll3": (aqi_today + aqi_lag1 + aqi_lag2) / 3,
        "PM2.5": pm25,
        "NO2": no2,
        "SO2": so2,
        "CO": co,
        "O3": o3,
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
    }
    for name in cities:
        row[f"City_{name}"] = 1 if name == city else 0

    # same column order as used during training
    aqi_data = pd.DataFrame([row])[features]

    predicted_aqi = float(model.predict(aqi_data)[0])
    predicted_aqi = max(0.0, min(500.0, predicted_aqi))
    category = get_aqi_category(predicted_aqi)
    color = get_aqi_color(predicted_aqi)

    st.divider()
    st.subheader("Predicted Results")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            f"Predicted AQI for Tomorrow ({city})",
            f"{predicted_aqi:.0f}",
            delta=f"{predicted_aqi - aqi_today:+.0f} vs today",
            delta_color="inverse"
        )
    with col2:
        st.markdown("**Air Quality Category**")
        st.markdown(
            f"<div style='background:{color};color:white;padding:10px;"
            f"border-radius:8px;text-align:center;font-size:22px;'>"
            f"{category}</div>",
            unsafe_allow_html=True
        )
    with col3:
        st.metric("Typical Error (MAE)", f"± {model_data['mae']:.0f} AQI")

    st.progress(int(round(predicted_aqi / 500 * 100)))

    st.subheader("Health Recommendations")
    recommendations = get_recommendations(
        predicted_aqi=predicted_aqi,
        today_aqi=aqi_today,
        pm25=pm25
    )
    for recommendation in recommendations:
        st.markdown(f"- {recommendation}")

    # ---- AI assistant: facts come from the ML model, the LLM only explains them ----
    facts = build_facts(city, str(today_date), predicted_aqi, aqi_today,
                        category, pm25, model_data["mae"], recommendations)
    fallback_text = fallback_explanation(city, predicted_aqi, aqi_today, category,
                                         pm25, model_data["mae"], recommendations)
    with st.spinner("Writing a simple explanation..."):
        st.session_state["aqi_facts"] = facts
        st.session_state["aqi_fallback"] = fallback_text
        st.session_state["aqi_explanation"] = explain_forecast(facts, fallback_text)
        st.session_state["ai_error"] = ai.LAST_ERROR

# ======================= CHATBOT (inline, always available) =======================
st.divider()
st.subheader("Chat with the AQI Assistant")

has_forecast = "aqi_facts" in st.session_state
facts = st.session_state.get("aqi_facts", NO_FORECAST_FACTS)
fallback_text = st.session_state.get("aqi_fallback", "")
if "aqi_chat" not in st.session_state:
    st.session_state["aqi_chat"] = []

if has_forecast:
    st.info("**Forecast explained:** " + st.session_state["aqi_explanation"])
if ai.PROVIDER == "none":
    st.caption("AI model not configured: the assistant answers from built-in air quality guidance. "
               "Add GEMINI_API_KEY to a .env file to turn on full AI answers. "
               f"[{ai.CONFIG_NOTE}]")
elif st.session_state.get("ai_error"):
    st.warning("The AI model could not be reached, so built-in answers were used. "
               "Details: " + st.session_state["ai_error"])
else:
    st.caption(f"AI assistant active ({ai.PROVIDER}).")

with st.container(border=True):
    message_box = st.container(height=320)

    suggestions = ["What do the AQI categories mean?", "Which mask should I wear?",
                   "Is it safe for kids to play outside?"]
    if has_forecast:
        suggestions[0] = "Is it safe to exercise outside tomorrow?"
    columns = st.columns(len(suggestions))
    clicked = None
    for column, text in zip(columns, suggestions):
        if column.button(text, use_container_width=True, key=f"suggest_{text}"):
            clicked = text

    typed = st.chat_input("Ask about air quality, masks, exercise, children, asthma...")
    question = typed or clicked

    with message_box:
        with st.chat_message("assistant"):
            st.markdown("Hi! I'm the AQI assistant. Ask me about air quality and health precautions. "
                        + ("I can also use your forecast above." if has_forecast else
                           "Enter today's details above and click Predict to also get tomorrow's forecast."))
        for message in st.session_state["aqi_chat"]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    if question:
        history = list(st.session_state["aqi_chat"])
        st.session_state["aqi_chat"].append({"role": "user", "content": question})
        with st.spinner("Thinking..."):
            reply = answer_question(question, facts, fallback_text, history)
        st.session_state["aqi_chat"].append({"role": "assistant", "content": reply})
        st.session_state["ai_error"] = ai.LAST_ERROR
        st.rerun()

    if st.session_state["aqi_chat"] and st.button("Clear chat"):
        st.session_state["aqi_chat"] = []
        st.rerun()

st.caption("AI answers are general guidance, not medical advice. "
           "The AQI number comes from the ML model; the AI only explains it.")

st.divider()
st.subheader("Data Analysis")

if DATA_FILE.exists():
    data = pd.read_csv(DATA_FILE, parse_dates=["Date"])

    col1, col2 = st.columns(2)

    with col1:
        st.write("Average AQI by City")
        city_average = data.groupby("City")["AQI"].mean().sort_values(ascending=False)
        st.bar_chart(city_average)

    with col2:
        st.write("PM2.5 vs AQI")
        st.scatter_chart(
            data.sample(min(len(data), 2000), random_state=42),
            x="PM2.5",
            y="AQI"
        )

    view_city = st.selectbox("Seasonal trend for city", cities, key="trend_city")
    monthly = (
        data[data["City"] == view_city]
        .assign(Month=lambda d: d["Date"].dt.month)
        .groupby("Month")["AQI"]
        .mean()
        .dropna()
    )
    st.write(f"Average AQI by Month: {view_city}")
    st.bar_chart(monthly)

    st.write("Top Features Used by the Model")
    importance = pd.Series(model.feature_importances_, index=features)
    st.bar_chart(importance.sort_values(ascending=False).head(8))

else:
    st.warning("Dataset not found. Run eda.py first")


st.sidebar.title("Model Information")
st.sidebar.write("Algorithm: Random Forest Regressor")
st.sidebar.write("Task: Next-day AQI forecast")

st.sidebar.metric("Test MAE", f"{model_data['mae']:.2f}")
st.sidebar.metric("Test RMSE", f"{model_data['rmse']:.2f}")
st.sidebar.metric("Test R2 Score", f"{model_data['r2']:.3f}")
st.sidebar.metric("Baseline MAE (tomorrow = today)", f"{model_data['baseline_mae']:.2f}")

st.sidebar.caption(
    "Metrics are measured on the last 365 days, which the model never saw in training."
)
