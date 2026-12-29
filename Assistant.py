"""
assistant.py
------------
AI air quality assistant. The ML model gives the numbers; the LLM only
EXPLAINS them in simple language and answers health questions.

Provider is chosen with the environment variable AQI_LLM_PROVIDER:
    "gemini"  -> Google Gemini API   (needs GEMINI_API_KEY)
    "ollama"  -> local model via Ollama (no key, needs Ollama running)
    "none"    -> no AI call, uses the built-in rule-based explanation (default)

If the AI call fails for any reason, the app falls back to the rule-based text,
so the app never breaks.
"""

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

# AI Configuration
PROVIDER = "none"
GEMINI_MODEL = "gemini-2.5-flash"
OLLAMA_MODEL = "llama3.2"

CONFIG_NOTE = ""
LAST_ERROR = ""

_HERE = Path(__file__).resolve().parent


def load_config():
    """Load environment variables from .env file."""

    global PROVIDER, GEMINI_MODEL, OLLAMA_MODEL, CONFIG_NOTE

    load_dotenv(dotenv_path=_HERE / ".env", override=True)

    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL", "gemini-3.5-flash-lite"
    )

    OLLAMA_MODEL = os.getenv(
        "OLLAMA_MODEL", "llama3.2"
    )

    has_key = bool(os.getenv("GEMINI_API_KEY", "").strip())

    PROVIDER = (
        os.getenv("AQI_LLM_PROVIDER", "").lower()
        or ("gemini" if has_key else "none")
    )

    if PROVIDER == "gemini" and not has_key:
        CONFIG_NOTE = "GEMINI_API_KEY is missing."

    else:
        CONFIG_NOTE = ""


# Load configuration
load_config()

SYSTEM_PROMPT = (
    "You are an air quality assistant inside a student project that forecasts tomorrow's AQI "
    "for Indian cities.\n"
    "Rules:\n"
    "- Use only the FACTS provided. Never invent numbers. The forecast is an estimate, so say it "
    "can be off by roughly the typical error given in the facts.\n"
    "- Explain in simple language for a non-technical person, in at most 120 words.\n"
    "- Give practical tips for the AQI category (masks, limiting outdoor exercise, windows, "
    "children, older adults, people with asthma or heart conditions).\n"
    "- You are not a doctor. Never diagnose. For symptoms like chest pain or trouble breathing, "
    "tell the person to seek medical care.\n"
    "- If the question is not about air quality, pollution or related health precautions, politely "
    "say you can only help with air quality."
)

EMERGENCY_WORDS = [
    "chest pain", "can't breathe", "cannot breathe", "trouble breathing",
    "struggling to breathe", "difficulty breathing", "unconscious", "faint",
    "heart attack", "asthma attack", "blue lips", "emergency",
]
EMERGENCY_REPLY = (
    "This sounds like it could be a medical emergency. Please call your local emergency number "
    "(112 in India) or get to a doctor or hospital right away. I'm an air quality assistant and "
    "can't give medical advice."
)


AQI_SCALE = ("Indian AQI categories: Good 0-50, Satisfactory 51-100, Moderate 101-200, "
             "Poor 201-300, Very Poor 301-400, Severe 401-500.")

NO_FORECAST_FACTS = (
    "No forecast has been generated yet.\n" + AQI_SCALE + "\n"
    "Answer general questions about AQI, pollutants (PM2.5, PM10, NO2, SO2, CO, O3) and health "
    "precautions. If the user asks about tomorrow's air quality, tell them to enter today's "
    "details in the form above and click Predict."
)

# ----------------------------------------------------------------------------
# Facts the LLM is allowed to use (comes from the ML model, not from the LLM)
# ----------------------------------------------------------------------------
def build_facts(city, date_text, forecast, today_aqi, category, pm25, mae, tips):
    change = forecast - today_aqi
    return (
        f"City: {city}\n"
        f"Date of data: {date_text}\n"
        f"AQI today: {today_aqi:.0f}\n"
        f"Forecast AQI for tomorrow: {forecast:.0f} ({category})\n"
        f"Change from today: {change:+.0f}\n"
        f"Today's PM2.5: {pm25:.0f} ug/m3\n"
        f"Typical forecast error of the model: about {mae:.0f} AQI points\n"
        f"Standard health tips for this category: {' '.join(tips)}\n"
        f"{AQI_SCALE}"
    )


# ----------------------------------------------------------------------------
# LLM call (returns None on any failure so the caller can fall back)
# ----------------------------------------------------------------------------
def ask_llm(user_prompt):
    global LAST_ERROR

    LAST_ERROR = ""

    try:
        if PROVIDER == "gemini":

            key = os.getenv("GEMINI_API_KEY", "")

            if not key:
                LAST_ERROR = "Gemini API key is missing."
                return None

            from google import genai

            client = genai.Client(api_key=key)

            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_prompt,
                config={
                    "system_instruction": SYSTEM_PROMPT,
                    "temperature": 0.3,
                    "max_output_tokens": 500
                }
            )

            answer = (response.text or "").strip()

            if answer:
                return answer

            LAST_ERROR = "Gemini returned an empty response."
            return None

        elif PROVIDER == "ollama":

            reply = requests.post(
                "http://localhost:11434/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt}
                    ]
                },
                timeout=60
            )

            reply.raise_for_status()

            return reply.json()["message"]["content"].strip() or None

    except Exception as error:

        LAST_ERROR = f"{type(error).__name__}: {str(error)}"

        return None

    return None


# ----------------------------------------------------------------------------
# Rule-based fallback (used when no AI is configured or the call fails)
# ----------------------------------------------------------------------------
def fallback_explanation(city, forecast, today_aqi, category, pm25, mae, tips):
    change = forecast - today_aqi
    if change >= 20:
        trend = "worse than today"
    elif change <= -20:
        trend = "better than today"
    else:
        trend = "about the same as today"
    text = (
        f"Tomorrow's air quality in {city} is forecast to be **{category}** "
        f"(AQI about {forecast:.0f}), {trend}. The forecast can be off by roughly "
        f"{mae:.0f} AQI points. "
    )
    if pm25 > 60 and not any("PM2.5" in tip for tip in tips):
        text += "PM2.5, the fine dust that reaches deep into the lungs, is high today. "
    return text + " ".join(tips)


# ----------------------------------------------------------------------------
# Public functions used by app.py
# ----------------------------------------------------------------------------
def explain_forecast(facts, fallback_text):
    prompt = f"FACTS:\n{facts}\n\nTask: explain tomorrow's forecast and what the person should do."
    return ask_llm(prompt) or fallback_text


FAQ = [
    (["category", "categories", "scale", "what does aqi", "what is aqi", "mean"], AQI_SCALE),
    (["mask", "n95"], "An N95 (or FFP2) mask filters fine particles like PM2.5 and is useful when AQI "
                      "is Poor or worse. Cloth and surgical masks help much less. It must fit tightly."),
    (["child", "kid", "baby", "school"], "Children breathe faster and are more sensitive to polluted air. "
                      "When AQI is Poor or worse, keep outdoor play and sports short or indoors."),
    (["jog", "run", "exercise", "walk", "gym", "cycle", "outdoor", "play"],
     "When AQI is Moderate, sensitive people should go easy on long outdoor exercise. When it is Poor or "
     "worse, move workouts indoors or to a time when the air is cleaner (often midday, not early morning)."),
    (["asthma", "lung", "heart", "elderly", "older", "pregnan", "allerg"],
     "People with asthma, lung or heart disease, older adults and pregnant women should avoid outdoor "
     "exertion from AQI 101 upward, keep their prescribed medicines handy and follow their doctor's advice."),
    (["purifier", "indoor", "window", "home"], "On Poor or worse days keep windows closed, avoid burning "
     "anything indoors, and use a HEPA air purifier if you have one."),
    (["pm2.5", "pm10", "pollutant", "no2", "so2", "ozone", "o3", " co "],
     "PM2.5 and PM10 are tiny dust particles (PM2.5 reaches deepest into the lungs). NO2 and SO2 come mostly "
     "from vehicles and industry, CO from incomplete burning, and O3 (ozone) forms in strong sunlight."),
]


def rule_based_answer(question, forecast_text=""):
    q = f" {question.lower()} "
    for words, answer in FAQ:
        if any(w in q for w in words):
            return answer
    base = ("I can help with AQI categories, masks, exercise, children, sensitive groups and what "
            "pollutants mean. ")
    return base + (forecast_text if forecast_text else
                   "Enter today's details above and click Predict to get tomorrow's forecast.")


def _history_text(history, limit=6):
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in (history or [])[-limit:]]
    return ("Conversation so far:\n" + "\n".join(lines) + "\n\n") if lines else ""


def answer_question(question, facts, fallback_text="", history=None):
    q = question.lower()
    if any(word in q for word in EMERGENCY_WORDS):          # guardrail runs BEFORE the LLM
        return EMERGENCY_REPLY
    prompt = f"FACTS:\n{facts}\n\n{_history_text(history)}User question: {question}"
    answer = ask_llm(prompt)
    if answer:
        return answer
    return rule_based_answer(question, fallback_text)
