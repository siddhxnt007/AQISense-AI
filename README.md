# AQISense - AI

**Next-day air quality forecasts for Indian cities, explained by an AI assistant.**

AQISense - AI predicts **tomorrow's Air Quality Index (AQI)** from today's air quality using a Random Forest model trained on CPCB data, then lets users chat with an AI assistant that explains the forecast in plain language and answers health questions.

**Live demo:** [add your Streamlit link here]

<!-- Add screenshots once you have them:
![Forecast](reports/app_forecast.png)
![Chatbot](reports/app_chatbot.png)
-->

---

## Why this project

Air pollution is a daily health risk in India, but an AQI number on its own is hard to act on. AQISense - AI does two things:

1. **Forecasts** tomorrow's AQI so people and authorities get a one-day warning of bad air days.
2. **Explains** the forecast in simple words and answers questions such as "Is it safe for my child to play outside?"

## Features

- Next-day AQI forecast for 8 Indian cities
- AQI category (Good to Severe) with colour coding and a health recommendation
- AI chat assistant (Google Gemini) that explains the forecast and answers air quality and health questions
- Works without an AI key: a built-in rule-based assistant answers common questions
- Safety guardrails for medical emergencies
- Data analysis section: average AQI by city, PM2.5 vs AQI, monthly trend per city and feature importance

## How it works

```mermaid
flowchart LR
    A[CPCB daily data] --> B[Cleaning and EDA<br/>eda.py]
    B --> C[Feature engineering<br/>and model training<br/>train_model.py]
    C --> D[(aqi_model.pkl)]
    D --> E[Streamlit app<br/>app.py]
    E --> F[Forecast and AQI category]
    F --> G[AI assistant<br/>assistant.py]
    G --> H[Plain-language explanation<br/>and health Q&A]
```


**The ML model produces every number. The AI only explains them.** The assistant is given a fixed set of facts (city, today's AQI, the forecast, category, PM2.5 and the model's typical error) and is instructed not to invent numbers.

## Dataset

- **Source:** [Air Quality Data in India (2015-2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) on Kaggle (`city_day.csv`), based on Central Pollution Control Board (CPCB) data
- **Raw:** 29,531 daily records, 26 cities, 2015-01-01 to 2020-07-01
- **After cleaning:** 14,043 daily records for 8 cities: Bengaluru, Chennai, Delhi, Gurugram, Hyderabad, Lucknow, Patna and Visakhapatnam

## Approach

### 1. Cleaning (`eda.py`)
- Kept cities with at least 1,400 days of data and less than 30% missing AQI
- Removed impossible values: AQI above 500 (the scale ends at 500, but the raw data reaches 2,049), negative readings and CO above 50 (sensor error). Real pollution spikes were kept
- Rebuilt a full daily calendar for each city, then filled gaps of up to 5 days with time-based interpolation. Longer gaps were not filled
- Dropped PM10 as a feature because about 44% of it is still missing after cleaning

### 2. Exploratory analysis (`reports/`)
- Delhi's average AQI is 381 in November and 356 in January, against 131 in August
- North Indian cities (Delhi, Patna, Lucknow, Gurugram) peak in winter, while Chennai and Bengaluru stay between about 70 and 130 all year, so month and city are useful features
- PM10 (0.89) and PM2.5 (0.86) correlate most strongly with AQI

### 3. Why forecast tomorrow, not today?
AQI is calculated directly from pollutant levels with a fixed CPCB formula. Predicting today's AQI from today's pollutants is just a formula lookup: almost any model scores R2 close to 0.99 and proves nothing. Forecasting **tomorrow's** AQI is a real prediction problem.

### 4. Features and split (`train_model.py`)
- Today's AQI, yesterday's AQI, the AQI two days ago, and their 3-day average
- Today's PM2.5, NO2, SO2, CO and O3
- Month (sine and cosine, to capture the yearly cycle) and city (one-hot encoded)
- Lag features are only built from consecutive days
- **Time-based split:** the last 365 days are the test set. A random split would let the model learn from days after the ones it is tested on

## Results

Test set: the last 365 days (July 2019 to July 2020), 2,889 records, never seen in training.

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Baseline (tomorrow = today) | 20.38 | 32.34 | 0.876 |
| Linear Regression | 21.68 | 30.93 | 0.886 |
| **Random Forest** | **17.40** | **25.69** | **0.922** |

- The Random Forest has about 15% lower error (MAE) than the "tomorrow equals today" baseline
- On average the forecast is within about 17 AQI points of the real value
- AQI changes slowly from day to day, so even the baseline scores well. Comparing against it is the honest measure of what the model adds
- Most important features: PM2.5 (60%) and today's AQI (32%)

## AI assistant

`assistant.py` connects the app to Google Gemini (or a local model through Ollama).

| Behaviour | Detail |
|---|---|
| **Grounded answers** | The model sees only the facts produced by the ML model plus the AQI category scale |
| **Medical emergency guardrail** | Phrases like "chest pain" or "can't breathe" skip the AI and show an emergency message (112 in India) |
| **Scope limit** | The assistant is instructed it is not a doctor, never diagnoses and answers only air quality questions |
| **Conversation memory** | The last few messages are passed in so follow-up questions make sense |
| **Graceful fallback** | If no key is set or the AI call fails, built-in rule-based answers are used and the reason is shown in the app |

## Limitations

- **The test year includes the COVID-19 lockdown** (March to July 2020), when pollution fell sharply and unusually. Performance in a normal year may differ
- Only 8 cities are covered, each by a small number of monitoring stations
- Weather (wind, temperature, humidity, rainfall) is not used. Adding it is the most likely way to improve the forecast
- It forecasts one day ahead only, and sudden spikes (for example around Diwali or crop burning) are hard to predict
- The AI assistant can make mistakes. Its answers are general guidance, **not medical advice**

## Future improvements

- Add weather data and compare Gradient Boosting and XGBoost with hyperparameter tuning
- Pull live pollution data from an API instead of manual input
- Forecast several days ahead and predict the AQI category as well as the value
- Evaluate the assistant on a fixed set of test questions
- Containerise with Docker and add automated checks (CI)

## Project structure

```
AQISense-AI/
├── data/
│   ├── city_day.csv             # raw Kaggle data
│   └── air_quality_clean.csv    # created by eda.py
├── models/
│   └── aqi_model.pkl            # created by train_model.py
├── reports/                     # charts created by eda.py
├── app.py                       # Streamlit web app + chatbot
├── assistant.py                 # AI assistant (Gemini / Ollama / rule-based fallback)
├── eda.py                       # cleaning + exploratory analysis
├── train_model.py               # features, training, evaluation
├── recommendations.py           # AQI category + health advice
├── check_ai.py                  # diagnoses AI connection problems
├── requirements.txt
├── .env.example                 # template for your API key
├── .gitignore
└── README.md
```

## Getting started

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download city_day.csv from Kaggle and place it in the data/ folder

# 4. Clean the data and create the charts
python eda.py

# 5. Train the model
python train_model.py

# 6. Start the app
streamlit run app.py
```

### Turn on the AI assistant (optional)

1. Create a free API key in Google AI Studio.
2. Copy `.env.example` to a new file named exactly `.env` in the project folder and paste your key:
   ```
   GEMINI_API_KEY=your_key_here
   AQI_LLM_PROVIDER=gemini
   ```
3. Run `python check_ai.py` to confirm the connection, then start the app. The chat section should say **"AI assistant active (gemini)"**.

Never commit your `.env` file. It is listed in `.gitignore`.

To use a local model instead, install [Ollama](https://ollama.com), run `ollama pull llama3.2` and set `AQI_LLM_PROVIDER=ollama`.

### Deploy on Streamlit Community Cloud

1. Push the project to GitHub, including `models/aqi_model.pkl` and `data/air_quality_clean.csv` (the app needs both).
2. Create the app on [share.streamlit.io](https://share.streamlit.io) with `app.py` as the main file.
3. Add `GEMINI_API_KEY` and `AQI_LLM_PROVIDER` under the app's **Secrets** settings.
4. Pin your library versions in `requirements.txt`, especially `scikit-learn`, because the model is saved as a pickle file.

## Tech stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit, Google Gemini API

## Disclaimer

AQISense - AI is a learning project. Forecasts are estimates, not official air quality predictions, and the assistant does not provide medical advice. For official AQI data, see the Central Pollution Control Board (CPCB).

## Author

**Siddhant Selkar**
[LinkedIn](https://linkedin.com/in/siddhant-selkar-46295b258) | [GitHub](https://github.com/siddhxnt007) | selkarsiddhant87@gmail.com
