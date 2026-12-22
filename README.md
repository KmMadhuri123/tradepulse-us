# TradePulse US 📈

**An end-to-end machine learning web application that predicts 5-day forward return signals (`Buy` / `Hold` / `Sell`) for 25 US stocks using live market data and macro/cross-border context.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://tradepulse-us.onrender.com)
[![GitHub Repo](https://img.shields.io/badge/GitHub-tradepulse--us-181717?style=for-the-badge&logo=github)](https://github.com/KmMadhuri123/tradepulse-us)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

---

## 🌐 Live Demo

- **Web App (FastAPI + Custom HTML/CSS/JS):** [https://tradepulse-us.onrender.com](https://tradepulse-us.onrender.com)
  *(Note: Hosted on Render's free tier—the first request after inactivity may take ~50 seconds to wake up.)*

---

## 📌 Project Overview

**TradePulse US** is designed for retail investors—especially Indian investors tracking US equities—who want a quick, data-driven view of short-term stock momentum alongside broader market fear and currency context.

Instead of relying on static CSV datasets, the application pulls **live daily market data** via `yfinance`, engineers **12 technical and macro features**, and classifies each stock's **5-day forward return** into one of three actionable signals:

| Signal | Class | Definition (`Future_Return_5d`) |
| :--- | :---: | :--- |
| **Buy** | `2` | `> +2.0%` over the next 5 trading days |
| **Hold** | `1` | Between `-2.0%` and `+2.0%` |
| **Sell** | `0` | `< -2.0%` over the next 5 trading days |

---

## ✨ Key Features

- **Live Market Data Pipeline:** Fetches real-time historical data (`yfinance`)—a rolling 5-year window for training and a 6-month window for live inference.
- **Cross-Border & Macro Awareness:** Integrates **^VIX** (CBOE Volatility / "Market Fear" Index) and **USDINR=X** (USD/INR exchange rate) alongside stock-specific technical indicators.
- **Honest Conviction Badge (Margin Rule):** Measures the gap between the top two predicted probabilities (`margin = P_1st - P_2nd`) so users aren't misled by close coin-flip predictions:
  - `Gap < 5%`: **Low (Mixed Signal)**
  - `Gap 5% – 12%`: **Moderate Conviction**
  - `Gap >= 12%`: **High Conviction**
- **Plain-English Market Fear Indicator (`^VIX`):**
  - `< 15`: Calm | `15–20`: Slightly Elevated | `20–30`: Nervous | `>= 30`: High Fear
- **Dual Frontends Sharing One Model Artifact:**
  - **FastAPI + HTML/CSS/JS** web app for fast, lightweight predictions via REST API (`/predict/{ticker}`).
  - **Streamlit + Plotly** interactive dashboard for deep-dive visual exploration.

---

## 🧠 Feature Engineering (12 Model Inputs)

All features are engineered strictly from daily OHLCV stock data and forward-filled macro indicators:

| Category | Feature | Description |
| :--- | :--- | :--- |
| **Macro & FX** | `USDINR=X` | USD to INR exchange rate (cross-border investor context) |
| **Macro & FX** | `^VIX` | CBOE Volatility Index (overall US market fear/swing size) |
| **Returns** | `Return_1d` | 1-day percentage price change |
| **Returns** | `Return_5d` | 5-day percentage price change |
| **Trend & Risk** | `SMA_Ratio` | 10-day SMA divided by 30-day SMA (`> 1.0` = short-term uptrend) |
| **Trend & Risk** | `Volatility_10d` | 10-day rolling standard deviation of daily returns |
| **Trend & Risk** | `Volume_Ratio` | Today's volume divided by 20-day average volume |
| **Momentum** | `RSI_14` | 14-day Relative Strength Index (`> 70` overbought, `< 30` oversold) |
| **Momentum** | `MACD` | `EMA_12(Close) - EMA_26(Close)` |
| **Momentum** | `MACD_Hist` | `MACD - EMA_9(MACD)` (momentum acceleration/deceleration) |
| **Bollinger Bands** | `BB_PctB` | Price position inside 20-day Bollinger Bands (`0` = lower, `1` = upper) |
| **Bollinger Bands** | `BB_Width` | `(Upper - Lower) / Middle` (band squeeze/expansion indicator) |

---

## 📊 Model Evolution & Final Performance (v4)

To prevent data leakage, all stock rows are sorted **strictly chronologically** by `Date` with **no shuffling**. Algorithms (**Random Forest**, **XGBoost**, and **LightGBM**) were benchmarked using **5-fold `TimeSeriesSplit` cross-validation** and evaluated on a strict **80/20 chronological train/test split**.

### Version Progression
- **v1 (Baseline — 5 stocks, 9 basic features):** `35.8%` accuracy, severe class imbalance (`~1%` Sell recall).
- **v2 (Added `RSI_14` & `MACD`):** Improved momentum context across 5 core US tech stocks.
- **v3 (12 features — added `MACD_Hist`, `BB_PctB`, `BB_Width`, 5 stocks):** Balanced Random Forest v3 beat XGBoost v3 (`37.5%` vs `37.1%` accuracy; XGBoost had only `0.02` Sell recall).
- **v4 (Production — 25 US stocks, 12 features, Balanced Sell-Boost Random Forest):**
  - **Model:** `RandomForestClassifier` (`max_depth=8`, `min_samples_leaf=15`, `class_weight={0: 1.8, 1: 0.8, 2: 1.1}`)
  - **Decision Rule:** **Argmax** (selected after testing fixed confidence cutoffs `0.34–0.42`, which hid in `Hold` up to `90%` of the time).

### Final Test Set Metrics (v4 — Argmax)
| Metric | Score |
| :--- | :---: |
| **Accuracy** | **38.8%** *(beats ~33.3% random baseline)* |
| **Macro F1** | **0.373** *(up from 0.311 in thresholded runs)* |
| **Sell (0) Recall** | **0.37** *(4x improvement over 0.09 in earlier v4 tests)* |
| **Hold (1) Recall** | **0.48** |
| **Buy (2) Recall** | **0.27** |

### 1-Year Equal-Weight Backtest (25 US Stocks)
- **TradePulse Strategy** *(long on `Buy`, cash on `Hold`/`Sell`)*: **`+3.31%`**
- **Buy & Hold Benchmark**: **`+10.03%`**
- *Takeaway:* Staying in cash during `Sell`/`Hold` signals helps avoid drawdowns, though in a steady bull market it misses part of the upside—an honest, realistic reflection of short-term equity classification.

---

## 🛠️ Tech Stack

- **Data & ML:** Python, `pandas`, `numpy`, `yfinance`, `scikit-learn==1.6.1`, `xgboost`, `lightgbm`, `joblib`
- **Backend & API:** `FastAPI`, `Uvicorn`
- **Frontend & Visualization:** Custom HTML/CSS/JS, `Streamlit`, `Plotly`
- **Deployment:** Render (automated GitHub CI/CD on `main` branch)

---

## 📂 Project Structure

```text
tradepulse-us/
├── api.py                     # FastAPI backend & /predict/{ticker} endpoint
├── app.py                     # Streamlit + Plotly interactive dashboard
├── static/
│   └── index.html             # Custom web UI served by FastAPI
├── tradepulse_model.joblib    # Serialized v4 Random Forest model artifact
├── requirements.txt           # Pinned production dependencies
├── .gitignore
└── README.md