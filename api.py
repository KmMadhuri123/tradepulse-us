from datetime import datetime
from zoneinfo import ZoneInfo
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import yfinance as yf
import pandas as pd
import numpy as np
import joblib

app = FastAPI(title="TradePulse US API")

# Load trained model bundle
artifact = joblib.load("tradepulse_model.joblib")
model = artifact["model"]
feature_cols = artifact["features"]
labels = artifact["labels"]
conf_threshold = artifact.get("confidence_threshold")

# Serve static/ folder for index.html
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_index():
    return FileResponse("static/index.html")

def get_conviction(probs: np.ndarray):
    """Classify signal clarity based on the gap between the top 2 probabilities."""
    sorted_p = np.sort(probs)[::-1]
    margin_pct = round(float(sorted_p[0] - sorted_p[1]) * 100, 1)
    if margin_pct < 6:
        return "Low Conviction (Mixed Signal)", f"Probabilities are very close ({margin_pct}% gap) — treat with caution.", margin_pct
    elif margin_pct < 15:
        return "Moderate Conviction", f"Clear lean, with a {margin_pct}% gap over the runner-up.", margin_pct
    else:
        return "High Conviction", f"Strong model agreement ({margin_pct}% gap).", margin_pct

def get_vix_note(vix_val: float):
    """Classify ^VIX into a plain-English Market Fear zone."""
    if vix_val < 15:
        return "Calm", "Market is steady; normal price swings."
    elif vix_val < 20:
        return "Slightly Elevated", "Mild caution in the market."
    elif vix_val < 30:
        return "Nervous", "Investors are uneasy; expect bigger swings."
    else:
        return "High Fear", "Panic territory; prices swinging wildly."

def get_stock_industry(ticker_symbol: str):
    """Fetch company name, sector, and industry from Yahoo Finance."""
    try:
        info = yf.Ticker(ticker_symbol).info
        return {
            "company_name": info.get("shortName") or ticker_symbol,
            "sector": info.get("sector") or "N/A",
            "industry": info.get("industry") or "N/A",
        }
    except Exception:
        return {"company_name": ticker_symbol, "sector": "N/A", "industry": "N/A"}

def fetch_and_prepare(ticker_symbol: str):
    stock = yf.download(ticker_symbol, period="6mo", auto_adjust=True, progress=False)
    macro = yf.download(["^VIX", "USDINR=X"], period="6mo", auto_adjust=True, progress=False)["Close"]

    if stock.empty:
        return None

    if isinstance(stock.columns, pd.MultiIndex):
        stock.columns = stock.columns.get_level_values(0)

    # Drop today's incomplete candle if US market is still open (before 4:00 PM ET)
    now_et = datetime.now(ZoneInfo("America/New_York"))
    if stock.index[-1].date() == now_et.date() and (now_et.hour, now_et.minute) < (16, 0):
        stock = stock.iloc[:-1]

    df = stock.copy()
    df = df.join(macro, how="left")
    df[["^VIX", "USDINR=X"]] = df[["^VIX", "USDINR=X"]].ffill()

    # 12 features matching v4 model training
    df["Return_1d"] = df["Close"].pct_change(1)
    df["Return_5d"] = df["Close"].pct_change(5)
    df["SMA_10"] = df["Close"].rolling(10).mean()
    df["SMA_30"] = df["Close"].rolling(30).mean()
    df["SMA_Ratio"] = df["SMA_10"] / df["SMA_30"]
    df["Volatility_10d"] = df["Return_1d"].rolling(10).std()
    df["Volume_Ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI_14"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    macd_signal = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - macd_signal

    bb_mid = df["Close"].rolling(20).mean()
    bb_std = df["Close"].rolling(20).std()
    bb_upper = bb_mid + (2 * bb_std)
    bb_lower = bb_mid - (2 * bb_std)
    df["BB_PctB"] = (df["Close"] - bb_lower) / (bb_upper - bb_lower)
    df["BB_Width"] = (bb_upper - bb_lower) / bb_mid

    df = df.dropna()
    return df.iloc[-1:] if not df.empty else None

@app.get("/predict/{ticker}")
def predict(ticker: str):
    ticker = ticker.upper().strip()
    latest_row = fetch_and_prepare(ticker)
    if latest_row is None:
        raise HTTPException(status_code=404, detail=f"No data found for ticker '{ticker}'")

    X_live = latest_row[feature_cols]
    probs = model.predict_proba(X_live)[0]

    if conf_threshold is None:
        pred_class = int(np.argmax(probs))
    else:
        pred_class = 2 if probs[2] >= conf_threshold else (0 if probs[0] >= conf_threshold else 1)

    conviction, conviction_note, margin_pct = get_conviction(probs)
    meta = get_stock_industry(ticker)
    vix_val = float(latest_row["^VIX"].values[0])
    vix_label, vix_note = get_vix_note(vix_val)

    return {
        "ticker": ticker,
        "company_name": meta["company_name"],
        "sector": meta["sector"],
        "industry": meta["industry"],
        "signal": labels[pred_class],
        "conviction": conviction,
        "conviction_note": conviction_note,
        "margin_pct": margin_pct,
        "as_of_date": str(latest_row.index[0].date()),
        "latest_price_usd": round(float(latest_row["Close"].values[0]), 2),
        "close_usd": round(float(latest_row["Close"].values[0]), 2),
        "usdinr": round(float(latest_row["USDINR=X"].values[0]), 2),
        "vix": round(vix_val, 2),
        "vix_label": vix_label,
        "vix_note": vix_note,
        "probabilities": {
            "Sell": round(float(probs[0]) * 100, 1),
            "Hold": round(float(probs[1]) * 100, 1),
            "Buy": round(float(probs[2]) * 100, 1),
        },
        "features": {col: round(float(X_live[col].values[0]), 4) for col in feature_cols},
    }