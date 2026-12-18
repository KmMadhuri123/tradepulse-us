from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import yfinance as yf
import pandas as pd
import numpy as np
import joblib

app = FastAPI(title="TradePulse US API")

artifact = joblib.load("tradepulse_model.joblib")
model = artifact["model"]
feature_cols = artifact["features"]
labels = artifact["labels"]

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_index():
    return FileResponse("static/index.html")

def fetch_and_prepare(ticker_symbol: str):
    stock = yf.download(ticker_symbol, period="6mo", auto_adjust=True, progress=False)
    macro = yf.download(["^VIX", "USDINR=X"], period="6mo", auto_adjust=True, progress=False)["Close"]

    if stock.empty:
        return None

    if isinstance(stock.columns, pd.MultiIndex):
        stock.columns = stock.columns.get_level_values(0)

    df = stock.copy()
    df = df.join(macro, how="left")
    df[["^VIX", "USDINR=X"]] = df[["^VIX", "USDINR=X"]].ffill()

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
    pred_class = int(model.predict(X_live)[0])
    probs = model.predict_proba(X_live)[0]

    return {
        "ticker": ticker,
        "signal": labels[pred_class],
        "close_usd": round(float(latest_row["Close"].values[0]), 2),
        "usdinr": round(float(latest_row["USDINR=X"].values[0]), 2),
        "vix": round(float(latest_row["^VIX"].values[0]), 2),
        "probabilities": {
            "Sell": round(float(probs[0]) * 100, 1),
            "Hold": round(float(probs[1]) * 100, 1),
            "Buy": round(float(probs[2]) * 100, 1),
        },
        "features": {col: round(float(X_live[col].values[0]), 4) for col in feature_cols},
    }