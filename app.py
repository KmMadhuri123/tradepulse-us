import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

st.set_page_config(page_title="TradePulse US", page_icon="📈", layout="wide")

st.title("📈 TradePulse US")
st.caption("5-Day Buy / Hold / Sell Stock Signal Classifier • US Equities + VIX + USD/INR")

@st.cache_resource
def load_model():
    return joblib.load("tradepulse_model.joblib")

artifact = load_model()
model = artifact["model"]
feature_cols = artifact["features"]
labels = artifact["labels"]

# Sidebar controls
st.sidebar.header("Select a US Stock")
default_tickers = ["AAPL", "NVDA", "MSFT", "AMZN", "TSLA"]
selected_ticker = st.sidebar.selectbox("Popular Tickers", default_tickers)
custom_ticker = st.sidebar.text_input("Or type any US ticker (e.g., GOOGL, META):", "").upper().strip()
ticker = custom_ticker if custom_ticker else selected_ticker
analyze_btn = st.sidebar.button("Get Live Signal", type="primary", use_container_width=True)

def fetch_and_prepare(ticker_symbol):
    stock = yf.download(ticker_symbol, period="6mo", auto_adjust=True, progress=False)
    macro = yf.download(["^VIX", "USDINR=X"], period="6mo", auto_adjust=True, progress=False)["Close"]

    if stock.empty:
        return None, None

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
    return df, df.iloc[-1:]

if analyze_btn or ticker:
    with st.spinner(f"Fetching live market data for {ticker}..."):
        hist_df, latest_row = fetch_and_prepare(ticker)

    if hist_df is None or latest_row.empty:
        st.error(f"Could not find data for ticker '{ticker}'.")
    else:
        X_live = latest_row[feature_cols]
        pred_class = int(model.predict(X_live)[0])
        probs = model.predict_proba(X_live)[0]
        signal = labels[pred_class]
        signal_colors = {"Buy": "🟢 BUY", "Hold": "🟡 HOLD", "Sell": "🔴 SELL"}

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("5-Day Signal", signal_colors[signal])
        col2.metric("Latest Price (USD)", f"${latest_row['Close'].values[0]:.2f}")
        col3.metric("USD/INR Rate", f"₹{latest_row['USDINR=X'].values[0]:.2f}")
        col4.metric("Market Fear (^VIX)", f"{latest_row['^VIX'].values[0]:.2f}")

        st.divider()
        left, right = st.columns([1, 2])

        with left:
            st.subheader("Model Confidence")
            prob_df = pd.DataFrame({
                "Signal": ["Sell", "Hold", "Buy"],
                "Probability": [probs[0], probs[1], probs[2]]
            })
            st.bar_chart(prob_df.set_index("Signal"))
            st.caption(
                f"Sell: {probs[0]*100:.1f}% • Hold: {probs[1]*100:.1f}% • Buy: {probs[2]*100:.1f}%"
            )

        with right:
            st.subheader(f"{ticker} — Recent Price Trend (USD)")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hist_df.index, y=hist_df["Close"], mode="lines", name="Close"))
            fig.add_trace(go.Scatter(x=hist_df.index, y=hist_df["SMA_10"], mode="lines", name="10-Day Avg", line=dict(dash="dot")))
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=320)
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("See the 9 live features fed into the model"):
            st.dataframe(X_live.round(4))

st.info("Educational machine learning project — not financial advice.")