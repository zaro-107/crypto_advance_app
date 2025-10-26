# ==========================================
# LIVE MULTI-CRYPTO LSTM DASHBOARD
# ==========================================

import streamlit as st
import requests
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import plotly.graph_objs as go
from streamlit_autorefresh import st_autorefresh

# ---- AUTO REFRESH EVERY HOUR ----
st_autorefresh(interval=3600000, key="lstm_refresh")  # 1 hour

# ---- PAGE CONFIG ----
st.set_page_config(page_title="LSTM Crypto Dashboard", layout="wide")
st.title("Live Multi-Crypto Dashboard with LSTM Predictions")
st.markdown("Next-day price prediction and trend detection for multiple cryptocurrencies.")

# ---- STEP 1: CRYPTOCURRENCY LIST ----
coins_dict = {
    "Bitcoin (BTC)": "bitcoin",
    "Ethereum (ETH)": "ethereum",
    "Dogecoin (DOGE)": "dogecoin",
    "Solana (SOL)": "solana",
    "Cardano (ADA)": "cardano",
    "Litecoin (LTC)": "litecoin",
    "Binance Coin (BNB)": "binancecoin",
    "Ripple (XRP)": "ripple",
    "Polkadot (DOT)": "polkadot",
    "Avalanche (AVAX)": "avalanche-2"
}

selected_coins = st.multiselect("Select Cryptocurrencies:", list(coins_dict.keys()), default=["Bitcoin (BTC)", "Ethereum (ETH)"])
timeframe = st.selectbox("Select Timeframe (days):", [30, 60, 90, 180, 365], index=2)

# ---- STEP 2: FETCH LIVE DATA ----
@st.cache_data(ttl=3600)
def fetch_coin_data(coin_id, days):
    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
    params = {"vs_currency": "usd", "days": str(days)}
    data = requests.get(url, params=params).json()
    df = pd.DataFrame(data['prices'], columns=['timestamp', 'Price'])
    df['Date'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df[['Date', 'Price']]

st.info("Fetching live data for selected coins...")
coin_data_dict = {}
for coin_name in selected_coins:
    coin_id = coins_dict[coin_name]
    coin_data_dict[coin_name] = fetch_coin_data(coin_id, timeframe)
st.success("Data fetched successfully!")

# ---- STEP 3: PREPROCESSING FOR LSTM ----
def prepare_sequences(data, seq_length=14):
    scaler = MinMaxScaler(feature_range=(0,1))
    scaled = scaler.fit_transform(data.reshape(-1,1))
    X, y = [], []
    for i in range(seq_length, len(scaled)):
        X.append(scaled[i-seq_length:i,0])
        y.append(scaled[i,0])
    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1],1))
    return X, y, scaler

# ---- STEP 4: LSTM MODEL ----
def train_lstm(X_train, y_train):
    model = Sequential()
    model.add(LSTM(50, return_sequences=False, input_shape=(X_train.shape[1],1)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X_train, y_train, epochs=20, batch_size=8, verbose=0)
    return model

# ---- STEP 5: PREDICTION & TREND ----
results = []
for coin_name, df in coin_data_dict.items():
    prices = df['Price'].values
    if len(prices) < 20:
        st.warning(f"Not enough data for {coin_name} to train LSTM.")
        continue

    X, y, scaler = prepare_sequences(prices)
    model = train_lstm(X, y)
    last_seq = X[-1].reshape(1, X.shape[1],1)
    pred_scaled = model.predict(last_seq)[0][0]
    pred_price = scaler.inverse_transform([[pred_scaled]])[0][0]

    trend = "UP" if pred_price > prices[-1] else "DOWN"
    signal = "Buy" if trend=="UP" else "Sell"

    results.append({
        "Coin": coin_name,
        "Predicted Price": round(pred_price,2),
        "Current Price": round(prices[-1],2),
        "Predicted Trend": trend,
        "Signal": signal
    })

# ---- STEP 6: DISPLAY RESULTS ----
st.markdown("## Predictions & Signals")
if results:
    results_df = pd.DataFrame(results)
    st.dataframe(results_df)
else:
    st.info("No coins to display predictions.")

# ---- STEP 7: INTERACTIVE PLOTLY CHART ----
st.markdown("## Price Chart")
fig = go.Figure()
for coin_name in selected_coins:
    df = coin_data_dict[coin_name]
    fig.add_trace(go.Scatter(x=df['Date'], y=df['Price'], mode='lines', name=coin_name))
fig.update_layout(title="Cryptocurrency Prices", xaxis_title="Date", yaxis_title="Price (USD)")
st.plotly_chart(fig, use_container_width=True)
