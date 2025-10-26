# Live Multi-Crypto Dashboard with LSTM Predictions

This Streamlit app predicts the **next-day price** and **trend** of multiple cryptocurrencies using an **LSTM (Long Short-Term Memory) neural network**.  
It also displays **interactive charts** and trading signals (Buy/Sell) for selected coins.

---

## Features

- Multi-cryptocurrency selection:
  - Bitcoin (BTC), Ethereum (ETH), Dogecoin (DOGE), Solana (SOL), Cardano (ADA), Litecoin (LTC), Binance Coin (BNB), Ripple (XRP), Polkadot (DOT), Avalanche (AVAX)
- Live price data fetched from **CoinGecko API**
- **LSTM model** for next-day price prediction
- Automatic **trend detection** (UP/DOWN)
- Interactive **Plotly price charts**
- Clean and professional Streamlit interface (no emojis/icons)
- Optional hourly refresh for live data

---

## Installation

1. Clone the repository or download the files.
2. Make sure you have **Python 3.8+** installed.
3. Upgrade pip (recommended):

```bash
python -m pip install --upgrade pip
