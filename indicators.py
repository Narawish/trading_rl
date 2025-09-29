import pandas as pd
import numpy as np
from data import get_data

# --- Load data ---
# df = pd.read_csv("btc_ohlcv_binance.csv", parse_dates=["timestamp"])
# df = df.sort_values("timestamp").reset_index(drop=True)
# df.set_index("timestamp", inplace=True)
def generate_indicators():
    df = get_data()  # Fetch data using the function from data.py

    # Ensure numeric types
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- Moving Averages ---
    df["MA_7"]   = df["close"].rolling(window=7, min_periods=7).mean()
    df["MA_25"]  = df["close"].rolling(window=25, min_periods=25).mean()
    df["MA_200"] = df["close"].rolling(window=200, min_periods=200).mean()

    # --- ATR (Average True Range, 14) ---
    # True Range = max(high - low, abs(high - prev_close), abs(low - prev_close))
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]).abs(),
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["ATR_14"] = tr.rolling(window=14, min_periods=14).mean()

    # --- MACD (12,26,9) ---
    ema12 = df["close"].ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = df["close"].ewm(span=26, adjust=False, min_periods=26).mean()
    df["MACD_line"]   = ema12 - ema26
    df["MACD_signal"] = df["MACD_line"].ewm(span=9, adjust=False, min_periods=9).mean()
    df["MACD_hist"]   = df["MACD_line"] - df["MACD_signal"]

    # --- RSI (Wilder, 14) ---
    delta = df["close"].diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)

    # Wilder's smoothing (equivalent to EMA with alpha = 1/14)
    roll_up = pd.Series(gain, index=df.index).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    roll_dn = pd.Series(loss, index=df.index).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = roll_up / roll_dn
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # --- Oversold / Overbought Signals (based on RSI crossings) ---
    # States:
    df["RSI_oversold"]   = df["RSI_14"] < 30
    df["RSI_overbought"] = df["RSI_14"] > 70

    # Signals: oversold signal when RSI crosses UP through 30; overbought signal when RSI crosses DOWN through 70
    rsi_prev = df["RSI_14"].shift(1)
    df["Oversold_signal"]  = (rsi_prev < 30) & (df["RSI_14"] >= 30)
    df["Overbought_signal"] = (rsi_prev > 70) & (df["RSI_14"] <= 70)

    # Optional: drop initial NaNs for cleaner export (comment out if you want to keep full length)
    return df.dropna()

# # --- Save results ---
# out_path = "btc_ohlcv_with_indicators.csv"
# df.to_csv(out_path)

