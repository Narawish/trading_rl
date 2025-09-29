"""
Interactive Plotly visualization of executed trades over TEST candles.

Uses TEST split defined in config.py (VALIDATION_RATIO, TEST_RATIO).
Shows:
- Candlestick chart
- Markers for OPEN_LONG/OPEN_SHORT
- Markers for CLOSE_TP / CLOSE_SL / CLOSE_MANUAL
- Shaded SL/TP lines for each trade

Inputs:
- config.CANDLE_DATA_PATH (btc_ohlcv_binance.csv)
- config.TRADES_CSV (trades_test.csv)

Output:
- Opens in a browser window (Plotly interactive chart)
"""

import os
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import config


def _slice_to_test_split(ohlc: pd.DataFrame) -> pd.DataFrame:
    """Restrict to TEST candles using ratios from config.py."""
    n = len(ohlc)
    n_test = int(n * config.TEST_RATIO)
    n_val = int(n * config.VALIDATION_RATIO)
    n_train = n - n_val - n_test
    if n_train < 1 or n_test < 1:
        raise ValueError("Not enough candles for train/val/test split.")
    return ohlc.iloc[n_train + n_val:].copy()


def main():
    # ---------- Load OHLCV ----------
    if not os.path.exists(config.CANDLE_DATA_PATH):
        raise FileNotFoundError(f"Missing candles file: {config.CANDLE_DATA_PATH}")

    ohlc = pd.read_csv(config.CANDLE_DATA_PATH, parse_dates=["timestamp"])
    ohlc = ohlc.sort_values("timestamp").set_index("timestamp")

    # Ensure lowercase → uppercase
    rename_map = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    missing = [c for c in rename_map if c not in ohlc.columns]
    if missing:
        raise ValueError(f"Missing columns in {config.CANDLE_DATA_PATH}: {missing}")
    ohlc = ohlc.rename(columns=rename_map)

    # TEST slice
    test_ohlc = _slice_to_test_split(ohlc)

    # ---------- Load trades ----------
    if not os.path.exists(config.TRADES_CSV):
        raise FileNotFoundError(f"Missing trades file: {config.TRADES_CSV}")

    trades = pd.read_csv(config.TRADES_CSV, parse_dates=["timestamp"]).sort_values("timestamp")
    trades = trades[(trades["timestamp"] >= test_ohlc.index[0]) & (trades["timestamp"] <= test_ohlc.index[-1])]

    # ---------- Build figure ----------
    fig = go.Figure()

    # Candlesticks
    fig.add_trace(go.Candlestick(
        x=test_ohlc.index,
        open=test_ohlc["Open"], high=test_ohlc["High"],
        low=test_ohlc["Low"], close=test_ohlc["Close"],
        name="Candles",
        increasing_line_color="green", decreasing_line_color="red"
    ))

    # Volume bars
    fig.add_trace(go.Bar(
        x=test_ohlc.index, y=test_ohlc["Volume"],
        name="Volume", marker_color="lightgray",
        yaxis="y2", opacity=0.3
    ))

    # Trade markers
    def add_markers(subset, name, symbol, color, size=10):
        if subset.empty: return
        fig.add_trace(go.Scatter(
            x=subset["timestamp"], y=subset["price"],
            mode="markers",
            name=name,
            marker=dict(symbol=symbol, size=size, color=color, line=dict(width=1, color="black"))
        ))

    add_markers(trades[trades["action"] == "OPEN_LONG"], "OPEN_LONG", "triangle-up", "green", size=12)
    add_markers(trades[trades["action"] == "OPEN_SHORT"], "OPEN_SHORT", "triangle-down", "red", size=12)
    add_markers(trades[trades["action"] == "CLOSE_TP"], "CLOSE_TP", "circle", "blue", size=10)
    add_markers(trades[trades["action"] == "CLOSE_SL"], "CLOSE_SL", "x", "orange", size=12)
    add_markers(trades[trades["action"] == "CLOSE_MANUAL"], "CLOSE_MANUAL", "square", "gray", size=10)

    # SL/TP horizontal lines per trade (optional, only for visible trades)
    for _, row in trades.iterrows():
        sl = row.get("sl", np.nan); tp = row.get("tp", np.nan)
        if pd.notna(sl):
            fig.add_trace(go.Scatter(
                x=[row["timestamp"], row["timestamp"] + pd.Timedelta("12H")],
                y=[sl, sl],
                mode="lines", line=dict(dash="dot", color="red"),
                name="SL", showlegend=False
            ))
        if pd.notna(tp):
            fig.add_trace(go.Scatter(
                x=[row["timestamp"], row["timestamp"] + pd.Timedelta("12H")],
                y=[tp, tp],
                mode="lines", line=dict(dash="dot", color="blue"),
                name="TP", showlegend=False
            ))

    # Layout
    fig.update_layout(
        title="BTC/USDT — Executed Trades (Interactive, TEST split)",
        xaxis=dict(title="Time", rangeslider=dict(visible=False)),
        yaxis=dict(title="Price"),
        yaxis2=dict(title="Volume", overlaying="y", side="right", showgrid=False),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    fig.show()


if __name__ == "__main__":
    main()
