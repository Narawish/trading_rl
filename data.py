from binance.client import Client
import pandas as pd
import config

def get_data():
    # Initialize Binance client (public data, no API keys needed)
    client = Client()

    # Parameters
    symbol = "BTCUSDT"
    interval = Client.KLINE_INTERVAL_1HOUR   # 1-hour candlesticks
    start = config.START_DATE
    end = config.END_DATE

    # Fetch historical OHLCV
    klines = client.get_historical_klines(symbol, interval, start, end)

    # Create DataFrame
    df = pd.DataFrame(klines, columns=[
        "timestamp", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "number_of_trades",
        "taker_buy_base", "taker_buy_quote", "ignore"
    ])

    # Keep only relevant columns
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]

    # Convert timestamp and numeric values
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df[["open", "high", "low", "close", "volume"]] = df[["open", "high", "low", "close", "volume"]].astype(float)

    # Set timestamp as index (required by mplfinance)
    df.set_index("timestamp", inplace=True)

    # # Save to CSV
    df.to_csv(config.CANDLE_DATA_PATH)

    return df



