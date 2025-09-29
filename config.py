"""
Top-level project configuration.
Change paths and global environment settings here.
"""

START_DATE = "1 Jan, 2023"
END_DATE = "1 Feb, 2023"

# -------------------------
# Data paths
# -------------------------
RAW_DATA_PATH = "btc_ohlcv_raw.csv"      # raw downloaded data
DATA_PATH = "btc_ohlcv_scaled.csv"   # input dataset
OUTPUT_DIR = "."                     # where to save models and results

# -------------------------
# Plotting paths & options
# -------------------------
# Raw OHLCV (unscaled) used for candlesticks:
CANDLE_DATA_PATH = "btc_ohlcv_binance.csv"   # timestamp, open, high, low, close, volume
PLOT_PATH = f"{OUTPUT_DIR}/trades_overlay.png"
MPF_STYLE = "yahoo"      # any mplfinance style
FIGSCALE = 1.2           # chart scale


TRADES_CSV = f"{OUTPUT_DIR}/trades_test.csv"
BEST_MODEL_PATH = f"{OUTPUT_DIR}/best_model"

# -------------------------
# Training settings
# -------------------------
N_EPOCHS = 50
TOTAL_TIMESTEPS = 300_000
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

# Early stopping
PATIENCE = 5

# -------------------------
# Environment config
# (These are defaults for trader.config.EnvConfig)
# -------------------------
ENV_CONFIG = {
    "lookback": 48,
    "fee_rate": 0.0004,
    "slippage": 0.0005,
    "initial_cash": 10_000.0,
    "risk_per_trade": 1.0,
    "sl_grid": (0.5, 1.0, 1.5, 2.0),
    "tp_grid": (1.0, 2.0, 3.0, 4.0),
    "reward_on_close_only": True,
    "max_episode_steps": None,
}
