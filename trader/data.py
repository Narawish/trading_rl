from __future__ import annotations
import pandas as pd

def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"]).sort_values("timestamp")
    df.set_index("timestamp", inplace=True)
    return df

def time_splits(df: pd.DataFrame, val_ratio: float = 0.15, test_ratio: float = 0.15):
    """Pure time-based split -> Train | Val | Test."""
    n = len(df)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test
    train_df = df.iloc[:n_train].copy()
    val_df   = df.iloc[n_train:n_train + n_val].copy()
    test_df  = df.iloc[n_train + n_val:].copy()
    return train_df, val_df, test_df

def build_features(df: pd.DataFrame, atr_col: str, high_col: str, low_col: str, close_col: str) -> pd.DataFrame:
    """
    Ensure ATR exists and is sensible; if it looks scaled ~0, rebuild a raw ATR(14) fallback.
    """
    if atr_col not in df.columns:
        raise ValueError(f"Missing ATR column: {atr_col}")

    if abs(df[atr_col].astype(float)).mean() < 1e-6:
        # Recompute ATR(14) fallback
        high, low, close = df[high_col], df[low_col], df[close_col]
        prev_close = close.shift(1)
        tr = pd.concat(
            [(high - low).abs(),
             (high - prev_close).abs(),
             (low - prev_close).abs()],
            axis=1
        ).max(axis=1)
        df[atr_col] = tr.rolling(14, min_periods=14).mean().bfill()

    return df.dropna().copy()
