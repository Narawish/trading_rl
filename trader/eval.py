from __future__ import annotations
import pandas as pd
import numpy as np
from sb3_contrib import RecurrentPPO
from .env import TradingEnv

def evaluate_recurrent(model: RecurrentPPO, env: TradingEnv, deterministic: bool = True) -> pd.DataFrame:
    """
    Roll out once on env, maintaining LSTM hidden states + episode_starts flags.
    Returns a DataFrame of env.trades.
    """
    obs, _ = env.reset()
    done = False
    lstm_state = None
    episode_starts = np.array([True], dtype=bool)

    while not done:
        action, lstm_state = model.predict(
            obs,
            state=lstm_state,
            episode_start=episode_starts,
            deterministic=deterministic
        )
        obs, reward, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated
        episode_starts = np.array([done], dtype=bool)

    trades = pd.DataFrame(env.trades)
    if not trades.empty:
        trades["timestamp"] = pd.to_datetime(trades["timestamp"])
        trades = trades.sort_values("timestamp")
    return trades
