from __future__ import annotations
import math
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from .config import EnvConfig

class TradingEnv(gym.Env):
    """
    Discrete trading env:
      - Action 0: HOLD (or CLOSE if in a position)
      - Actions 1..N: OPEN Long/Short with (SL, TP) chosen from ATR-multiple grids.

    Observation = flattened [lookback x features].
    """
    metadata = {"render_modes": []}

    def __init__(self, df: pd.DataFrame, cfg: EnvConfig):
        super().__init__()
        self.df = df.copy()
        self.cfg = cfg

        needed = [cfg.open_col, cfg.high_col, cfg.low_col, cfg.close_col, cfg.atr_col]
        for c in needed:
            if c not in self.df.columns:
                raise ValueError(f"Missing col: {c}")

        self.df = self.df.dropna().copy()
        self.feature_cols = list(self.df.columns)
        self.n_features = len(self.feature_cols)

        # Actions
        self.n_side = 2
        self.n_sl = len(cfg.sl_grid)
        self.n_tp = len(cfg.tp_grid)
        self.n_combo = self.n_side * self.n_sl * self.n_tp
        self.action_space = spaces.Discrete(1 + self.n_combo)

        # Observations
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(cfg.lookback * self.n_features,), dtype=np.float32
        )

        self.start_idx = cfg.lookback
        self.end_idx = len(self.df) - 1
        if cfg.max_episode_steps is not None:
            self.end_idx = min(self.end_idx, self.start_idx + cfg.max_episode_steps)

        self._reset_state()

    # ----- state helpers -----

    def _reset_state(self):
        self.t = self.start_idx
        self.position = 0
        self.entry_price = np.nan
        self.current_sl = np.nan
        self.current_tp = np.nan
        self.equity = self.cfg.initial_cash
        self.realized_pnl = 0.0
        self.trades: List[Dict] = []

    def _obs(self) -> np.ndarray:
        window = self.df.iloc[self.t - self.cfg.lookback: self.t]
        return window[self.feature_cols].values.astype(np.float32).flatten()

    def _decode(self, a: int):
        if a == 0:
            return ("HOLD_OR_CLOSE", None, None)
        a -= 1
        side_idx = a // (self.n_sl * self.n_tp)
        rem = a % (self.n_sl * self.n_tp)
        sl_idx = rem // self.n_tp
        tp_idx = rem % self.n_tp
        side = "LONG" if side_idx == 0 else "SHORT"
        return (side, self.cfg.sl_grid[sl_idx], self.cfg.tp_grid[tp_idx])

    # ----- execution -----

    def _open(self, side: str, sl_mult: float, tp_mult: float):
        o = float(self.df.iloc[self.t][self.cfg.open_col])
        atr = max(float(self.df.iloc[self.t][self.cfg.atr_col]), 1e-9)
        slip = o * self.cfg.slippage
        px = o + slip if side == "LONG" else o - slip
        fee = px * self.cfg.fee_rate
        self.entry_price = (px + fee) if side == "LONG" else (px - fee)
        self.position = 1 if side == "LONG" else -1

        if self.position == 1:
            self.current_sl = self.entry_price - sl_mult * atr
            self.current_tp = self.entry_price + tp_mult * atr
        else:
            self.current_sl = self.entry_price + sl_mult * atr
            self.current_tp = self.entry_price - tp_mult * atr

        self.trades.append({
            "timestamp": self.df.index[self.t],
            "action": f"OPEN_{side}",
            "price": self.entry_price,
            "sl": self.current_sl,
            "tp": self.current_tp
        })

    def _close(self, reason: str) -> float:
        o = float(self.df.iloc[self.t][self.cfg.open_col])
        slip = o * self.cfg.slippage
        px = o - slip if self.position == 1 else o + slip
        fee = px * self.cfg.fee_rate
        exit_px = (px - fee) if self.position == 1 else (px + fee)
        pnl = (exit_px - self.entry_price) * self.position * self.cfg.risk_per_trade
        self.realized_pnl += pnl
        self.equity += pnl
        self.trades.append({
            "timestamp": self.df.index[self.t],
            "action": f"CLOSE_{reason}",
            "price": exit_px,
            "pnl": pnl
        })
        self.position = 0
        self.entry_price = np.nan
        self.current_sl = np.nan
        self.current_tp = np.nan
        return pnl

    def _intrabar_check(self):
        if self.position == 0:
            return None
        high = float(self.df.iloc[self.t][self.cfg.high_col])
        low  = float(self.df.iloc[self.t][self.cfg.low_col])
        if self.position == 1:
            if low <= self.current_sl:
                exec_px = self.current_sl
                fee = exec_px * self.cfg.fee_rate
                pnl = (exec_px - fee - self.entry_price) * self.position * self.cfg.risk_per_trade
                self.realized_pnl += pnl; self.equity += pnl
                self.trades.append({"timestamp": self.df.index[self.t],"action": "CLOSE_SL","price": exec_px - fee,"pnl": pnl})
                self.position = 0; self.entry_price = np.nan; self.current_sl = np.nan; self.current_tp = np.nan
                return pnl
            if high >= self.current_tp:
                exec_px = self.current_tp
                fee = exec_px * self.cfg.fee_rate
                pnl = (exec_px - fee - self.entry_price) * self.position * self.cfg.risk_per_trade
                self.realized_pnl += pnl; self.equity += pnl
                self.trades.append({"timestamp": self.df.index[self.t],"action": "CLOSE_TP","price": exec_px - fee,"pnl": pnl})
                self.position = 0; self.entry_price = np.nan; self.current_sl = np.nan; self.current_tp = np.nan
                return pnl
        else:
            if high >= self.current_sl:
                exec_px = self.current_sl
                fee = exec_px * self.cfg.fee_rate
                pnl = (exec_px + fee - self.entry_price) * self.position * self.cfg.risk_per_trade
                self.realized_pnl += pnl; self.equity += pnl
                self.trades.append({"timestamp": self.df.index[self.t],"action": "CLOSE_SL","price": exec_px + fee,"pnl": pnl})
                self.position = 0; self.entry_price = np.nan; self.current_sl = np.nan; self.current_tp = np.nan
                return pnl
            if low <= self.current_tp:
                exec_px = self.current_tp
                fee = exec_px * self.cfg.fee_rate
                pnl = (exec_px + fee - self.entry_price) * self.position * self.cfg.risk_per_trade
                self.realized_pnl += pnl; self.equity += pnl
                self.trades.append({"timestamp": self.df.index[self.t],"action": "CLOSE_TP","price": exec_px + fee,"pnl": pnl})
                self.position = 0; self.entry_price = np.nan; self.current_sl = np.nan; self.current_tp = np.nan
                return pnl
        return None

    # ----- Gym API -----

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._reset_state()
        return self._obs(), {}

    def step(self, action: int):
        reward = 0.0
        info = {}

        # 1) Intrabar resolution
        intrabar_pnl = self._intrabar_check()
        if intrabar_pnl is not None and self.cfg.reward_on_close_only:
            reward += intrabar_pnl

        # 2) Decode & execute user action
        side, sl_mult, tp_mult = self._decode(action)

        if self.position != 0 and side == "HOLD_OR_CLOSE":
            pnl = self._close("MANUAL")
            if self.cfg.reward_on_close_only:
                reward += pnl

        if self.position == 0 and side != "HOLD_OR_CLOSE":
            self._open(side, sl_mult, tp_mult)

        # 3) Advance
        self.t += 1
        terminated = self.t >= self.end_idx
        truncated = False

        obs = self._obs() if not terminated else np.zeros_like(self.observation_space.sample())
        info.update({"equity": self.equity, "realized_pnl": self.realized_pnl, "position": self.position})
        return obs, float(reward), terminated, truncated, info
