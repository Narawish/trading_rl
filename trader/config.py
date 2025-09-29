from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

@dataclass
class EnvConfig:
    lookback: int = 48
    fee_rate: float = 0.0004
    slippage: float = 0.0005
    initial_cash: float = 10_000.0
    risk_per_trade: float = 1.0
    atr_col: str = "ATR_14"
    open_col: str = "open"
    high_col: str = "high"
    low_col: str = "low"
    close_col: str = "close"
    sl_grid: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
    tp_grid: Tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)
    reward_on_close_only: bool = True
    max_episode_steps: Optional[int] = None
