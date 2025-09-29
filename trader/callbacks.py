from __future__ import annotations
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback

class PatienceCallback(BaseCallback):
    """
    Early stopping wrapper around an EvalCallback.
    Stops when evaluation mean reward hasn't improved for `patience` evaluations.
    """
    def __init__(self, eval_callback: EvalCallback, patience: int = 5, verbose: int = 0):
        super().__init__(verbose)
        self.eval_cb = eval_callback
        self.patience = patience
        self.best_mean = -np.inf
        self.no_improve = 0

    def _on_step(self) -> bool:
        if len(self.eval_cb.evaluations_results) > 0:
            last_mean = float(np.mean(self.eval_cb.evaluations_results[-1]))
            if last_mean > self.best_mean + 1e-9:
                self.best_mean = last_mean
                self.no_improve = 0
            else:
                self.no_improve += 1
                if self.verbose:
                    print(f"[EarlyStop] No improvement {self.no_improve}/{self.patience} "
                          f"(best={self.best_mean:.4f}, last={last_mean:.4f})")
                if self.no_improve >= self.patience:
                    if self.verbose:
                        print("[EarlyStop] Patience exhausted. Stopping training.")
                    return False
        return True
