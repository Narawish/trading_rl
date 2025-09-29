from __future__ import annotations
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback
from sb3_contrib import RecurrentPPO

from trader import (
    EnvConfig,
    load_dataset,
    time_splits,
    build_features,
    TradingEnv,
    PatienceCallback,
    evaluate_recurrent,
)

from indicators import generate_indicators  # for data preprocessing
import config  # top-level config.py

def make_env(df, cfg):
    def _init():
        return TradingEnv(df, cfg)
    return _init

def main():
    # --- Config ---
    cfg = EnvConfig(**config.ENV_CONFIG)

    # --- Data ---
    df = generate_indicators()
    df = build_features(df, cfg.atr_col, cfg.high_col, cfg.low_col, cfg.close_col)
    train_df, val_df, test_df = time_splits(df, val_ratio=config.VALIDATION_RATIO, test_ratio=config.TEST_RATIO)
    print(f"Bars -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    # --- Envs ---
    train_env = DummyVecEnv([make_env(train_df, cfg)])
    val_env   = DummyVecEnv([make_env(val_df, cfg)])

    # --- Model ---
    model = RecurrentPPO(
        policy="MlpLstmPolicy",
        env=train_env,
        verbose=1,
        n_steps=512,
        batch_size=512,
        learning_rate=1e-4,
        gae_lambda=0.95,
        gamma=0.99,
        ent_coef=0.0,
        clip_range=0.2,
        n_epochs=config.N_EPOCHS
    )

    # --- Eval + Early stopping ---
    eval_cb = EvalCallback(
        val_env,
        best_model_save_path=config.OUTPUT_DIR,
        log_path=config.OUTPUT_DIR,
        eval_freq=10_000,
        n_eval_episodes=1,
        deterministic=True,
        render=False
    )
    early_cb = PatienceCallback(eval_cb, patience=config.PATIENCE, verbose=1)

    # --- Train ---
    model.learn(total_timesteps=config.TOTAL_TIMESTEPS, callback=[eval_cb, early_cb])

    # --- Evaluate best on TEST ---
    best_model = RecurrentPPO.load(config.BEST_MODEL_PATH)
    test_env = TradingEnv(test_df, cfg)
    trades_test = evaluate_recurrent(best_model, test_env, deterministic=True)

    if trades_test.empty:
        print("No trades executed on test set.")
    else:
        trades_test.to_csv(config.TRADES_CSV, index=False)
        print(f"Saved {config.TRADES_CSV}")
        print(trades_test.tail())

if __name__ == "__main__":
    main()
