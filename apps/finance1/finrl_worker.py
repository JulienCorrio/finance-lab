"""Run a bounded, chronological FinRL/SB3 portfolio experiment.

The worker runs in an optional isolated environment and accepts only cleaned
price arrays from the local Finance 1 API. It never places orders or fetches
user portfolio data.
"""
from __future__ import annotations

import json
import os
import sys
import types
import contextlib
import io
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


class ResearchPortfolioEnv(gym.Env):
    """Small long-only portfolio environment for repeatable local research."""

    metadata = {"render_modes": []}

    def __init__(self, returns: np.ndarray, lookback: int, cost_rate: float):
        super().__init__()
        self.returns = np.asarray(returns, dtype=np.float32)
        self.lookback = int(lookback)
        self.cost_rate = float(cost_rate)
        self.asset_count = self.returns.shape[1]
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.asset_count,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf,
            np.inf,
            shape=(self.lookback * self.asset_count + self.asset_count,),
            dtype=np.float32,
        )
        self.index = self.lookback
        self.weights = np.full(self.asset_count, 1.0 / self.asset_count, dtype=np.float32)

    def _observation(self) -> np.ndarray:
        recent = self.returns[self.index - self.lookback:self.index]
        return np.concatenate([recent.reshape(-1), self.weights]).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.index = self.lookback
        self.weights = np.full(self.asset_count, 1.0 / self.asset_count, dtype=np.float32)
        return self._observation(), {}

    def step(self, action):
        logits = np.asarray(action, dtype=np.float64)
        logits = np.clip(logits, -1.0, 1.0) * 2.0
        proposed = np.exp(logits - np.max(logits))
        proposed /= proposed.sum()
        turnover = float(np.abs(proposed - self.weights).sum())
        daily_return = float(np.dot(self.returns[self.index], proposed) - self.cost_rate * turnover)
        self.weights = proposed.astype(np.float32)
        self.index += 1
        terminated = self.index >= len(self.returns)
        observation = self._observation() if not terminated else np.zeros(self.observation_space.shape, dtype=np.float32)
        reward = float(np.clip(daily_return * 100.0, -20.0, 20.0))
        return observation, reward, terminated, False, {"return": daily_return, "turnover": turnover}


def _weights(action: np.ndarray) -> np.ndarray:
    logits = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0) * 2.0
    result = np.exp(logits - np.max(logits))
    return result / result.sum()


def main() -> int:
    payload = json.load(sys.stdin)
    repository = Path(os.environ["FINRL_REPOSITORY_PATH"]).expanduser().resolve()
    if not (repository / "finrl" / "agents" / "stablebaselines3" / "models.py").is_file():
        raise RuntimeError(f"L'agent FinRL est introuvable dans {repository}.")
    sys.path.insert(0, str(repository))
    # FinRL's top-level __init__ eagerly imports unrelated live-trading and
    # Ray/Alpaca modules. Install a package-path shim so this research worker
    # loads the upstream PPO implementation without those optional side effects.
    finrl_package = types.ModuleType("finrl")
    finrl_package.__path__ = [str(repository / "finrl")]
    finrl_package.__file__ = str(repository / "finrl" / "__init__.py")
    sys.modules["finrl"] = finrl_package

    from finrl.agents.stablebaselines3.models import DRLAgent

    symbols = list(payload["symbols"])
    dates = pd.to_datetime(payload["dates"])
    prices = pd.DataFrame(payload["prices"], index=dates, columns=symbols).astype(float)
    prices = prices.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    returns = prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=np.float32)
    if len(returns) < 180 or returns.shape[1] < 2:
        raise ValueError("FinRL requiert au moins 180 rendements alignés et deux actifs.")

    lookback = min(20, max(5, len(returns) // 20))
    split = int(len(returns) * 0.8)
    train_returns = returns[:split]
    test_returns = returns[split:]
    return_dates = prices.index[1:]
    if len(train_returns) <= lookback + 10 or len(test_returns) < 30:
        raise ValueError("Historique trop court pour séparer l'entraînement du test hors-échantillon.")

    seed = int(payload.get("seed", 42))
    train_env = ResearchPortfolioEnv(
        train_returns,
        lookback=lookback,
        cost_rate=float(payload.get("transaction_cost_bps", 10.0)) / 10_000.0,
    )
    agent = DRLAgent(env=train_env)
    with contextlib.redirect_stdout(io.StringIO()):
        model = agent.get_model(
            model_name="ppo",
            model_kwargs={"n_steps": 128, "batch_size": 64, "learning_rate": 3e-4, "gamma": 0.99},
            seed=seed,
            verbose=0,
        )
        model = agent.train_model(
            model=model,
            tb_log_name="finance1_finrl_research",
            total_timesteps=int(payload.get("timesteps", 2000)),
        )

    # Evaluate only on the chronological holdout. No training data is replayed.
    previous_weights = np.full(len(symbols), 1.0 / len(symbols), dtype=np.float64)
    nav = [1.0]
    equal_weight_nav = [1.0]
    out_returns: list[float] = []
    turnovers: list[float] = []
    for index, observed_return in enumerate(test_returns):
        context_end = split + index
        history = returns[max(0, context_end - lookback):context_end]
        if len(history) < lookback:
            history = np.vstack([np.zeros((lookback - len(history), len(symbols)), dtype=np.float32), history])
        observation = np.concatenate([history.reshape(-1), previous_weights]).astype(np.float32)
        action, _ = model.predict(observation, deterministic=True)
        weights = _weights(action)
        turnover = float(np.abs(weights - previous_weights).sum())
        net_return = float(np.dot(observed_return, weights) - train_env.cost_rate * turnover)
        nav.append(nav[-1] * max(0.0, 1.0 + net_return))
        equal_weight_nav.append(equal_weight_nav[-1] * max(0.0, 1.0 + float(np.mean(observed_return))))
        out_returns.append(net_return)
        turnovers.append(turnover)
        previous_weights = weights

    strategy_returns = np.asarray(out_returns, dtype=np.float64)
    baseline_returns = test_returns.mean(axis=1).astype(np.float64)
    periods = max(1, len(strategy_returns))
    years = periods / 252.0
    strategy_cagr = ((nav[-1] / nav[0]) ** (1.0 / years) - 1.0) * 100.0
    baseline_cagr = ((equal_weight_nav[-1] / equal_weight_nav[0]) ** (1.0 / years) - 1.0) * 100.0
    running_max = np.maximum.accumulate(nav)
    drawdowns = np.asarray(nav) / running_max - 1.0
    volatility = float(np.std(strategy_returns, ddof=1) * np.sqrt(252) * 100.0) if periods > 1 else 0.0
    sharpe = float(np.mean(strategy_returns) / max(1e-8, np.std(strategy_returns, ddof=1)) * np.sqrt(252)) if periods > 1 else 0.0

    stride = max(1, periods // 120)
    chart_indices = list(range(0, len(nav), stride))
    if chart_indices[-1] != len(nav) - 1:
        chart_indices.append(len(nav) - 1)
    chart_dates = [return_dates[split - 1], *return_dates[split:]]
    result = {
        "engine": "FinRL DRLAgent · PPO (Stable-Baselines3)",
        "algorithm": "PPO",
        "symbols": symbols,
        "data_points": int(len(prices)),
        "train_points": int(len(train_returns)),
        "test_points": int(len(test_returns)),
        "train_start": str(return_dates[0].date()),
        "train_end": str(return_dates[split - 1].date()),
        "test_start": str(return_dates[split].date()),
        "test_end": str(return_dates[-1].date()),
        "timesteps": int(model.num_timesteps),
        "timesteps_requested": int(payload.get("timesteps", 2000)),
        "metrics": {
            "test_cagr_pct": round(float(strategy_cagr), 2),
            "equal_weight_cagr_pct": round(float(baseline_cagr), 2),
            "test_volatility_pct": round(volatility, 2),
            "test_sharpe": round(sharpe, 2),
            "test_max_drawdown_pct": round(float(np.min(drawdowns)) * 100.0, 2),
            "average_daily_turnover_pct": round(float(np.mean(turnovers)) * 100.0, 2) if turnovers else 0.0,
        },
        "weights": {symbol: round(float(weight) * 100.0, 2) for symbol, weight in zip(symbols, previous_weights)},
        "chart": {
            "dates": [chart_dates[index].strftime("%Y-%m-%d") for index in chart_indices],
            "strategy_nav": [round(float(nav[index]), 5) for index in chart_indices],
            "equal_weight_nav": [round(float(equal_weight_nav[index]), 5) for index in chart_indices],
        },
    }
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
