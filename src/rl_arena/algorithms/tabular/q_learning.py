"""Tabular Q-Learning (off-policy TD(0)) and Tile-Coded Linear Q-Learning for continuous obs."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np

from rl_arena.core.base_agent import AgentSpec, BaseAgent
from rl_arena.core.logger import MetricLogger
from rl_arena.visualization.palette import get_style


class TabularQLearningAgent(BaseAgent):
    """Off-policy TD(0) Q-Learning: Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]."""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        lr: float = 0.15,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_frac: float = 0.7,
        optimistic_init: float = 0.0,
    ) -> None:
        st = get_style("q_learning")
        self.spec = AgentSpec(
            id=st.id,
            name=st.name,
            short_name=st.short_name,
            paradigm=st.paradigm,
            model_based=False,
            on_policy=False,
            multi_agent=False,
            color=st.color,
            obs_mode="tabular",
        )
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_frac = eps_decay_frac
        self.q_table = np.full((n_states, n_actions), optimistic_init, dtype=np.float64)
        self.eps = eps_start

    def act(self, obs: Any, deterministic: bool = False) -> int:
        s = int(obs)
        if not deterministic and np.random.random() < self.eps:
            return int(np.random.randint(self.n_actions))
        q = self.q_table[s]
        # Random tie-breaking among maximal actions
        best = np.flatnonzero(q == q.max())
        return int(np.random.choice(best))

    def train(
        self,
        env_fn: Callable[[], gym.Env],
        total_steps: int,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 2000,
        checkpoint_cb: Callable[[int, "TabularQLearningAgent"], None] | None = None,
    ) -> dict[str, float]:
        env = env_fn()
        obs, _ = env.reset(seed=seed)
        ep_ret = 0.0
        recent_rets: deque[float] = deque(maxlen=50)
        recent_wins: deque[float] = deque(maxlen=50)
        next_log = log_interval
        decay_steps = max(1, int(total_steps * self.eps_decay_frac))

        for step in range(1, total_steps + 1):
            self.eps = max(self.eps_end, self.eps_start - (self.eps_start - self.eps_end) * (step / decay_steps))
            action = self.act(obs, deterministic=False)
            next_obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += float(reward)

            s, ns = int(obs), int(next_obs)
            target = float(reward) + (0.0 if terminated else self.gamma * float(self.q_table[ns].max()))
            self.q_table[s, action] += self.lr * (target - self.q_table[s, action])

            obs = next_obs
            if terminated or truncated:
                recent_rets.append(ep_ret)
                recent_wins.append(1.0 if info.get("won", False) else 0.0)
                ep_ret = 0.0
                obs, _ = env.reset()

            if checkpoint_cb is not None:
                checkpoint_cb(step, self)

            if logger is not None and (step >= next_log or step == total_steps):
                mean_r = float(np.mean(recent_rets)) if recent_rets else ep_ret
                win_r = float(np.mean(recent_wins)) if recent_wins else 0.0
                logger.log(step, mean_return=mean_r, win_rate=win_r, epsilon=self.eps)
                next_log += log_interval

        return {
            "final_mean_return": float(np.mean(recent_rets)) if recent_rets else 0.0,
            "final_win_rate": float(np.mean(recent_wins)) if recent_wins else 0.0,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            np.savez_compressed(f, q_table=self.q_table)

    def load(self, path: str | Path) -> None:
        data = np.load(path)
        self.q_table = data["q_table"]


class TileCodedQLearningAgent(BaseAgent):
    """Multi-tiling coarse-coded Linear Q-Learning for continuous observation spaces (e.g. Rocket Lander)."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        n_tilings: int = 8,
        table_size: int = 4096,
        bins_per_dim: int = 6,
        lr: float = 0.12,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_frac: float = 0.7,
    ) -> None:
        st = get_style("tile_q")
        self.spec = AgentSpec(
            id=st.id,
            name=st.name,
            short_name=st.short_name,
            paradigm=st.paradigm,
            model_based=False,
            on_policy=False,
            multi_agent=False,
            color=st.color,
            obs_mode="vector",
        )
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.n_tilings = n_tilings
        self.table_size = table_size
        self.bins_per_dim = bins_per_dim
        self.lr = lr / n_tilings
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_frac = eps_decay_frac
        self.eps = eps_start

        rng = np.random.default_rng(12345)
        # Asymmetric tiling offsets (Sutton & Barto tile coding)
        self.offsets = rng.uniform(0.0, 1.0 / bins_per_dim, size=(n_tilings, obs_dim))
        self.hash_primes = rng.integers(10007, 1000003, size=(n_tilings, obs_dim + 1), dtype=np.int64)
        self.weights = np.zeros((table_size, n_actions), dtype=np.float64)

    def _active_tiles(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(obs, dtype=np.float64), -1.5, 1.5)
        scaled = (x + 1.5) / 3.0  # -> [0, 1]
        coords = np.floor((scaled[None, :] + self.offsets) * self.bins_per_dim).astype(np.int64)
        # Vectorized polynomial hash into [0, table_size)
        h = (coords * self.hash_primes[:, :-1]).sum(axis=1) + self.hash_primes[:, -1]
        return np.mod(np.abs(h), self.table_size)

    def _q_values(self, obs: np.ndarray) -> np.ndarray:
        tiles = self._active_tiles(obs)
        return self.weights[tiles].sum(axis=0)

    def act(self, obs: Any, deterministic: bool = False) -> int:
        if not deterministic and np.random.random() < self.eps:
            return int(np.random.randint(self.n_actions))
        q = self._q_values(np.asarray(obs, dtype=np.float32))
        return int(np.argmax(q))

    def train(
        self,
        env_fn: Callable[[], gym.Env],
        total_steps: int,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 5000,
        checkpoint_cb: Callable[[int, "TileCodedQLearningAgent"], None] | None = None,
    ) -> dict[str, float]:
        env = env_fn()
        obs, _ = env.reset(seed=seed)
        ep_ret = 0.0
        recent_rets: deque[float] = deque(maxlen=50)
        recent_wins: deque[float] = deque(maxlen=50)
        next_log = log_interval
        decay_steps = max(1, int(total_steps * self.eps_decay_frac))

        for step in range(1, total_steps + 1):
            self.eps = max(self.eps_end, self.eps_start - (self.eps_start - self.eps_end) * (step / decay_steps))
            action = self.act(obs, deterministic=False)
            next_obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += float(reward)

            tiles = self._active_tiles(obs)
            q_sa = float(self.weights[tiles, action].sum())
            target = float(reward) + (0.0 if terminated else self.gamma * float(self._q_values(next_obs).max()))
            td_err = np.clip(target - q_sa, -20.0, 20.0)
            self.weights[tiles, action] += self.lr * td_err

            obs = next_obs
            if terminated or truncated:
                recent_rets.append(ep_ret)
                recent_wins.append(1.0 if info.get("won", False) else 0.0)
                ep_ret = 0.0
                obs, _ = env.reset()

            if checkpoint_cb is not None:
                checkpoint_cb(step, self)

            if logger is not None and (step >= next_log or step == total_steps):
                mean_r = float(np.mean(recent_rets)) if recent_rets else ep_ret
                win_r = float(np.mean(recent_wins)) if recent_wins else 0.0
                logger.log(step, mean_return=mean_r, win_rate=win_r, epsilon=self.eps)
                next_log += log_interval

        return {
            "final_mean_return": float(np.mean(recent_rets)) if recent_rets else 0.0,
            "final_win_rate": float(np.mean(recent_wins)) if recent_wins else 0.0,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            np.savez_compressed(f, weights=self.weights, offsets=self.offsets, hash_primes=self.hash_primes)

    def load(self, path: str | Path) -> None:
        d = np.load(path)
        self.weights = d["weights"]
        self.offsets = d["offsets"]
        self.hash_primes = d["hash_primes"]
