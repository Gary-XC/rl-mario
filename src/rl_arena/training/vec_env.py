"""Lightweight synchronous vectorized Gymnasium environment with automatic episode metrics."""

from __future__ import annotations

from collections import deque
from typing import Any, Callable

import gymnasium as gym
import numpy as np


class SyncVecEnv:
    """Zero-IPC synchronous vectorized wrapper (ideal for fast pure-NumPy environments)."""

    def __init__(self, env_fns: list[Callable[[], gym.Env]]) -> None:
        self.envs = [fn() for fn in env_fns]
        self.num_envs = len(self.envs)
        self.single_observation_space = self.envs[0].observation_space
        self.single_action_space = self.envs[0].action_space
        self.ep_returns = np.zeros(self.num_envs, dtype=np.float64)
        self.ep_lengths = np.zeros(self.num_envs, dtype=np.int64)
        self.recent_returns: deque[float] = deque(maxlen=50)
        self.recent_wins: deque[float] = deque(maxlen=50)
        self.recent_progress: deque[float] = deque(maxlen=50)

    def reset(self, seed: int = 0) -> np.ndarray:
        obs_list = []
        for i, env in enumerate(self.envs):
            o, _ = env.reset(seed=seed + i * 1009)
            obs_list.append(o)
        self.ep_returns[:] = 0.0
        self.ep_lengths[:] = 0
        return np.asarray(obs_list)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        obs_list = []
        rews = np.zeros(self.num_envs, dtype=np.float32)
        terms = np.zeros(self.num_envs, dtype=bool)
        truncs = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []

        for i, (env, act) in enumerate(zip(self.envs, actions)):
            o, r, term, trunc, info = env.step(act)
            rews[i] = float(r)
            terms[i] = bool(term)
            truncs[i] = bool(trunc)
            self.ep_returns[i] += float(r)
            self.ep_lengths[i] += 1
            if term or trunc:
                info["episode_return"] = float(self.ep_returns[i])
                info["episode_length"] = int(self.ep_lengths[i])
                self.recent_returns.append(float(self.ep_returns[i]))
                self.recent_wins.append(1.0 if info.get("won", False) else 0.0)
                if "progress" in info:
                    self.recent_progress.append(float(info["progress"]))
                info["terminal_obs"] = o
                o, _ = env.reset()
                self.ep_returns[i] = 0.0
                self.ep_lengths[i] = 0
            obs_list.append(o)
            infos.append(info)

        return np.asarray(obs_list), rews, terms, truncs, infos
