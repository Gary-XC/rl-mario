"""On-policy Tabular SARSA and Expected SARSA."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np

from rl_arena.core.base_agent import AgentSpec, BaseAgent
from rl_arena.core.logger import MetricLogger
from rl_arena.visualization.palette import get_style


class TabularSARSAAgent(BaseAgent):
    """On-policy TD(0) SARSA & Expected SARSA.

    Unlike Q-Learning, SARSA backs up the actual behavior policy (including epsilon-exploration),
    producing risk-averse policies near cliffs and hazards.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        expected: bool = False,
        lr: float = 0.15,
        gamma: float = 0.99,
        eps_start: float = 0.5,
        eps_end: float = 0.08,
        eps_decay_frac: float = 0.7,
    ) -> None:
        algo_id = "expected_sarsa" if expected else "sarsa"
        st = get_style(algo_id)
        self.spec = AgentSpec(
            id=st.id,
            name=st.name,
            short_name=st.short_name,
            paradigm=st.paradigm,
            model_based=False,
            on_policy=True,
            multi_agent=False,
            color=st.color,
            obs_mode="tabular",
        )
        self.n_states = n_states
        self.n_actions = n_actions
        self.expected = expected
        self.lr = lr
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_frac = eps_decay_frac
        self.eps = eps_start
        self.q_table = np.zeros((n_states, n_actions), dtype=np.float64)

    def act(self, obs: Any, deterministic: bool = False) -> int:
        s = int(obs)
        if not deterministic and np.random.random() < self.eps:
            return int(np.random.randint(self.n_actions))
        q = self.q_table[s]
        best = np.flatnonzero(q == q.max())
        return int(np.random.choice(best))

    def _expected_next_q(self, ns: int) -> float:
        q = self.q_table[ns]
        probs = np.full(self.n_actions, self.eps / self.n_actions, dtype=np.float64)
        best = np.flatnonzero(q == q.max())
        probs[best] += (1.0 - self.eps) / len(best)
        return float(np.dot(probs, q))

    def train(
        self,
        env_fn: Callable[[], gym.Env],
        total_steps: int,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 2000,
        checkpoint_cb: Callable[[int, "TabularSARSAAgent"], None] | None = None,
    ) -> dict[str, float]:
        env = env_fn()
        obs, _ = env.reset(seed=seed)
        action = self.act(obs, deterministic=False)
        ep_ret = 0.0
        recent_rets: deque[float] = deque(maxlen=50)
        recent_wins: deque[float] = deque(maxlen=50)
        next_log = log_interval
        decay_steps = max(1, int(total_steps * self.eps_decay_frac))

        for step in range(1, total_steps + 1):
            self.eps = max(self.eps_end, self.eps_start - (self.eps_start - self.eps_end) * (step / decay_steps))
            next_obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += float(reward)

            s, ns = int(obs), int(next_obs)
            next_action = self.act(next_obs, deterministic=False)

            if terminated:
                target = float(reward)
            elif self.expected:
                target = float(reward) + self.gamma * self._expected_next_q(ns)
            else:
                target = float(reward) + self.gamma * float(self.q_table[ns, next_action])

            self.q_table[s, action] += self.lr * (target - self.q_table[s, action])

            if terminated or truncated:
                recent_rets.append(ep_ret)
                recent_wins.append(1.0 if info.get("won", False) else 0.0)
                ep_ret = 0.0
                obs, _ = env.reset()
                action = self.act(obs, deterministic=False)
            else:
                obs = next_obs
                action = next_action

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
        self.q_table = np.load(path)["q_table"]
