"""Tabular Model-Based RL: Dyna-Q and Dyna-Q+ (Sutton & Barto Planning + Direct RL)."""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np

from rl_arena.core.base_agent import AgentSpec, BaseAgent
from rl_arena.core.logger import MetricLogger
from rl_arena.visualization.palette import get_style


class DynaQAgent(BaseAgent):
    """Tabular Model-Based Dyna-Q / Dyna-Q+.

    Learns an empirical transition & reward model M(s, a) -> (r, s', done) from real interactions
    and executes `planning_steps` simulated Q-learning updates per real environment step.
    When `plus=True` (Dyna-Q+), adds exploration bonus kappa * sqrt(tau) for stale (s, a) pairs.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        planning_steps: int = 12,
        plus: bool = False,
        kappa: float = 0.002,
        lr: float = 0.15,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_frac: float = 0.65,
    ) -> None:
        st = get_style("dyna_q_plus" if plus else "dyna_q")
        self.spec = AgentSpec(
            id=st.id,
            name=st.name,
            short_name=st.short_name,
            paradigm=st.paradigm,
            model_based=True,
            on_policy=False,
            multi_agent=False,
            color=st.color,
            obs_mode="tabular",
        )
        self.n_states = n_states
        self.n_actions = n_actions
        self.planning_steps = planning_steps
        self.plus = plus
        self.kappa = kappa
        self.lr = lr
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_frac = eps_decay_frac
        self.eps = eps_start

        self.q_table = np.zeros((n_states, n_actions), dtype=np.float64)
        # Empirical model: maps (s, a) -> (reward_ema, next_state, terminated)
        self.model: dict[tuple[int, int], tuple[float, int, bool]] = {}
        self.visited_keys: list[tuple[int, int]] = []
        self.last_visit: dict[tuple[int, int], int] = {}

    def act(self, obs: Any, deterministic: bool = False) -> int:
        s = int(obs)
        if not deterministic and np.random.random() < self.eps:
            return int(np.random.randint(self.n_actions))
        q = self.q_table[s]
        best = np.flatnonzero(q == q.max())
        return int(np.random.choice(best))

    def train(
        self,
        env_fn: Callable[[], gym.Env],
        total_steps: int,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 2000,
        checkpoint_cb: Callable[[int, "DynaQAgent"], None] | None = None,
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
            # 1) Direct RL update
            target = float(reward) + (0.0 if terminated else self.gamma * float(self.q_table[ns].max()))
            self.q_table[s, action] += self.lr * (target - self.q_table[s, action])

            # 2) Model learning (EMA reward handles stochastic environments smoothly)
            key = (s, action)
            if key not in self.model:
                self.visited_keys.append(key)
                self.model[key] = (float(reward), ns, bool(terminated))
            else:
                prev_r, _, _ = self.model[key]
                self.model[key] = (0.7 * prev_r + 0.3 * float(reward), ns, bool(terminated))
            self.last_visit[key] = step

            # 3) Planning updates sampled from learned model
            n_keys = len(self.visited_keys)
            if n_keys > 0:
                rand_idxs = np.random.randint(0, n_keys, size=self.planning_steps)
                for ridx in rand_idxs:
                    ps, pa = self.visited_keys[int(ridx)]
                    pr, pns, pterm = self.model[(ps, pa)]
                    if self.plus:
                        tau = step - self.last_visit.get((ps, pa), 0)
                        pr = pr + self.kappa * math.sqrt(max(0, tau))
                    ptarget = pr + (0.0 if pterm else self.gamma * float(self.q_table[pns].max()))
                    self.q_table[ps, pa] += self.lr * (ptarget - self.q_table[ps, pa])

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
                logger.log(
                    step,
                    mean_return=mean_r,
                    win_rate=win_r,
                    epsilon=self.eps,
                    model_states=n_keys,
                )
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
