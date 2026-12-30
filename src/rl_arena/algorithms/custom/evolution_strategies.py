"""Gradient-Free OpenAI Evolution Strategies (Salimans et al. 2017) with Antithetic Sampling."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from rl_arena.core.base_agent import AgentSpec, BaseAgent
from rl_arena.core.logger import MetricLogger
from rl_arena.core.networks import make_mlp
from rl_arena.visualization.palette import get_style


class OpenAIESAgent(BaseAgent):
    """Black-box evolutionary policy search (zero backpropagation, zero discounting sensitivity).

    Evaluates mirrored perturbation pairs (theta + sigma*eps, theta - sigma*eps), applies
    centered rank fitness shaping, and updates policy parameters via Adam.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        continuous: bool = False,
        hidden_dims: tuple[int, ...] = (64, 64),
        pop_size: int = 24,  # must be even (antithetic pairs)
        sigma: float = 0.08,
        lr: float = 0.03,
        weight_decay: float = 0.005,
    ) -> None:
        st = get_style("es")
        self.spec = AgentSpec(
            id=st.id,
            name=st.name,
            short_name=st.short_name,
            paradigm=st.paradigm,
            model_based=False,
            on_policy=True,
            multi_agent=False,
            color=st.color,
        )
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.continuous = continuous
        self.pop_size = pop_size if pop_size % 2 == 0 else pop_size + 1
        self.sigma = sigma
        self.lr = lr
        self.weight_decay = weight_decay

        # Small CPU policy network makes parameter vector flattening & rollout ultra-fast
        self.policy = make_mlp(obs_dim, hidden_dims, act_dim, activation=nn.Tanh, out_std=0.2)
        self.theta = self._get_flat_params()
        self._m = np.zeros_like(self.theta)
        self._v = np.zeros_like(self.theta)
        self._t = 0

    def _get_flat_params(self) -> np.ndarray:
        return np.concatenate([p.detach().cpu().numpy().ravel() for p in self.policy.parameters()]).astype(np.float32)

    def _set_flat_params(self, vec: np.ndarray) -> None:
        offset = 0
        with torch.no_grad():
            for p in self.policy.parameters():
                n = p.numel()
                p.copy_(torch.from_numpy(vec[offset : offset + n].reshape(p.shape)))
                offset += n

    @torch.no_grad()
    def act(self, obs: Any, deterministic: bool = True) -> Any:
        o = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        out = self.policy(o).squeeze(0).numpy()
        if self.continuous:
            return np.clip(np.tanh(out), -1.0, 1.0).astype(np.float32)
        return int(np.argmax(out))

    @staticmethod
    def _centered_ranks(x: np.ndarray) -> np.ndarray:
        ranks = np.empty_like(x)
        ranks[np.argsort(x)] = np.arange(len(x), dtype=np.float32)
        return (ranks / max(len(x) - 1, 1)) - 0.5

    def _eval_candidate(self, env: gym.Env, vec: np.ndarray, seed: int) -> tuple[float, int, bool]:
        self._set_flat_params(vec)
        obs, _ = env.reset(seed=seed)
        total_r = 0.0
        steps = 0
        won = False
        while True:
            act = self.act(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            total_r += float(r)
            steps += 1
            if term or trunc:
                won = bool(info.get("won", False))
                break
        return total_r, steps, won

    def train(
        self,
        env_fn: Callable[[], gym.Env],
        total_steps: int,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 5000,
        checkpoint_cb: Callable[[int, "OpenAIESAgent"], None] | None = None,
    ) -> dict[str, float]:
        env = env_fn()
        rng = np.random.default_rng(seed)
        step = 0
        gen = 0
        next_log = log_interval
        recent_rets: deque[float] = deque(maxlen=30)
        recent_wins: deque[float] = deque(maxlen=30)
        best_ret = -1e9
        best_theta = self.theta.copy()

        while step < total_steps:
            gen += 1
            half = self.pop_size // 2
            eps_half = rng.standard_normal((half, self.theta.size)).astype(np.float32)
            eps = np.concatenate([eps_half, -eps_half], axis=0)
            fitness = np.zeros(self.pop_size, dtype=np.float32)
            eval_seed = int(rng.integers(0, 100_000))

            for i in range(self.pop_size):
                cand = self.theta + self.sigma * eps[i]
                ret, ep_steps, won = self._eval_candidate(env, cand, seed=eval_seed)
                fitness[i] = ret
                step += ep_steps
                recent_rets.append(ret)
                recent_wins.append(1.0 if won else 0.0)
                if ret > best_ret:
                    best_ret = ret
                    best_theta = cand.copy()
                if step >= total_steps:
                    # Only rank completed portion if budget ends mid-generation
                    eps = eps[: i + 1]
                    fitness = fitness[: i + 1]
                    break

            if len(fitness) >= 2:
                shaped = self._centered_ranks(fitness)
                grad = (eps.T @ shaped) / (len(fitness) * self.sigma) - self.weight_decay * self.theta
                # Adam ascent update
                self._t += 1
                self._m = 0.9 * self._m + 0.1 * grad
                self._v = 0.999 * self._v + 0.001 * (grad * grad)
                m_hat = self._m / (1.0 - 0.9 ** self._t)
                v_hat = self._v / (1.0 - 0.999 ** self._t)
                self.theta = self.theta + self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            self._set_flat_params(self.theta)
            if checkpoint_cb is not None:
                checkpoint_cb(step, self)

            if logger is not None and (step >= next_log or step >= total_steps):
                # Evaluate center theta cleanly
                c_ret, _, c_won = self._eval_candidate(env, self.theta, seed=seed)
                logger.log(
                    step,
                    mean_return=float(np.mean(recent_rets)) if recent_rets else c_ret,
                    center_return=c_ret,
                    win_rate=float(np.mean(recent_wins)) if recent_wins else float(c_won),
                    generation=gen,
                )
                next_log += log_interval

        # Retain whichever performs better on deterministic eval: final center or elite best
        c_ret, _, _ = self._eval_candidate(env, self.theta, seed=seed)
        b_ret, _, _ = self._eval_candidate(env, best_theta, seed=seed)
        if b_ret > c_ret:
            self.theta = best_theta
        self._set_flat_params(self.theta)

        return {
            "final_mean_return": float(max(c_ret, b_ret)),
            "final_win_rate": float(np.mean(recent_wins)) if recent_wins else 0.0,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            np.savez_compressed(f, theta=self.theta)

    def load(self, path: str | Path) -> None:
        self.theta = np.load(path)["theta"]
        self._set_flat_params(self.theta)
