"""REINFORCE (Williams 1992) Monte Carlo Policy Gradient with Learned Value Baseline."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_arena.core.base_agent import AgentSpec, BaseAgent
from rl_arena.core.logger import MetricLogger
from rl_arena.core.networks import ActorCriticNet
from rl_arena.core.seeding import get_device
from rl_arena.visualization.palette import get_style


class REINFORCEAgent(BaseAgent):
    """Pure Monte Carlo Policy Gradient with optional learned state-value baseline V(s)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        continuous: bool = False,
        use_baseline: bool = True,
        hidden_dims: tuple[int, ...] = (128, 128),
        lr: float = 1e-3,
        gamma: float = 0.99,
        ent_coef: float = 0.01,
        episodes_per_update: int = 8,
        device: torch.device | None = None,
    ) -> None:
        st = get_style("reinforce")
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
        self.device = device or get_device()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.continuous = continuous
        self.use_baseline = use_baseline
        self.gamma = gamma
        self.ent_coef = ent_coef
        self.episodes_per_update = episodes_per_update

        self.net = ActorCriticNet(obs_dim, act_dim, continuous=continuous, hidden_dims=hidden_dims).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)

    @torch.no_grad()
    def act(self, obs: Any, deterministic: bool = False) -> Any:
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device).unsqueeze(0)
        act, _, _, _ = self.net.get_action_and_value(o, deterministic=deterministic)
        if self.continuous:
            return np.clip(act.squeeze(0).cpu().numpy(), -1.0, 1.0)
        return int(act.item())

    def train(
        self,
        env_fn: Callable[[], gym.Env],
        total_steps: int,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 5000,
        checkpoint_cb: Callable[[int, "REINFORCEAgent"], None] | None = None,
    ) -> dict[str, float]:
        env = env_fn()
        obs, _ = env.reset(seed=seed)
        step = 0
        next_log = log_interval
        recent_rets: deque[float] = deque(maxlen=50)
        recent_wins: deque[float] = deque(maxlen=50)

        batch_obs: list[np.ndarray] = []
        batch_acts: list[Any] = []
        batch_returns: list[float] = []
        ep_count = 0

        while step < total_steps:
            ep_obs: list[np.ndarray] = []
            ep_acts: list[Any] = []
            ep_rews: list[float] = []
            done = False

            while not done and step < total_steps:
                act = self.act(obs, deterministic=False)
                next_obs, r, term, trunc, info = env.step(act)
                ep_obs.append(np.asarray(obs, dtype=np.float32))
                ep_acts.append(act)
                ep_rews.append(float(r))
                obs = next_obs
                step += 1
                done = bool(term or trunc)
                if checkpoint_cb is not None:
                    checkpoint_cb(step, self)

            # Compute discounted Monte Carlo returns G_t
            G = 0.0
            ep_mc = np.zeros(len(ep_rews), dtype=np.float32)
            for t in reversed(range(len(ep_rews))):
                G = ep_rews[t] + self.gamma * G
                ep_mc[t] = G

            batch_obs.extend(ep_obs)
            batch_acts.extend(ep_acts)
            batch_returns.extend(ep_mc.tolist())
            ep_count += 1

            recent_rets.append(float(sum(ep_rews)))
            recent_wins.append(1.0 if info.get("won", False) else 0.0)
            obs, _ = env.reset()

            if ep_count >= self.episodes_per_update or step >= total_steps:
                obs_t = torch.as_tensor(np.asarray(batch_obs), dtype=torch.float32, device=self.device)
                act_t = torch.as_tensor(
                    np.asarray(batch_acts),
                    dtype=torch.float32 if self.continuous else torch.int64,
                    device=self.device,
                )
                ret_t = torch.as_tensor(np.asarray(batch_returns), dtype=torch.float32, device=self.device)

                _, log_probs, entropies, values = self.net.get_action_and_value(obs_t, action=act_t)
                assert isinstance(values, torch.Tensor)
                if self.use_baseline:
                    adv = ret_t - values.detach()
                    v_loss = F.mse_loss(values, ret_t)
                else:
                    adv = ret_t
                    v_loss = torch.tensor(0.0, device=self.device)

                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                pg_loss = -(log_probs * adv).mean()
                loss = pg_loss + 0.5 * v_loss - self.ent_coef * entropies.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.optimizer.step()

                batch_obs.clear()
                batch_acts.clear()
                batch_returns.clear()
                ep_count = 0

                if logger is not None and (step >= next_log or step >= total_steps):
                    logger.log(
                        step,
                        mean_return=float(np.mean(recent_rets)),
                        win_rate=float(np.mean(recent_wins)),
                        pg_loss=float(pg_loss.item()),
                        entropy=float(entropies.mean().item()),
                    )
                    next_log += log_interval

        return {
            "final_mean_return": float(np.mean(recent_rets)) if recent_rets else 0.0,
            "final_win_rate": float(np.mean(recent_wins)) if recent_wins else 0.0,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": self.net.state_dict()}, path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(ckpt["net"])
