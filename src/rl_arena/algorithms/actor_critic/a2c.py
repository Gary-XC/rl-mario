"""Synchronous Advantage Actor-Critic (A2C) with multi-env n-step GAE bootstrapping."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_arena.core.base_agent import AgentSpec, BaseAgent
from rl_arena.core.buffers import RolloutBuffer
from rl_arena.core.logger import MetricLogger
from rl_arena.core.networks import ActorCriticNet
from rl_arena.core.seeding import get_device
from rl_arena.training.vec_env import SyncVecEnv
from rl_arena.visualization.palette import get_style


class A2CAgent(BaseAgent):
    """On-policy synchronous Advantage Actor-Critic (single gradient step per short n-step rollout)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        continuous: bool = False,
        hidden_dims: tuple[int, ...] = (128, 128),
        lr: float = 7e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        n_steps: int = 16,
        ent_coef: float = 0.015,
        vf_coef: float = 0.5,
        device: torch.device | None = None,
    ) -> None:
        st = get_style("a2c")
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
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.n_steps = n_steps
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef

        self.net = ActorCriticNet(obs_dim, act_dim, continuous=continuous, hidden_dims=hidden_dims).to(self.device)
        self.optimizer = torch.optim.RMSprop(self.net.parameters(), lr=lr, alpha=0.99, eps=1e-5)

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
        num_envs: int = 16,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 5000,
        checkpoint_cb: Callable[[int, "A2CAgent"], None] | None = None,
    ) -> dict[str, float]:
        vec = SyncVecEnv([env_fn for _ in range(num_envs)])
        obs = vec.reset(seed=seed)
        buf = RolloutBuffer(self.n_steps, num_envs, self.obs_dim, self.act_dim, continuous=self.continuous)
        dones = np.zeros(num_envs, dtype=np.float32)
        step = 0
        next_log = log_interval

        while step < total_steps:
            buf.reset()
            for _ in range(self.n_steps):
                o_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    act_t, lp_t, _, v_t = self.net.get_action_and_value(o_t)
                assert isinstance(v_t, torch.Tensor)
                act_np = act_t.cpu().numpy()
                env_act = np.clip(act_np, -1.0, 1.0) if self.continuous else act_np
                next_obs, rews, terms, truncs, _ = vec.step(env_act)
                buf.add(obs, act_np, lp_t.cpu().numpy(), rews, dones, v_t.cpu().numpy())
                obs = next_obs
                dones = (terms | truncs).astype(np.float32)
                step += num_envs
                if checkpoint_cb is not None:
                    checkpoint_cb(step, self)

            with torch.no_grad():
                last_v = self.net.get_value(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
            assert isinstance(last_v, torch.Tensor)
            buf.compute_gae(last_v.cpu().numpy(), dones, gamma=self.gamma, gae_lambda=self.gae_lambda)
            data = buf.get_flat(self.device)

            _, new_lp, entropy, values = self.net.get_action_and_value(data["obs"], action=data["actions"])
            assert isinstance(values, torch.Tensor)
            adv = (data["advantages"] - data["advantages"].mean()) / (data["advantages"].std() + 1e-8)
            pg_loss = -(new_lp * adv).mean()
            v_loss = F.mse_loss(values, data["returns"])
            ent_loss = entropy.mean()
            loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * ent_loss

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.optimizer.step()

            if logger is not None and (step >= next_log or step >= total_steps):
                mean_r = float(np.mean(vec.recent_returns)) if vec.recent_returns else 0.0
                win_r = float(np.mean(vec.recent_wins)) if vec.recent_wins else 0.0
                logger.log(step, mean_return=mean_r, win_rate=win_r, v_loss=float(v_loss.item()), entropy=float(ent_loss.item()))
                next_log += log_interval

        return {
            "final_mean_return": float(np.mean(vec.recent_returns)) if vec.recent_returns else 0.0,
            "final_win_rate": float(np.mean(vec.recent_wins)) if vec.recent_wins else 0.0,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": self.net.state_dict()}, path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(ckpt["net"])
