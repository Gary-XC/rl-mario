"""Proximal Policy Optimization (Schulman et al. 2017) with GAE, Clipping & LR Annealing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from rl_arena.core.base_agent import AgentSpec, BaseAgent
from rl_arena.core.buffers import RolloutBuffer
from rl_arena.core.logger import MetricLogger
from rl_arena.core.networks import ActorCriticNet
from rl_arena.core.seeding import get_device
from rl_arena.training.vec_env import SyncVecEnv
from rl_arena.visualization.palette import get_style


class PPOAgent(BaseAgent):
    """Clipped-Surrogate Proximal Policy Optimization supporting discrete & continuous actions."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        continuous: bool = False,
        hidden_dims: tuple[int, ...] = (128, 128),
        lr: float = 5e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        n_steps: int = 64,
        update_epochs: int = 6,
        minibatch_size: int = 128,
        ent_coef: float = 0.015,
        vf_coef: float = 0.5,
        device: torch.device | None = None,
    ) -> None:
        st = get_style("ppo")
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
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.n_steps = n_steps
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef

        self.net = ActorCriticNet(obs_dim, act_dim, continuous=continuous, hidden_dims=hidden_dims).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)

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
        checkpoint_cb: Callable[[int, "PPOAgent"], None] | None = None,
    ) -> dict[str, float]:
        vec = SyncVecEnv([env_fn for _ in range(num_envs)])
        obs = vec.reset(seed=seed)
        buf = RolloutBuffer(self.n_steps, num_envs, self.obs_dim, self.act_dim, continuous=self.continuous)
        dones = np.zeros(num_envs, dtype=np.float32)
        step = 0
        next_log = log_interval
        total_updates = max(1, total_steps // (self.n_steps * num_envs))
        update_idx = 0

        while step < total_steps:
            update_idx += 1
            frac = max(0.05, 1.0 - (update_idx - 1) / max(total_updates, 1))
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.lr * frac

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

            batch_n = self.n_steps * num_envs
            inds = np.arange(batch_n)
            last_pg, last_vf, last_ent = 0.0, 0.0, 0.0

            for _ in range(self.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_n, self.minibatch_size):
                    mb = inds[start : start + self.minibatch_size]
                    _, new_lp, ent, new_v = self.net.get_action_and_value(data["obs"][mb], action=data["actions"][mb])
                    assert isinstance(new_v, torch.Tensor)
                    ratio = (new_lp - data["log_probs"][mb]).exp()

                    mb_adv = data["advantages"][mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    # Clipped value loss
                    v_old = data["values"][mb]
                    v_clipped = v_old + torch.clamp(new_v - v_old, -self.clip_coef, self.clip_coef)
                    v_loss = 0.5 * torch.max(
                        (new_v - data["returns"][mb]).pow(2),
                        (v_clipped - data["returns"][mb]).pow(2),
                    ).mean()

                    ent_loss = ent.mean()
                    loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * ent_loss

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                    self.optimizer.step()

                    last_pg = float(pg_loss.item())
                    last_vf = float(v_loss.item())
                    last_ent = float(ent_loss.item())

            if logger is not None and (step >= next_log or step >= total_steps):
                mean_r = float(np.mean(vec.recent_returns)) if vec.recent_returns else 0.0
                win_r = float(np.mean(vec.recent_wins)) if vec.recent_wins else 0.0
                logger.log(step, mean_return=mean_r, win_rate=win_r, pg_loss=last_pg, v_loss=last_vf, entropy=last_ent)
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
