"""Dreamer-lite: Learned Latent World Model + Actor-Critic Trained via Imagined Latent Rollouts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_arena.core.base_agent import AgentSpec, BaseAgent
from rl_arena.core.buffers import ReplayBuffer
from rl_arena.core.logger import MetricLogger
from rl_arena.core.networks import ActorCriticNet, LatentWorldModel
from rl_arena.core.seeding import get_device
from rl_arena.training.vec_env import SyncVecEnv
from rl_arena.visualization.palette import get_style


class DreamerLiteAgent(BaseAgent):
    """Deep Model-Based RL combining a compact Latent World Model with imagined lambda-returns.

    Architecture:
      1. World Model (learned off-policy from replay):
         z_t = enc(s_t), z_{t+1} = z_t + dyn(z_t, a_t), r_t = rew(z_t, a_t),
         c_t = cont(z_t, a_t), s_hat_t = dec(z_t).
      2. Actor-Critic in Latent Space (trained on batched imagined rollouts of horizon H=6):
         Computes lambda-returns along imagined trajectories and updates actor + value critic.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        continuous: bool = False,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        imagination_horizon: int = 6,
        lr_wm: float = 1e-3,
        lr_ac: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        ent_coef: float = 0.015,
        buffer_size: int = 80_000,
        batch_size: int = 128,
        learning_starts: int = 1200,
        train_every: int = 32,
        device: torch.device | None = None,
    ) -> None:
        st = get_style("dreamer_lite")
        self.spec = AgentSpec(
            id=st.id,
            name=st.name,
            short_name=st.short_name,
            paradigm=st.paradigm,
            model_based=True,
            on_policy=False,
            multi_agent=False,
            color=st.color,
        )
        self.device = device or get_device()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.continuous = continuous
        self.latent_dim = latent_dim
        self.imagination_horizon = imagination_horizon
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.ent_coef = ent_coef
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.train_every = train_every

        self.wm = LatentWorldModel(obs_dim, act_dim, latent_dim=latent_dim, hidden_dim=hidden_dim).to(self.device)
        self.ac = ActorCriticNet(latent_dim, act_dim, continuous=continuous, hidden_dims=(hidden_dim, hidden_dim)).to(self.device)

        self.wm_opt = torch.optim.Adam(self.wm.parameters(), lr=lr_wm)
        self.ac_opt = torch.optim.Adam(self.ac.parameters(), lr=lr_ac)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, act_dim=act_dim, continuous=continuous)

    def _act_to_vec(self, act: torch.Tensor) -> torch.Tensor:
        if self.continuous:
            return act
        return F.one_hot(act.long(), num_classes=self.act_dim).float()

    @torch.no_grad()
    def act(self, obs: Any, deterministic: bool = False) -> Any:
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device).unsqueeze(0)
        z = self.wm.encode(o)
        a, _, _, _ = self.ac.get_action_and_value(z, deterministic=deterministic)
        if self.continuous:
            return np.clip(a.squeeze(0).cpu().numpy(), -1.0, 1.0)
        return int(a.item())

    @torch.no_grad()
    def act_batch(self, obs_batch: np.ndarray, deterministic: bool = False) -> np.ndarray:
        o = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        z = self.wm.encode(o)
        a, _, _, _ = self.ac.get_action_and_value(z, deterministic=deterministic)
        if self.continuous:
            return np.clip(a.cpu().numpy(), -1.0, 1.0)
        return a.cpu().numpy()

    def _update_world_model(self) -> float:
        b = self.buffer.sample(self.batch_size, self.device)
        z = self.wm.encode(b["obs"])
        with torch.no_grad():
            z_next_target = self.wm.encode(b["next_obs"])

        act_vec = self._act_to_vec(b["actions"])
        z_next_pred, r_pred, cont_logit = self.wm.step_latent(z, act_vec)
        obs_recon = self.wm.decoder(z)

        recon_loss = F.mse_loss(obs_recon, b["obs"])
        dyn_loss = F.mse_loss(z_next_pred, z_next_target)
        rew_loss = F.smooth_l1_loss(r_pred, b["rewards"])
        cont_target = 1.0 - b["dones"]
        cont_loss = F.binary_cross_entropy_with_logits(cont_logit, cont_target)

        loss = recon_loss + 2.0 * dyn_loss + 2.0 * rew_loss + cont_loss
        self.wm_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.wm.parameters(), 10.0)
        self.wm_opt.step()
        return float(loss.item())

    def _update_actor_critic_in_imagination(self) -> tuple[float, float]:
        b = self.buffer.sample(self.batch_size, self.device)
        H = self.imagination_horizon

        # 1) Roll out imagined trajectories inside the frozen world model
        for p in self.wm.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            z = self.wm.encode(b["obs"])

        zs: list[torch.Tensor] = []
        acts: list[torch.Tensor] = []
        lps: list[torch.Tensor] = []
        ents: list[torch.Tensor] = []
        vals: list[torch.Tensor] = []
        rews: list[torch.Tensor] = []
        conts: list[torch.Tensor] = []

        for _ in range(H):
            zs.append(z)
            act, lp, ent, v = self.ac.get_action_and_value(z)
            assert isinstance(v, torch.Tensor)
            act_in = torch.clamp(act, -1.0, 1.0) if self.continuous else act
            act_vec = self._act_to_vec(act_in.detach())
            with torch.no_grad():
                z_next, r_hat, c_logit = self.wm.step_latent(z, act_vec)
                c_prob = torch.sigmoid(c_logit)
            acts.append(act)
            lps.append(lp)
            ents.append(ent)
            vals.append(v)
            rews.append(r_hat)
            conts.append(c_prob)
            z = z_next

        with torch.no_grad():
            last_v = self.ac.get_value(z)
            assert isinstance(last_v, torch.Tensor)
            # Compute imagined lambda-returns
            lam_returns: list[torch.Tensor] = [torch.zeros_like(last_v) for _ in range(H)]
            next_ret = last_v
            for t in reversed(range(H)):
                next_v = last_v if t == H - 1 else vals[t + 1].detach()
                disc = self.gamma * conts[t]
                next_ret = rews[t] + disc * ((1.0 - self.gae_lambda) * next_v + self.gae_lambda * next_ret)
                lam_returns[t] = next_ret

        for p in self.wm.parameters():
            p.requires_grad_(True)

        # Stack [H, B]
        lp_stack = torch.stack(lps)
        ent_stack = torch.stack(ents)
        val_stack = torch.stack(vals)
        ret_stack = torch.stack(lam_returns)

        adv = (ret_stack - val_stack.detach())
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Also anchor value function on real replay transitions for stability
        with torch.no_grad():
            z_real = self.wm.encode(b["obs"])
            z_real_next = self.wm.encode(b["next_obs"])
            v_real_next = self.ac.get_value(z_real_next)
            assert isinstance(v_real_next, torch.Tensor)
            real_target = b["rewards"] + self.gamma * (1.0 - b["dones"]) * v_real_next
        v_real = self.ac.get_value(z_real)
        assert isinstance(v_real, torch.Tensor)

        pg_loss = -(lp_stack * adv).mean()
        v_loss = 0.5 * F.smooth_l1_loss(val_stack, ret_stack) + 0.5 * F.smooth_l1_loss(v_real, real_target)
        loss = pg_loss + 0.5 * v_loss - self.ent_coef * ent_stack.mean()

        self.ac_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.ac.parameters(), 1.0)
        self.ac_opt.step()
        return float(pg_loss.item()), float(v_loss.item())

    def train(
        self,
        env_fn: Callable[[], gym.Env],
        total_steps: int,
        num_envs: int = 8,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 5000,
        checkpoint_cb: Callable[[int, "DreamerLiteAgent"], None] | None = None,
    ) -> dict[str, float]:
        vec = SyncVecEnv([env_fn for _ in range(num_envs)])
        obs = vec.reset(seed=seed)
        step = 0
        next_log = log_interval
        wm_loss, ac_loss = 0.0, 0.0

        while step < total_steps:
            if step < self.learning_starts:
                if self.continuous:
                    actions = np.random.uniform(-1.0, 1.0, size=(num_envs, self.act_dim)).astype(np.float32)
                else:
                    actions = np.random.randint(0, self.act_dim, size=(num_envs,))
            else:
                actions = self.act_batch(obs, deterministic=False)

            next_obs, rewards, terms, truncs, infos = vec.step(actions)
            for i in range(num_envs):
                real_next = infos[i].get("terminal_obs", next_obs[i])
                self.buffer.add(obs[i], actions[i], float(rewards[i]), real_next, bool(terms[i]))

            obs = next_obs
            step += num_envs

            if len(self.buffer) >= max(self.learning_starts, self.batch_size) and step % self.train_every < num_envs:
                for _ in range(4):
                    wm_loss = self._update_world_model()
                for _ in range(3):
                    ac_loss, _ = self._update_actor_critic_in_imagination()

            if checkpoint_cb is not None:
                checkpoint_cb(step, self)

            if logger is not None and (step >= next_log or step >= total_steps):
                mean_r = float(np.mean(vec.recent_returns)) if vec.recent_returns else 0.0
                win_r = float(np.mean(vec.recent_wins)) if vec.recent_wins else 0.0
                logger.log(step, mean_return=mean_r, win_rate=win_r, wm_loss=wm_loss, ac_loss=ac_loss)
                next_log += log_interval

        return {
            "final_mean_return": float(np.mean(vec.recent_returns)) if vec.recent_returns else 0.0,
            "final_win_rate": float(np.mean(vec.recent_wins)) if vec.recent_wins else 0.0,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"wm": self.wm.state_dict(), "ac": self.ac.state_dict()}, path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.wm.load_state_dict(ckpt["wm"])
        self.ac.load_state_dict(ckpt["ac"])
