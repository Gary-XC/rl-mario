"""Soft Actor-Critic (Haarnoja et al. 2018 & Christodoulou 2019 Discrete SAC).

Implements BOTH:
  - Continuous SAC: Reparameterized Tanh-Gaussian actor + Twin Q-critics + Auto entropy temperature alpha
  - Discrete SAC: Exact expectation over categorical policy pi(a|s) with zero Monte-Carlo actor variance
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from rl_arena.core.base_agent import AgentSpec, BaseAgent
from rl_arena.core.buffers import ReplayBuffer
from rl_arena.core.logger import MetricLogger
from rl_arena.core.networks import (
    DiscreteActor,
    DiscreteTwinQCritic,
    TanhGaussianActor,
    TwinQCritic,
)
from rl_arena.core.seeding import get_device
from rl_arena.training.vec_env import SyncVecEnv
from rl_arena.visualization.palette import get_style


class SACAgent(BaseAgent):
    """Maximum-Entropy Off-Policy Soft Actor-Critic for both continuous & discrete control."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        continuous: bool = True,
        hidden_dims: tuple[int, ...] = (128, 128),
        lr: float = 4e-4,
        gamma: float = 0.99,
        tau: float | None = None,
        buffer_size: int = 100_000,
        batch_size: int = 128,
        learning_starts: int = 1500,
        train_freq: int = 4,
        device: torch.device | None = None,
    ) -> None:
        st = get_style("sac")
        self.spec = AgentSpec(
            id=st.id,
            name=st.name,
            short_name=st.short_name,
            paradigm=st.paradigm,
            model_based=False,
            on_policy=False,
            multi_agent=False,
            color=st.color,
        )
        self.device = device or get_device()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.continuous = continuous
        self.gamma = gamma
        self.tau = tau if tau is not None else (0.005 if continuous else 0.015)
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.train_freq = train_freq

        if continuous:
            self.actor: nn.Module = TanhGaussianActor(obs_dim, act_dim, hidden_dims).to(self.device)
            self.critic: nn.Module = TwinQCritic(obs_dim, act_dim, hidden_dims).to(self.device)
            self.target_entropy = -float(act_dim)
        else:
            self.actor = DiscreteActor(obs_dim, act_dim, hidden_dims).to(self.device)
            self.critic = DiscreteTwinQCritic(obs_dim, act_dim, hidden_dims).to(self.device)
            self.target_entropy = 0.25 * math.log(act_dim)

        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self.log_alpha = torch.tensor(math.log(0.2), requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, act_dim=act_dim, continuous=continuous)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs: Any, deterministic: bool = False) -> Any:
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device).unsqueeze(0)
        if self.continuous:
            assert isinstance(self.actor, TanhGaussianActor)
            a, _, mean_a = self.actor.sample(o)
            out = mean_a if deterministic else a
            return np.clip(out.squeeze(0).cpu().numpy(), -1.0, 1.0)
        assert isinstance(self.actor, DiscreteActor)
        probs, _ = self.actor(o)
        if deterministic:
            return int(probs.argmax(dim=-1).item())
        return int(Categorical(probs=probs).sample().item())

    @torch.no_grad()
    def act_batch(self, obs_batch: np.ndarray, deterministic: bool = False) -> np.ndarray:
        o = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        if self.continuous:
            assert isinstance(self.actor, TanhGaussianActor)
            a, _, mean_a = self.actor.sample(o)
            out = mean_a if deterministic else a
            return np.clip(out.cpu().numpy(), -1.0, 1.0)
        assert isinstance(self.actor, DiscreteActor)
        probs, _ = self.actor(o)
        if deterministic:
            return probs.argmax(dim=-1).cpu().numpy()
        return Categorical(probs=probs).sample().cpu().numpy()

    def _update_continuous(self) -> tuple[float, float]:
        assert isinstance(self.actor, TanhGaussianActor)
        assert isinstance(self.critic, TwinQCritic)
        assert isinstance(self.target_critic, TwinQCritic)
        b = self.buffer.sample(self.batch_size, self.device)
        obs, act, rew, next_obs, done = b["obs"], b["actions"], b["rewards"].unsqueeze(1), b["next_obs"], b["dones"].unsqueeze(1)

        with torch.no_grad():
            next_act, next_lp, _ = self.actor.sample(next_obs)
            tq1, tq2 = self.target_critic(next_obs, next_act)
            min_tq = torch.min(tq1, tq2) - self.alpha.detach() * next_lp
            target_q = rew + self.gamma * (1.0 - done) * min_tq

        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_opt.step()

        # Actor update
        pi_act, pi_lp, _ = self.actor.sample(obs)
        pq1, pq2 = self.critic(obs, pi_act)
        actor_loss = (self.alpha.detach() * pi_lp - torch.min(pq1, pq2)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()

        # Temperature alpha update
        alpha_loss = -(self.log_alpha * (pi_lp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        self.log_alpha.data.clamp_(-5.0, 1.0)

        for p, tp in zip(self.critic.parameters(), self.target_critic.parameters()):
            tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        return float(critic_loss.item()), float(actor_loss.item())

    def _update_discrete(self) -> tuple[float, float]:
        assert isinstance(self.actor, DiscreteActor)
        assert isinstance(self.critic, DiscreteTwinQCritic)
        assert isinstance(self.target_critic, DiscreteTwinQCritic)
        b = self.buffer.sample(self.batch_size, self.device)
        obs, act, rew, next_obs, done = b["obs"], b["actions"], b["rewards"], b["next_obs"], b["dones"]

        with torch.no_grad():
            next_probs, next_lps = self.actor(next_obs)
            tq1, tq2 = self.target_critic(next_obs)
            min_tq = torch.min(tq1, tq2)
            # Exact discrete soft state-value V(s') = E_{a' ~ pi}[Q(s', a') - alpha log pi(a'|s')]
            next_v = (next_probs * (min_tq - self.alpha.detach() * next_lps)).sum(dim=-1)
            target_q = rew + self.gamma * (1.0 - done) * next_v

        q1_all, q2_all = self.critic(obs)
        q1 = q1_all.gather(1, act.unsqueeze(1)).squeeze(1)
        q2 = q2_all.gather(1, act.unsqueeze(1)).squeeze(1)
        critic_loss = F.smooth_l1_loss(q1, target_q) + F.smooth_l1_loss(q2, target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_opt.step()

        # Exact actor expectation over discrete actions
        probs, lps = self.actor(obs)
        with torch.no_grad():
            q1_d, q2_d = self.critic(obs)
            min_q = torch.min(q1_d, q2_d)
        actor_loss = (probs * (self.alpha.detach() * lps - min_q)).sum(dim=-1).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()

        # Entropy temperature auto-tuning
        entropy = -(probs.detach() * lps.detach()).sum(dim=-1)
        alpha_loss = (self.log_alpha * (entropy - self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        self.log_alpha.data.clamp_(-5.0, 0.5)

        for p, tp in zip(self.critic.parameters(), self.target_critic.parameters()):
            tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        return float(critic_loss.item()), float(actor_loss.item())

    def train(
        self,
        env_fn: Callable[[], gym.Env],
        total_steps: int,
        num_envs: int = 16,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 5000,
        checkpoint_cb: Callable[[int, "SACAgent"], None] | None = None,
    ) -> dict[str, float]:
        vec = SyncVecEnv([env_fn for _ in range(num_envs)])
        obs = vec.reset(seed=seed)
        step = 0
        next_log = log_interval
        c_loss, a_loss = 0.0, 0.0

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

            if len(self.buffer) >= max(self.learning_starts, self.batch_size):
                n_updates = max(1, num_envs // self.train_freq)
                for _ in range(n_updates):
                    c_loss, a_loss = self._update_continuous() if self.continuous else self._update_discrete()

            if checkpoint_cb is not None:
                checkpoint_cb(step, self)

            if logger is not None and (step >= next_log or step >= total_steps):
                mean_r = float(np.mean(vec.recent_returns)) if vec.recent_returns else 0.0
                win_r = float(np.mean(vec.recent_wins)) if vec.recent_wins else 0.0
                logger.log(
                    step,
                    mean_return=mean_r,
                    win_rate=win_r,
                    critic_loss=c_loss,
                    actor_loss=a_loss,
                    alpha=float(self.alpha.item()),
                )
                next_log += log_interval

        return {
            "final_mean_return": float(np.mean(vec.recent_returns)) if vec.recent_returns else 0.0,
            "final_win_rate": float(np.mean(vec.recent_wins)) if vec.recent_wins else 0.0,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.target_critic.load_state_dict(ckpt["critic"])
        self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))
