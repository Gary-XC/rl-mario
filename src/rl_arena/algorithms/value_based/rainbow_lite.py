"""Rainbow-lite DQN: Double Q-Learning + Dueling Architecture + N-Step Returns + PER."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_arena.core.base_agent import AgentSpec, BaseAgent
from rl_arena.core.buffers import PrioritizedReplayBuffer
from rl_arena.core.logger import MetricLogger
from rl_arena.core.networks import DuelingQNetwork
from rl_arena.core.seeding import get_device
from rl_arena.training.vec_env import SyncVecEnv
from rl_arena.visualization.palette import get_style


class RainbowLiteAgent(BaseAgent):
    """Combines four major DQN breakthroughs: Double Q, Dueling streams, 3-step returns, and SumTree PER."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: tuple[int, ...] = (128, 128),
        lr: float = 4e-4,
        gamma: float = 0.99,
        n_step: int = 3,
        buffer_size: int = 80_000,
        batch_size: int = 128,
        tau: float = 0.015,
        eps_start: float = 1.0,
        eps_end: float = 0.04,
        eps_decay_frac: float = 0.50,
        learning_starts: int = 1500,
        train_freq: int = 8,
        device: torch.device | None = None,
    ) -> None:
        st = get_style("rainbow_lite")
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
        self.gamma = gamma
        self.n_step = n_step
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.tau = tau
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_frac = eps_decay_frac
        self.learning_starts = learning_starts
        self.train_freq = train_freq
        self.eps = eps_start

        self.q_net = DuelingQNetwork(obs_dim, act_dim, hidden_dims).to(self.device)
        self.target_net = copy.deepcopy(self.q_net).to(self.device)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

    @torch.no_grad()
    def act(self, obs: Any, deterministic: bool = False) -> int:
        if not deterministic and np.random.random() < self.eps:
            return int(np.random.randint(self.act_dim))
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device).unsqueeze(0)
        return int(self.q_net(o).argmax(dim=-1).item())

    @torch.no_grad()
    def act_batch(self, obs_batch: np.ndarray, deterministic: bool = False) -> np.ndarray:
        o = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        greedy = self.q_net(o).argmax(dim=-1).cpu().numpy()
        if deterministic:
            return greedy
        rand_mask = np.random.random(len(obs_batch)) < self.eps
        rand_acts = np.random.randint(0, self.act_dim, size=len(obs_batch))
        return np.where(rand_mask, rand_acts, greedy)

    def _update_step(self, buffer: PrioritizedReplayBuffer) -> float:
        batch = buffer.sample(self.batch_size, self.device)
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        dones = batch["dones"]
        weights = batch["weights"]

        q_vals = self.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            # Double DQN: online network selects argmax action, target network evaluates it
            next_actions = self.q_net(next_obs).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_obs).gather(1, next_actions).squeeze(1)
            target = rewards + (self.gamma ** self.n_step) * (1.0 - dones) * next_q

        td_errors = target - q_vals
        element_loss = F.smooth_l1_loss(q_vals, target, reduction="none")
        loss = (weights * element_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()

        buffer.update_priorities(batch["indices"], td_errors.detach().cpu().numpy())

        for p, tp in zip(self.q_net.parameters(), self.target_net.parameters()):
            tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        return float(loss.item())

    def train(
        self,
        env_fn: Callable[[], gym.Env],
        total_steps: int,
        num_envs: int = 16,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 5000,
        checkpoint_cb: Callable[[int, "RainbowLiteAgent"], None] | None = None,
    ) -> dict[str, float]:
        vec = SyncVecEnv([env_fn for _ in range(num_envs)])
        obs = vec.reset(seed=seed)
        buffer = PrioritizedReplayBuffer(
            capacity=self.buffer_size,
            obs_dim=self.obs_dim,
            n_step=self.n_step,
            gamma=self.gamma,
            beta_frames=max(1, total_steps // self.train_freq),
            num_envs=num_envs,
        )
        decay_steps = max(1, int(total_steps * self.eps_decay_frac))
        next_log = log_interval
        step = 0
        last_loss = 0.0

        while step < total_steps:
            self.eps = max(self.eps_end, self.eps_start - (self.eps_start - self.eps_end) * (step / decay_steps))
            actions = self.act_batch(obs, deterministic=False)
            next_obs, rewards, terms, truncs, infos = vec.step(actions)

            for i in range(num_envs):
                real_next = infos[i].get("terminal_obs", next_obs[i])
                buffer.add(obs[i], int(actions[i]), float(rewards[i]), real_next, bool(terms[i] or truncs[i]), env_idx=i)

            obs = next_obs
            step += num_envs

            if len(buffer) >= max(self.learning_starts, self.batch_size):
                n_updates = max(1, num_envs // self.train_freq)
                for _ in range(n_updates):
                    last_loss = self._update_step(buffer)

            if checkpoint_cb is not None:
                checkpoint_cb(step, self)

            if logger is not None and (step >= next_log or step >= total_steps):
                mean_r = float(np.mean(vec.recent_returns)) if vec.recent_returns else 0.0
                win_r = float(np.mean(vec.recent_wins)) if vec.recent_wins else 0.0
                logger.log(step, mean_return=mean_r, win_rate=win_r, loss=last_loss, epsilon=self.eps)
                next_log += log_interval

        return {
            "final_mean_return": float(np.mean(vec.recent_returns)) if vec.recent_returns else 0.0,
            "final_win_rate": float(np.mean(vec.recent_wins)) if vec.recent_wins else 0.0,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"q_net": self.q_net.state_dict()}, path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["q_net"])
