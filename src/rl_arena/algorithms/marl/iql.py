"""Independent Q-Learning (IQL): decentralized per-agent DQN baseline illustrating non-stationarity."""

from __future__ import annotations

import copy
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_arena.core.buffers import MARLReplayBuffer, MARLTransition
from rl_arena.core.logger import MetricLogger
from rl_arena.core.networks import QNetwork
from rl_arena.core.seeding import get_device
from rl_arena.envs.marl_arena.env import SwitchCoinArenaEnv


class IQLAgent:
    """Independent DQN per agent using only local observations & individual rewards."""

    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        state_dim: int,
        act_dim: int,
        lr: float = 5e-4,
        gamma: float = 0.99,
        tau: float = 0.01,
        buffer_size: int = 40_000,
        batch_size: int = 128,
        device: torch.device | None = None,
    ) -> None:
        self.algo_id = "iql"
        self.device = device or get_device()
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.eps = 1.0

        self.q_nets = nn.ModuleList([QNetwork(obs_dim, act_dim, (96, 96)) for _ in range(n_agents)]).to(self.device)
        self.target_nets = copy.deepcopy(self.q_nets).to(self.device)
        self.optimizer = torch.optim.Adam(self.q_nets.parameters(), lr=lr)
        self.buffer = MARLReplayBuffer(buffer_size, n_agents, obs_dim, state_dim)

    @torch.no_grad()
    def act(self, obs_all: np.ndarray, deterministic: bool = False) -> np.ndarray:
        acts = np.zeros(self.n_agents, dtype=np.int64)
        for i in range(self.n_agents):
            if not deterministic and np.random.random() < self.eps:
                acts[i] = int(np.random.randint(self.act_dim))
            else:
                o = torch.as_tensor(obs_all[i], dtype=torch.float32, device=self.device).unsqueeze(0)
                acts[i] = int(self.q_nets[i](o).argmax(dim=-1).item())
        return acts

    def _update(self) -> float:
        b = self.buffer.sample(self.batch_size, self.device)
        loss_sum = torch.tensor(0.0, device=self.device)
        for i in range(self.n_agents):
            q = self.q_nets[i](b["obs"][:, i]).gather(1, b["actions"][:, i].unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                nq = self.target_nets[i](b["next_obs"][:, i]).max(dim=1).values
                # Independent agent optimizes its own local reward signal
                target = b["agent_rewards"][:, i] + self.gamma * (1.0 - b["dones"]) * nq
            loss_sum = loss_sum + F.smooth_l1_loss(q, target)
        loss = loss_sum / self.n_agents
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_nets.parameters(), 10.0)
        self.optimizer.step()
        for p, tp in zip(self.q_nets.parameters(), self.target_nets.parameters()):
            tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        return float(loss.item())

    def train(
        self,
        env_fn: Callable[[], SwitchCoinArenaEnv],
        total_steps: int,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 4000,
    ) -> dict[str, float]:
        env = env_fn()
        obs, state, _ = env.reset(seed=seed)
        recent_scores: deque[float] = deque(maxlen=50)
        recent_vault: deque[float] = deque(maxlen=50)
        decay_steps = max(1, int(total_steps * 0.65))
        next_log = log_interval
        loss = 0.0

        for step in range(1, total_steps + 1):
            self.eps = max(0.05, 1.0 - 0.95 * (step / decay_steps))
            acts = self.act(obs, deterministic=False)
            n_obs, n_state, team_r, indiv_r, done, info = env.step(acts)
            self.buffer.add(MARLTransition(obs, state, acts, team_r, indiv_r, n_obs, n_state, done))
            obs, state = n_obs, n_state

            if len(self.buffer) >= 1000 and step % 4 == 0:
                loss = self._update()

            if done:
                recent_scores.append(float(info["team_score"]))
                recent_vault.append(float(info["vault_collected"]))
                obs, state, _ = env.reset()

            if logger is not None and (step >= next_log or step == total_steps):
                logger.log(
                    step,
                    mean_return=float(np.mean(recent_scores)) if recent_scores else 0.0,
                    vault_collected=float(np.mean(recent_vault)) if recent_vault else 0.0,
                    loss=loss,
                )
                next_log += log_interval

        return {
            "final_mean_return": float(np.mean(recent_scores)) if recent_scores else 0.0,
            "final_vault": float(np.mean(recent_vault)) if recent_vault else 0.0,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"q_nets": self.q_nets.state_dict()}, path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.q_nets.load_state_dict(ckpt["q_nets"])
        self.target_nets.load_state_dict(ckpt["q_nets"])
