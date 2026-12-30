"""QMIX (Rashid et al. 2018): CTDE Monotonic Value Factorization for Cooperative MARL."""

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
from rl_arena.core.networks import QMixNetwork, QNetwork
from rl_arena.core.seeding import get_device
from rl_arena.envs.marl_arena.env import SwitchCoinArenaEnv


class QMIXAgent:
    """CTDE Value-Based MARL mixing per-agent Q_i(o_i, a_i) via a monotonic hypernetwork Q_tot."""

    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        state_dim: int,
        act_dim: int,
        lr: float = 5e-4,
        gamma: float = 0.99,
        tau: float = 0.01,
        buffer_size: int = 50_000,
        batch_size: int = 128,
        device: torch.device | None = None,
    ) -> None:
        self.algo_id = "qmix"
        self.device = device or get_device()
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.eps = 1.0

        # Parameter-shared per-agent Q-network (agent ID is inside obs_i)
        self.agent_q = QNetwork(obs_dim, act_dim, (128, 128)).to(self.device)
        self.target_agent_q = copy.deepcopy(self.agent_q).to(self.device)

        self.mixer = QMixNetwork(n_agents, state_dim, embed_dim=32).to(self.device)
        self.target_mixer = copy.deepcopy(self.mixer).to(self.device)

        self.params = list(self.agent_q.parameters()) + list(self.mixer.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=lr)
        self.buffer = MARLReplayBuffer(buffer_size, n_agents, obs_dim, state_dim)

    @torch.no_grad()
    def act(self, obs_all: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Decentralized execution guaranteed by IGM monotonicity: argmax Q_tot == (argmax Q_i)."""
        o = torch.as_tensor(obs_all, dtype=torch.float32, device=self.device)
        greedy = self.agent_q(o).argmax(dim=-1).cpu().numpy()
        if deterministic:
            return greedy
        acts = greedy.copy()
        for i in range(self.n_agents):
            if np.random.random() < self.eps:
                acts[i] = int(np.random.randint(self.act_dim))
        return acts

    def _update(self) -> float:
        b = self.buffer.sample(self.batch_size, self.device)
        bsz = b["obs"].size(0)

        # Compute chosen Q_i(o_i, a_i) for all agents [B, N]
        flat_obs = b["obs"].reshape(bsz * self.n_agents, self.obs_dim)
        q_all = self.agent_q(flat_obs).view(bsz, self.n_agents, self.act_dim)
        chosen_qs = q_all.gather(2, b["actions"].unsqueeze(-1)).squeeze(-1)  # [B, N]
        q_tot = self.mixer(chosen_qs, b["states"]).squeeze(-1)  # [B]

        with torch.no_grad():
            # Double-Q target over per-agent Q-networks + target mixer
            flat_nobs = b["next_obs"].reshape(bsz * self.n_agents, self.obs_dim)
            next_acts = self.agent_q(flat_nobs).view(bsz, self.n_agents, self.act_dim).argmax(dim=-1)
            target_q_all = self.target_agent_q(flat_nobs).view(bsz, self.n_agents, self.act_dim)
            target_max_qs = target_q_all.gather(2, next_acts.unsqueeze(-1)).squeeze(-1)
            target_q_tot = self.target_mixer(target_max_qs, b["next_states"]).squeeze(-1)
            td_target = b["team_rewards"] + self.gamma * (1.0 - b["dones"]) * target_q_tot

        loss = F.smooth_l1_loss(q_tot, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.params, 10.0)
        self.optimizer.step()

        for p, tp in zip(self.agent_q.parameters(), self.target_agent_q.parameters()):
            tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
        for p, tp in zip(self.mixer.parameters(), self.target_mixer.parameters()):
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
        recent_scores: deque[float] = deque(maxlen=60)
        recent_vault: deque[float] = deque(maxlen=60)
        decay_steps = max(1, int(total_steps * 0.60))
        next_log = log_interval
        loss = 0.0

        for step in range(1, total_steps + 1):
            self.eps = max(0.04, 1.0 - 0.96 * (step / decay_steps))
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
                    epsilon=self.eps,
                )
                next_log += log_interval

        return {
            "final_mean_return": float(np.mean(recent_scores)) if recent_scores else 0.0,
            "final_vault": float(np.mean(recent_vault)) if recent_vault else 0.0,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"agent_q": self.agent_q.state_dict(), "mixer": self.mixer.state_dict()}, path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.agent_q.load_state_dict(ckpt["agent_q"])
        self.target_agent_q.load_state_dict(ckpt["agent_q"])
        self.mixer.load_state_dict(ckpt["mixer"])
        self.target_mixer.load_state_dict(ckpt["mixer"])
