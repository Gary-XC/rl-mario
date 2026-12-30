"""PETS-MPC (Chua et al. 2018): Probabilistic Ensemble Dynamics + GPU-Batched CEM Trajectory Planning."""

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
from rl_arena.core.buffers import ReplayBuffer
from rl_arena.core.logger import MetricLogger
from rl_arena.core.networks import ProbabilisticDynamicsEnsemble
from rl_arena.core.seeding import get_device
from rl_arena.visualization.palette import get_style


class PETSMPCAgent(BaseAgent):
    """Deep Model-Based RL using a 5-member probabilistic ensemble and Cross-Entropy Method MPC."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        ensemble_size: int = 5,
        hidden_dim: int = 96,
        horizon: int = 16,
        pop_size: int = 150,
        num_elites: int = 20,
        cem_iters: int = 3,
        replan_every: int = 2,
        lr: float = 1e-3,
        buffer_size: int = 50_000,
        batch_size: int = 256,
        warmup_steps: int = 600,
        train_every: int = 250,
        model_epochs: int = 10,
        gamma: float = 0.99,
        device: torch.device | None = None,
    ) -> None:
        st = get_style("pets_mpc")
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
        self.ensemble_size = ensemble_size
        self.horizon = horizon
        self.pop_size = max(ensemble_size, (pop_size // ensemble_size) * ensemble_size)
        self.num_elites = num_elites
        self.cem_iters = cem_iters
        self.replan_every = max(1, replan_every)
        self.batch_size = batch_size
        self.warmup_steps = warmup_steps
        self.train_every = train_every
        self.model_epochs = model_epochs
        self.gamma = gamma

        self.ensemble = ProbabilisticDynamicsEnsemble(
            obs_dim, act_dim, ensemble_size=ensemble_size, hidden_dim=hidden_dim
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.ensemble.parameters(), lr=lr, weight_decay=1e-5)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, act_dim=act_dim, continuous=True)
        self._prev_mean: torch.Tensor | None = None
        self._plan_cursor = 0
        self._trained_once = False

    def reset_episode(self) -> None:
        self._prev_mean = None
        self._plan_cursor = 0

    @torch.no_grad()
    def _plan_cem(self, obs: np.ndarray) -> np.ndarray:
        """Fully vectorized (single torch.bmm chain) CEM trajectory shooting with TS1 ensemble rollouts."""
        H, K, A, E = self.horizon, self.pop_size, self.act_dim, self.ensemble_size
        P = K // E  # particles per ensemble member

        if self._prev_mean is not None:
            shift = min(self._plan_cursor, H - 1)
            mean = torch.cat([self._prev_mean[shift:], torch.zeros(shift, A, device=self.device)], dim=0)
        else:
            mean = torch.zeros(H, A, device=self.device)
        std = torch.full((H, A), 0.70, device=self.device)

        s0 = torch.as_tensor(obs, dtype=torch.float32, device=self.device).view(1, 1, -1).expand(E, P, -1)

        for _ in range(self.cem_iters):
            noise = torch.randn(E, P, H, A, device=self.device)
            seqs = torch.clamp(mean.view(1, 1, H, A) + std.view(1, 1, H, A) * noise, -1.0, 1.0)
            s = s0.clone()
            total_ret = torch.zeros(E, P, device=self.device)
            alive = torch.ones(E, P, device=self.device)
            disc = 1.0

            for t in range(H):
                act_t = seqs[:, :, t, :]  # [E, P, A]
                dm, _, rm, _, dl = self.ensemble.forward_batched(s, act_t)
                total_ret += disc * alive * rm
                alive = alive * (1.0 - torch.sigmoid(dl)).clamp(0.0, 1.0)
                s = torch.clamp(s + dm, -3.5, 3.5)
                disc *= self.gamma

            flat_ret = total_ret.reshape(K)
            flat_seqs = seqs.reshape(K, H, A)
            elite_idx = torch.topk(flat_ret, k=min(self.num_elites, K)).indices
            elites = flat_seqs[elite_idx]
            mean = 0.25 * mean + 0.75 * elites.mean(dim=0)
            std = 0.25 * std + 0.75 * elites.std(dim=0).clamp(min=0.05)

        self._prev_mean = mean
        self._plan_cursor = 1
        return mean[0].cpu().numpy().astype(np.float32)

    def act(self, obs: Any, deterministic: bool = False) -> np.ndarray:
        if not self._trained_once and not deterministic:
            return np.random.uniform(-1.0, 1.0, size=(self.act_dim,)).astype(np.float32)
        if self._prev_mean is not None and self._plan_cursor < self.replan_every and self._plan_cursor < self.horizon:
            act = self._prev_mean[self._plan_cursor].cpu().numpy().astype(np.float32)
            self._plan_cursor += 1
        else:
            act = self._plan_cem(np.asarray(obs, dtype=np.float32))
        if not deterministic:
            act = np.clip(act + np.random.normal(0.0, 0.08, size=act.shape), -1.0, 1.0).astype(np.float32)
        return act

    def _fit_ensemble(self) -> float:
        if len(self.buffer) < self.batch_size:
            return 0.0
        n_batches = max(1, min(14, len(self.buffer) // self.batch_size))
        E = self.ensemble_size
        total_loss = 0.0
        for _ in range(self.model_epochs):
            for _ in range(n_batches):
                # Vectorized bootstrap batches across all E ensemble members in one bmm pass
                idx = np.random.randint(0, len(self.buffer), size=(E, self.batch_size))
                obs_e = torch.as_tensor(self.buffer.obs[idx], device=self.device)
                act_e = torch.as_tensor(self.buffer.actions[idx], device=self.device)
                nobs_e = torch.as_tensor(self.buffer.next_obs[idx], device=self.device)
                rew_e = torch.as_tensor(self.buffer.rewards[idx], device=self.device)
                done_e = torch.as_tensor(self.buffer.dones[idx], device=self.device)

                dm, dlv, rm, rlv, dl = self.ensemble.forward_batched(obs_e, act_e)
                nll_d = ((dm - (nobs_e - obs_e)).pow(2) * torch.exp(-dlv) + dlv).mean()
                nll_r = ((rm - rew_e).pow(2) * torch.exp(-rlv) + rlv).mean()
                done_loss = F.binary_cross_entropy_with_logits(dl, done_e)
                bound_reg = 0.01 * (self.ensemble.max_logvar.sum() - self.ensemble.min_logvar.sum())
                loss = nll_d + nll_r + 0.5 * done_loss + bound_reg

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ensemble.parameters(), 10.0)
                self.optimizer.step()
                total_loss = float(loss.item())
        self._trained_once = True
        return total_loss

    def train(
        self,
        env_fn: Callable[[], gym.Env],
        total_steps: int,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 1000,
        checkpoint_cb: Callable[[int, "PETSMPCAgent"], None] | None = None,
    ) -> dict[str, float]:
        env = env_fn()
        obs, _ = env.reset(seed=seed)
        self.reset_episode()
        ep_ret = 0.0
        recent_rets: deque[float] = deque(maxlen=25)
        recent_wins: deque[float] = deque(maxlen=25)
        next_log = log_interval
        model_loss = 0.0

        for step in range(1, total_steps + 1):
            if step <= self.warmup_steps:
                action = np.random.uniform(-1.0, 1.0, size=(self.act_dim,)).astype(np.float32)
            else:
                action = self.act(obs, deterministic=False)

            next_obs, reward, term, trunc, info = env.step(action)
            self.buffer.add(obs, action, float(reward), next_obs, bool(term))
            ep_ret += float(reward)
            obs = next_obs

            if term or trunc:
                recent_rets.append(ep_ret)
                recent_wins.append(1.0 if info.get("won", False) else 0.0)
                ep_ret = 0.0
                obs, _ = env.reset()
                self.reset_episode()

            if step == self.warmup_steps or (step > self.warmup_steps and step % self.train_every == 0):
                model_loss = self._fit_ensemble()

            if checkpoint_cb is not None:
                checkpoint_cb(step, self)

            if logger is not None and (step >= next_log or step == total_steps):
                mean_r = float(np.mean(recent_rets)) if recent_rets else ep_ret
                win_r = float(np.mean(recent_wins)) if recent_wins else 0.0
                logger.log(step, mean_return=mean_r, win_rate=win_r, model_loss=model_loss)
                next_log += log_interval

        return {
            "final_mean_return": float(np.mean(recent_rets)) if recent_rets else 0.0,
            "final_win_rate": float(np.mean(recent_wins)) if recent_wins else 0.0,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"ensemble": self.ensemble.state_dict(), "trained": self._trained_once}, path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.ensemble.load_state_dict(ckpt["ensemble"])
        self._trained_once = bool(ckpt.get("trained", True))
