"""IPPO (Independent PPO) and MAPPO (Multi-Agent PPO with Centralized Global-State Critic - CTDE)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from rl_arena.core.logger import MetricLogger
from rl_arena.core.networks import make_mlp
from rl_arena.core.seeding import get_device
from rl_arena.envs.marl_arena.env import SwitchCoinArenaEnv


class MultiAgentPPOBase:
    """Shared implementation for IPPO (centralized_critic=False) and MAPPO (centralized_critic=True).

    Keeping the exact same decentralized actor, optimizer, and rollout loop cleanly isolates the
    exact benefit of CTDE Centralized Global-State Critics in Switch & Coin Arena!
    """

    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        state_dim: int,
        act_dim: int,
        centralized_critic: bool = True,
        hidden_dims: tuple[int, ...] = (128, 128),
        lr: float = 6e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        n_steps: int = 70,
        num_envs: int = 8,
        update_epochs: int = 6,
        minibatch_size: int = 140,
        ent_coef: float = 0.025,
        device: torch.device | None = None,
    ) -> None:
        self.algo_id = "mappo" if centralized_critic else "ippo"
        self.centralized_critic = centralized_critic
        self.device = device or get_device()
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.n_steps = n_steps
        self.num_envs = num_envs
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.ent_coef = ent_coef

        # Decentralized parameter-shared actor: obs_i (includes agent one-hot ID) -> action logits
        self.actor = make_mlp(obs_dim, hidden_dims, act_dim, activation=nn.Tanh, out_std=0.01).to(self.device)

        # Critic input: global state + agent ID one-hot (MAPPO CTDE) vs local obs_i only (IPPO)
        critic_in = (state_dim + n_agents) if centralized_critic else obs_dim
        self.critic = make_mlp(critic_in, hidden_dims, 1, activation=nn.Tanh, out_std=1.0).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr, eps=1e-5
        )
        self._agent_eye = np.eye(n_agents, dtype=np.float32)

    def _critic_features(self, obs_all: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Build [..., N_AGENTS, critic_in] critic input tensor."""
        if not self.centralized_critic:
            return obs_all
        # Concatenate global state with each agent's one-hot ID
        if state.ndim == 1:
            s_exp = np.broadcast_to(state[None, :], (self.n_agents, self.state_dim))
            return np.concatenate([s_exp, self._agent_eye], axis=-1)
        # Batched [E, state_dim] -> [E, N, state_dim + N]
        e = state.shape[0]
        s_exp = np.broadcast_to(state[:, None, :], (e, self.n_agents, self.state_dim))
        id_exp = np.broadcast_to(self._agent_eye[None, :, :], (e, self.n_agents, self.n_agents))
        return np.concatenate([s_exp, id_exp], axis=-1)

    @torch.no_grad()
    def act(self, obs_all: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Decentralized execution: uses ONLY local observations (identical at test time for IPPO & MAPPO!)."""
        o = torch.as_tensor(obs_all, dtype=torch.float32, device=self.device)
        logits = self.actor(o)
        if deterministic:
            return logits.argmax(dim=-1).cpu().numpy()
        return Categorical(logits=logits).sample().cpu().numpy()

    def train(
        self,
        env_fn: Callable[[], SwitchCoinArenaEnv],
        total_steps: int,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 4000,
    ) -> dict[str, float]:
        envs = [env_fn() for _ in range(self.num_envs)]
        obs = np.zeros((self.num_envs, self.n_agents, self.obs_dim), dtype=np.float32)
        states = np.zeros((self.num_envs, self.state_dim), dtype=np.float32)
        for e_i, env in enumerate(envs):
            obs[e_i], states[e_i], _ = env.reset(seed=seed + e_i * 97)

        recent_scores: deque[float] = deque(maxlen=60)
        recent_vault: deque[float] = deque(maxlen=60)
        step = 0
        next_log = log_interval
        total_updates = max(1, total_steps // (self.n_steps * self.num_envs))
        update_idx = 0
        critic_in = (self.state_dim + self.n_agents) if self.centralized_critic else self.obs_dim

        while step < total_steps:
            update_idx += 1
            frac = max(0.08, 1.0 - (update_idx - 1) / max(total_updates, 1))
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.lr * frac

            b_obs = np.zeros((self.n_steps, self.num_envs, self.n_agents, self.obs_dim), dtype=np.float32)
            b_cfeat = np.zeros((self.n_steps, self.num_envs, self.n_agents, critic_in), dtype=np.float32)
            b_acts = np.zeros((self.n_steps, self.num_envs, self.n_agents), dtype=np.int64)
            b_lps = np.zeros((self.n_steps, self.num_envs, self.n_agents), dtype=np.float32)
            b_vals = np.zeros((self.n_steps, self.num_envs, self.n_agents), dtype=np.float32)
            b_rews = np.zeros((self.n_steps, self.num_envs, self.n_agents), dtype=np.float32)
            b_dones = np.zeros((self.n_steps, self.num_envs, self.n_agents), dtype=np.float32)

            dones_cur = np.zeros((self.num_envs, self.n_agents), dtype=np.float32)

            for t in range(self.n_steps):
                cfeat = self._critic_features(obs, states)
                b_obs[t] = obs
                b_cfeat[t] = cfeat
                b_dones[t] = dones_cur

                with torch.no_grad():
                    o_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
                    cf_t = torch.as_tensor(cfeat, dtype=torch.float32, device=self.device)
                    dist = Categorical(logits=self.actor(o_t))
                    acts_t = dist.sample()
                    lps_t = dist.log_prob(acts_t)
                    vals_t = self.critic(cf_t).squeeze(-1)

                acts_np = acts_t.cpu().numpy()
                b_acts[t] = acts_np
                b_lps[t] = lps_t.cpu().numpy()
                b_vals[t] = vals_t.cpu().numpy()

                for e_i, env in enumerate(envs):
                    n_o, n_s, team_r, indiv_r, done, info = env.step(acts_np[e_i])
                    # MAPPO optimizes full team cooperative reward; IPPO uses team+local blend
                    if self.centralized_critic:
                        b_rews[t, e_i, :] = team_r
                    else:
                        b_rews[t, e_i, :] = 0.5 * indiv_r + 0.5 * team_r
                    if done:
                        recent_scores.append(float(info["team_score"]))
                        recent_vault.append(float(info["vault_collected"]))
                        n_o, n_s, _ = env.reset()
                        dones_cur[e_i, :] = 1.0
                    else:
                        dones_cur[e_i, :] = 0.0
                    obs[e_i] = n_o
                    states[e_i] = n_s
                step += self.num_envs

            # Compute GAE per (env, agent)
            with torch.no_grad():
                last_cf = torch.as_tensor(self._critic_features(obs, states), dtype=torch.float32, device=self.device)
                last_v = self.critic(last_cf).squeeze(-1).cpu().numpy()

            adv = np.zeros_like(b_rews)
            last_gae = np.zeros((self.num_envs, self.n_agents), dtype=np.float32)
            for t in reversed(range(self.n_steps)):
                next_nt = 1.0 - (dones_cur if t == self.n_steps - 1 else b_dones[t + 1])
                next_v = last_v if t == self.n_steps - 1 else b_vals[t + 1]
                delta = b_rews[t] + self.gamma * next_v * next_nt - b_vals[t]
                last_gae = delta + self.gamma * self.gae_lambda * next_nt * last_gae
                adv[t] = last_gae
            rets = adv + b_vals

            # Flatten [T * E * N, ...]
            flat_obs = torch.as_tensor(b_obs.reshape(-1, self.obs_dim), device=self.device)
            flat_cf = torch.as_tensor(b_cfeat.reshape(-1, critic_in), device=self.device)
            flat_acts = torch.as_tensor(b_acts.reshape(-1), device=self.device)
            flat_lps = torch.as_tensor(b_lps.reshape(-1), device=self.device)
            flat_adv = torch.as_tensor(adv.reshape(-1), device=self.device)
            flat_rets = torch.as_tensor(rets.reshape(-1), device=self.device)

            batch_n = flat_obs.size(0)
            inds = np.arange(batch_n)
            for _ in range(self.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_n, self.minibatch_size):
                    mb = inds[start : start + self.minibatch_size]
                    dist = Categorical(logits=self.actor(flat_obs[mb]))
                    new_lp = dist.log_prob(flat_acts[mb])
                    ent = dist.entropy().mean()
                    ratio = (new_lp - flat_lps[mb]).exp()

                    mb_adv = flat_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_loss = torch.max(
                        -mb_adv * ratio,
                        -mb_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef),
                    ).mean()

                    new_v = self.critic(flat_cf[mb]).squeeze(-1)
                    v_loss = 0.5 * F.mse_loss(new_v, flat_rets[mb])
                    loss = pg_loss + 0.5 * v_loss - self.ent_coef * ent

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(self.actor.parameters()) + list(self.critic.parameters()), 0.5
                    )
                    self.optimizer.step()

            if logger is not None and (step >= next_log or step >= total_steps):
                logger.log(
                    step,
                    mean_return=float(np.mean(recent_scores)) if recent_scores else 0.0,
                    vault_collected=float(np.mean(recent_vault)) if recent_vault else 0.0,
                )
                next_log += log_interval

        return {
            "final_mean_return": float(np.mean(recent_scores)) if recent_scores else 0.0,
            "final_vault": float(np.mean(recent_vault)) if recent_vault else 0.0,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}, path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])


class IPPOAgent(MultiAgentPPOBase):
    """Independent PPO (decentralized actors & decentralized local-obs critics)."""

    def __init__(self, n_agents: int, obs_dim: int, state_dim: int, act_dim: int, **kwargs: object) -> None:
        super().__init__(n_agents, obs_dim, state_dim, act_dim, centralized_critic=False, **kwargs)  # type: ignore[arg-type]


class MAPPOAgent(MultiAgentPPOBase):
    """Multi-Agent PPO (CTDE: decentralized actors + Centralized Global-State Critic)."""

    def __init__(self, n_agents: int, obs_dim: int, state_dim: int, act_dim: int, **kwargs: object) -> None:
        super().__init__(n_agents, obs_dim, state_dim, act_dim, centralized_critic=True, **kwargs)  # type: ignore[arg-type]
