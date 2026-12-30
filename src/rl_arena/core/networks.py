"""Reusable PyTorch neural network building blocks for all RL paradigms."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


def init_linear(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    """Orthogonal weight initialization (CleanRL / PPO best practice)."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def make_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int | None = None,
    activation: type[nn.Module] = nn.Tanh,
    layer_norm: bool = False,
    out_std: float = 1.0,
) -> nn.Sequential:
    """Build an orthogonally initialized MLP."""
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(init_linear(nn.Linear(prev, h)))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(activation())
        prev = h
    if out_dim is not None:
        layers.append(init_linear(nn.Linear(prev, out_dim), std=out_std))
    return nn.Sequential(*layers)


class RunningMeanStd:
    """Online Welford running mean/variance tracker for observations or intrinsic returns."""

    def __init__(self, shape: tuple[int, ...] = (), epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 0:
            x = x.reshape(1)
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int
    ) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 5.0) -> np.ndarray:
        norm = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(norm, -clip, clip).astype(np.float32)

    def state_dict(self) -> dict[str, np.ndarray | float]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict[str, np.ndarray | float]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])


# ---------------------------------------------------------------------------
# Value-Based Networks (DQN & Rainbow-lite)
# ---------------------------------------------------------------------------


class QNetwork(nn.Module):
    """Standard feed-forward Q-network."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: Sequence[int] = (128, 128)) -> None:
        super().__init__()
        self.net = make_mlp(obs_dim, hidden_dims, act_dim, activation=nn.ReLU, out_std=0.1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class DuelingQNetwork(nn.Module):
    """Dueling DQN architecture separating V(s) and A(s, a)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: Sequence[int] = (128, 128)) -> None:
        super().__init__()
        self.encoder = make_mlp(obs_dim, hidden_dims, None, activation=nn.ReLU, layer_norm=True)
        feat_dim = hidden_dims[-1]
        self.value_head = make_mlp(feat_dim, (64,), 1, activation=nn.ReLU, out_std=1.0)
        self.adv_head = make_mlp(feat_dim, (64,), act_dim, activation=nn.ReLU, out_std=0.1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.encoder(obs)
        v = self.value_head(h)
        a = self.adv_head(h)
        return v + a - a.mean(dim=-1, keepdim=True)


# ---------------------------------------------------------------------------
# Policy & Actor-Critic Networks (REINFORCE, A2C, PPO, DreamCurio-PPO)
# ---------------------------------------------------------------------------


class ActorCriticNet(nn.Module):
    """Unified Actor-Critic supporting discrete & continuous actions and optional dual value heads."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        continuous: bool = False,
        hidden_dims: Sequence[int] = (128, 128),
        dual_critic: bool = False,
    ) -> None:
        super().__init__()
        self.continuous = continuous
        self.dual_critic = dual_critic
        self.act_dim = act_dim

        self.actor_body = make_mlp(obs_dim, hidden_dims, None, activation=nn.Tanh)
        self.critic_body = make_mlp(obs_dim, hidden_dims, None, activation=nn.Tanh)
        feat = hidden_dims[-1]

        if continuous:
            self.actor_mean = init_linear(nn.Linear(feat, act_dim), std=0.01)
            self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))
        else:
            self.actor_logits = init_linear(nn.Linear(feat, act_dim), std=0.01)

        self.value_ext = init_linear(nn.Linear(feat, 1), std=1.0)
        if dual_critic:
            self.value_int = init_linear(nn.Linear(feat, 1), std=1.0)

    def get_dist(self, obs: torch.Tensor) -> Categorical | Normal:
        h = self.actor_body(obs)
        if self.continuous:
            mean = torch.tanh(self.actor_mean(h))
            logstd = torch.clamp(self.actor_logstd, -4.0, 0.5).expand_as(mean)
            return Normal(mean, torch.exp(logstd))
        logits = self.actor_logits(h)
        return Categorical(logits=logits)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.critic_body(obs)
        v_ext = self.value_ext(h).squeeze(-1)
        if self.dual_critic:
            v_int = self.value_int(h).squeeze(-1)
            return v_ext, v_int
        return v_ext

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor]]:
        dist = self.get_dist(obs)
        if action is None:
            if deterministic:
                action = dist.mean if self.continuous else dist.probs.argmax(dim=-1)
            else:
                action = dist.sample()

        if self.continuous:
            log_prob = dist.log_prob(action).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
        else:
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()

        values = self.get_value(obs)
        return action, log_prob, entropy, values


# ---------------------------------------------------------------------------
# Soft Actor-Critic Networks (Continuous & Discrete SAC)
# ---------------------------------------------------------------------------


class TanhGaussianActor(nn.Module):
    """Reparameterized Tanh-squashed Gaussian policy for Continuous SAC."""

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: Sequence[int] = (256, 256)) -> None:
        super().__init__()
        self.body = make_mlp(obs_dim, hidden_dims, None, activation=nn.ReLU)
        feat = hidden_dims[-1]
        self.mean_head = init_linear(nn.Linear(feat, act_dim), std=0.01)
        self.logstd_head = init_linear(nn.Linear(feat, act_dim), std=0.01)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        mean = self.mean_head(h)
        logstd = torch.tanh(self.logstd_head(h))
        logstd = self.LOG_STD_MIN + 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN) * (logstd + 1.0)
        return mean, logstd

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logstd = self.forward(obs)
        std = logstd.exp()
        normal = Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        log_prob = normal.log_prob(x_t) - torch.log(1.0 - y_t.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        mean_action = torch.tanh(mean)
        return y_t, log_prob, mean_action


class TwinQCritic(nn.Module):
    """Twin state-action Q-networks for Continuous SAC."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: Sequence[int] = (256, 256)) -> None:
        super().__init__()
        self.q1 = make_mlp(obs_dim + act_dim, hidden_dims, 1, activation=nn.ReLU, out_std=0.1)
        self.q2 = make_mlp(obs_dim + act_dim, hidden_dims, 1, activation=nn.ReLU, out_std=0.1)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


class DiscreteActor(nn.Module):
    """Categorical actor for Discrete SAC."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: Sequence[int] = (128, 128)) -> None:
        super().__init__()
        self.net = make_mlp(obs_dim, hidden_dims, act_dim, activation=nn.ReLU, out_std=0.01)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(obs)
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        return probs, log_probs


class DiscreteTwinQCritic(nn.Module):
    """Twin Q-networks outputting Q(s, :) over all discrete actions for Discrete SAC."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: Sequence[int] = (128, 128)) -> None:
        super().__init__()
        self.q1 = make_mlp(obs_dim, hidden_dims, act_dim, activation=nn.ReLU, out_std=0.1)
        self.q2 = make_mlp(obs_dim, hidden_dims, act_dim, activation=nn.ReLU, out_std=0.1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(obs), self.q2(obs)


# ---------------------------------------------------------------------------
# Model-Based Networks (PETS-MPC, Dreamer-lite, DreamCurio-PPO)
# ---------------------------------------------------------------------------


class BatchedEnsembleLinear(nn.Module):
    """Fused batched linear layer evaluating all E ensemble members in one torch.bmm call."""

    def __init__(self, ensemble_size: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, out_features))
        scale = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.weight, -scale, scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [E, B, in_features] -> [E, B, out_features]
        return torch.bmm(x, self.weight) + self.bias


class ProbabilisticDynamicsEnsemble(nn.Module):
    """Vectorized E-member probabilistic Gaussian dynamics ensemble predicting (delta_s, r, done)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        ensemble_size: int = 5,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.ensemble_size = ensemble_size
        in_dim = obs_dim + act_dim
        out_dim = 2 * (obs_dim + 1) + 1  # mean & logvar for (delta_s, reward) + done_logit

        self.l1 = BatchedEnsembleLinear(ensemble_size, in_dim, hidden_dim)
        self.l2 = BatchedEnsembleLinear(ensemble_size, hidden_dim, hidden_dim)
        self.l3 = BatchedEnsembleLinear(ensemble_size, hidden_dim, out_dim)
        self.min_logvar = nn.Parameter(torch.full((obs_dim + 1,), -6.0))
        self.max_logvar = nn.Parameter(torch.full((obs_dim + 1,), 0.5))

    def _split_outputs(
        self, raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.obs_dim + 1
        mean = raw[..., :d]
        logvar = raw[..., d : 2 * d]
        logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        done_logit = raw[..., -1]
        return mean[..., :-1], logvar[..., :-1], mean[..., -1], logvar[..., -1], done_logit

    def forward_batched(
        self, obs: torch.Tensor, act: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized forward pass over [E, B, obs_dim] and [E, B, act_dim] in one fused bmm chain."""
        x = torch.cat([obs, act], dim=-1)
        h = F.silu(self.l1(x))
        h = F.silu(self.l2(h))
        return self._split_outputs(self.l3(h))

    def forward_all(
        self, obs: torch.Tensor, act: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate all E ensemble members on shared [B, D] inputs -> outputs [E, B, ...]."""
        o_e = obs.unsqueeze(0).expand(self.ensemble_size, -1, -1)
        a_e = act.unsqueeze(0).expand(self.ensemble_size, -1, -1)
        return self.forward_batched(o_e, a_e)

    def forward_member(
        self, idx: int, obs: torch.Tensor, act: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate single member `idx` on [B, D] inputs."""
        x = torch.cat([obs, act], dim=-1)
        h = F.silu(x @ self.l1.weight[idx] + self.l1.bias[idx])
        h = F.silu(h @ self.l2.weight[idx] + self.l2.bias[idx])
        raw = h @ self.l3.weight[idx] + self.l3.bias[idx]
        return self._split_outputs(raw)


class LatentWorldModel(nn.Module):
    """Compact Latent World Model (Dreamer-lite) for discrete or continuous environments."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        latent_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.latent_dim = latent_dim

        self.encoder = make_mlp(obs_dim, (hidden_dim,), latent_dim, activation=nn.SiLU, layer_norm=True)
        self.decoder = make_mlp(latent_dim, (hidden_dim,), obs_dim, activation=nn.SiLU)
        self.dynamics = make_mlp(
            latent_dim + act_dim, (hidden_dim, hidden_dim), latent_dim, activation=nn.SiLU, layer_norm=True
        )
        self.reward_head = make_mlp(latent_dim + act_dim, (hidden_dim,), 1, activation=nn.SiLU)
        self.continue_head = make_mlp(latent_dim + act_dim, (hidden_dim,), 1, activation=nn.SiLU)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.encoder(obs))

    def step_latent(
        self, z: torch.Tensor, act_vec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        za = torch.cat([z, act_vec], dim=-1)
        z_next = torch.tanh(z + self.dynamics(za))
        reward = self.reward_head(za).squeeze(-1)
        cont_logit = self.continue_head(za).squeeze(-1)
        return z_next, reward, cont_logit


# ---------------------------------------------------------------------------
# Intrinsic Curiosity Module (RND for DreamCurio-PPO)
# ---------------------------------------------------------------------------


class RNDModule(nn.Module):
    """Random Network Distillation (Burda et al. 2018) for state-novelty intrinsic rewards."""

    def __init__(self, obs_dim: int, embed_dim: int = 64, hidden_dim: int = 128) -> None:
        super().__init__()
        self.target = make_mlp(obs_dim, (hidden_dim,), embed_dim, activation=nn.LeakyReLU)
        for p in self.target.parameters():
            p.requires_grad = False
        self.predictor = make_mlp(
            obs_dim, (hidden_dim, hidden_dim), embed_dim, activation=nn.LeakyReLU
        )

    def forward(self, norm_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            target_feat = self.target(norm_obs)
        pred_feat = self.predictor(norm_obs)
        return pred_feat, target_feat

    def intrinsic_reward(self, norm_obs: torch.Tensor) -> torch.Tensor:
        pred_feat, target_feat = self.forward(norm_obs)
        return 0.5 * (pred_feat - target_feat).pow(2).mean(dim=-1)


# ---------------------------------------------------------------------------
# Multi-Agent Networks (QMIX Monotonic Mixing Network)
# ---------------------------------------------------------------------------


class QMixNetwork(nn.Module):
    """QMIX hypernetwork mixing individual agent Q-values monotonically using global state."""

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 32) -> None:
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim

        self.hyper_w1 = nn.Sequential(
            init_linear(nn.Linear(state_dim, 64)),
            nn.ReLU(),
            init_linear(nn.Linear(64, n_agents * embed_dim)),
        )
        self.hyper_b1 = init_linear(nn.Linear(state_dim, embed_dim))

        self.hyper_w2 = nn.Sequential(
            init_linear(nn.Linear(state_dim, 64)),
            nn.ReLU(),
            init_linear(nn.Linear(64, embed_dim)),
        )
        self.hyper_b2 = nn.Sequential(
            init_linear(nn.Linear(state_dim, embed_dim)),
            nn.ReLU(),
            init_linear(nn.Linear(embed_dim, 1)),
        )

    def forward(self, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """Mix per-agent chosen Q-values [B, N] with global states [B, S] -> Q_tot [B, 1]."""
        bsz = agent_qs.size(0)
        q_in = agent_qs.view(bsz, 1, self.n_agents)

        w1 = torch.abs(self.hyper_w1(states)).view(bsz, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(states).view(bsz, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(q_in, w1) + b1)

        w2 = torch.abs(self.hyper_w2(states)).view(bsz, self.embed_dim, 1)
        b2 = self.hyper_b2(states).view(bsz, 1, 1)
        q_tot = torch.bmm(hidden, w2) + b2
        return q_tot.view(bsz, 1)
