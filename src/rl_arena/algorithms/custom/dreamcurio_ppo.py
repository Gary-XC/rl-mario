"""Custom Hybrid RL Algorithm: DreamCurio-PPO.

Combines three synergistic mechanisms on top of PPO (with clean toggles for rigorous ablation):
  1. Decoupled Extrinsic/Intrinsic RND Curiosity (use_rnd):
     Fixed random target + learned predictor with Welford observation & intrinsic-return normalization
     and TWO separate value heads: episodic extrinsic V_E (gamma=0.99) and non-episodic intrinsic
     V_I (gamma=0.999) so exploration never corrupts the optimal extrinsic value estimate.
  2. Uncertainty-Filtered World-Model Imagination (use_imagination):
     A lightweight 3-member residual dynamics ensemble trained online on real rollouts generates
     short-horizon (H=3) imagined trajectories from real states, discarding high-epistemic-disagreement
     transitions to augment critic accuracy and sample efficiency without model-bias poisoning.
  3. Adaptive Progress-Modulated Exploration Decay (use_adaptive_beta):
     Keeps intrinsic weight beta high when extrinsic return plateaus (e.g. sparse World 1-3 before
     discovering the Golden Key), and smoothly anneals beta down once extrinsic wins climb.
"""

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
from rl_arena.core.buffers import RolloutBuffer
from rl_arena.core.logger import MetricLogger
from rl_arena.core.networks import (
    ActorCriticNet,
    ProbabilisticDynamicsEnsemble,
    RNDModule,
    RunningMeanStd,
)
from rl_arena.core.seeding import get_device
from rl_arena.training.vec_env import SyncVecEnv
from rl_arena.visualization.palette import get_style


class DreamCurioPPOAgent(BaseAgent):
    """Custom Curiosity + Uncertainty-Filtered Imagination PPO Hybrid."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        continuous: bool = False,
        use_rnd: bool = True,
        use_imagination: bool = True,
        use_adaptive_beta: bool = True,
        algo_id: str | None = None,
        hidden_dims: tuple[int, ...] = (128, 128),
        lr: float = 5e-4,
        gamma: float = 0.99,
        gamma_int: float = 0.999,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        n_steps: int = 64,
        update_epochs: int = 6,
        minibatch_size: int = 128,
        ent_coef: float = 0.015,
        vf_coef: float = 0.5,
        int_coef_init: float = 0.55,
        imagination_horizon: int = 3,
        imagination_coef: float = 0.25,
        device: torch.device | None = None,
    ) -> None:
        if algo_id is None:
            if use_rnd and use_imagination:
                algo_id = "dreamcurio_ppo"
            elif use_rnd and not use_imagination:
                algo_id = "ppo_rnd"
            elif not use_rnd and use_imagination:
                algo_id = "ppo_imagination"
            else:
                algo_id = "ppo"
        st = get_style(algo_id)
        self.spec = AgentSpec(
            id=st.id,
            name=st.name,
            short_name=st.short_name,
            paradigm=st.paradigm,
            model_based=use_imagination,
            on_policy=True,
            multi_agent=False,
            color=st.color,
        )
        self.device = device or get_device()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.continuous = continuous
        self.use_rnd = use_rnd
        self.use_imagination = use_imagination
        self.use_adaptive_beta = use_adaptive_beta
        self.lr = lr
        self.gamma = gamma
        self.gamma_int = gamma_int
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.n_steps = n_steps
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.int_coef_init = int_coef_init
        self.imagination_horizon = imagination_horizon
        self.imagination_coef = imagination_coef

        self.net = ActorCriticNet(
            obs_dim, act_dim, continuous=continuous, hidden_dims=hidden_dims, dual_critic=use_rnd
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)

        # Component 1: RND intrinsic novelty module
        self.obs_rms = RunningMeanStd(shape=(obs_dim,))
        self.int_ret_rms = RunningMeanStd(shape=())
        if use_rnd:
            self.rnd = RNDModule(obs_dim, embed_dim=64, hidden_dim=128).to(self.device)
            self.rnd_opt = torch.optim.Adam(self.rnd.predictor.parameters(), lr=5e-4)
        else:
            self.rnd = None
            self.rnd_opt = None

        # Component 2: Lightweight 3-member residual dynamics ensemble for uncertainty-filtered Dyna imagination
        if use_imagination:
            self.dyn_ensemble = ProbabilisticDynamicsEnsemble(
                obs_dim, act_dim, ensemble_size=3, hidden_dim=96
            ).to(self.device)
            self.dyn_opt = torch.optim.Adam(self.dyn_ensemble.parameters(), lr=1e-3)
        else:
            self.dyn_ensemble = None
            self.dyn_opt = None

    def _act_to_vec(self, actions: torch.Tensor) -> torch.Tensor:
        if self.continuous:
            return actions
        return F.one_hot(actions.long(), num_classes=self.act_dim).float()

    @torch.no_grad()
    def act(self, obs: Any, deterministic: bool = False) -> Any:
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device).unsqueeze(0)
        act, _, _, _ = self.net.get_action_and_value(o, deterministic=deterministic)
        if self.continuous:
            return np.clip(act.squeeze(0).cpu().numpy(), -1.0, 1.0)
        return int(act.item())

    def _fit_dynamics_and_imagine(
        self,
        obs_b: torch.Tensor,
        act_b: torch.Tensor,
        rew_b: torch.Tensor,
        next_obs_b: torch.Tensor,
        done_b: torch.Tensor,
    ) -> tuple[float, torch.Tensor]:
        """Train dynamics ensemble on latest rollout and return uncertainty-filtered imagined auxiliary loss."""
        assert self.dyn_ensemble is not None and self.dyn_opt is not None
        act_vec = self._act_to_vec(act_b)
        target_delta = next_obs_b - obs_b

        # Fit ensemble on a few fast minibatches from this rollout
        n = obs_b.size(0)
        dyn_loss_val = 0.0
        for _ in range(3):
            idx = torch.randint(0, n, (min(256, n),), device=self.device)
            loss_sum = torch.tensor(0.0, device=self.device)
            for m in range(self.dyn_ensemble.ensemble_size):
                dm, dlv, rm, rlv, dl = self.dyn_ensemble.forward_member(m, obs_b[idx], act_vec[idx])
                nll_d = ((dm - target_delta[idx]).pow(2) * torch.exp(-dlv) + dlv).mean()
                nll_r = ((rm - rew_b[idx]).pow(2) * torch.exp(-rlv) + rlv).mean()
                d_loss = F.binary_cross_entropy_with_logits(dl, done_b[idx])
                loss_sum = loss_sum + nll_d + nll_r + 0.3 * d_loss
            loss = loss_sum / self.dyn_ensemble.ensemble_size
            self.dyn_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.dyn_ensemble.parameters(), 5.0)
            self.dyn_opt.step()
            dyn_loss_val = float(loss.item())

        # Uncertainty-filtered short-horizon imagination (H steps) from sampled real rollout states
        seed_idx = torch.randint(0, n, (min(128, n),), device=self.device)
        s = obs_b[seed_idx].detach()
        imag_states: list[torch.Tensor] = []
        imag_rews: list[torch.Tensor] = []
        imag_conts: list[torch.Tensor] = []
        imag_conf: list[torch.Tensor] = []

        with torch.no_grad():
            for _ in range(self.imagination_horizon):
                a, _, _, _ = self.net.get_action_and_value(s)
                a_in = torch.clamp(a, -1.0, 1.0) if self.continuous else a
                a_vec = self._act_to_vec(a_in)
                dms, _, rms, _, dls = self.dyn_ensemble.forward_all(s, a_vec)
                # Epistemic disagreement across ensemble members
                disagreement = dms.var(dim=0).mean(dim=-1)  # [B]
                thresh = torch.quantile(disagreement, 0.70) + 1e-6
                # Smooth confidence weight: downweight uncertain model steps (avoids model-bias drift!)
                conf = (disagreement <= thresh).float()

                mean_dm = dms.mean(dim=0)
                mean_r = rms.mean(dim=0)
                cont = (1.0 - torch.sigmoid(dls.mean(dim=0))).clamp(0.0, 1.0)

                imag_states.append(s)
                imag_rews.append(mean_r)
                imag_conts.append(cont)
                imag_conf.append(conf)
                s = torch.clamp(s + mean_dm, -2.5, 2.5)

            # Bootstrap terminal imagined value
            last_v_raw = self.net.get_value(s)
            last_v = last_v_raw[0] if isinstance(last_v_raw, tuple) else last_v_raw
            targets = [torch.zeros_like(last_v) for _ in range(self.imagination_horizon)]
            ret = last_v
            for t in reversed(range(self.imagination_horizon)):
                ret = imag_rews[t] + self.gamma * imag_conts[t] * ret
                targets[t] = ret

        # Auxiliary imagined value alignment loss (confidence-weighted)
        all_s = torch.cat(imag_states, dim=0)
        all_t = torch.cat(targets, dim=0)
        all_c = torch.cat(imag_conf, dim=0)
        v_raw = self.net.get_value(all_s)
        v_pred = v_raw[0] if isinstance(v_raw, tuple) else v_raw
        imag_v_loss = (all_c * F.smooth_l1_loss(v_pred, all_t, reduction="none")).sum() / (all_c.sum() + 1e-6)
        return dyn_loss_val, imag_v_loss

    def train(
        self,
        env_fn: Callable[[], gym.Env],
        total_steps: int,
        num_envs: int = 16,
        seed: int = 0,
        logger: MetricLogger | None = None,
        log_interval: int = 5000,
        checkpoint_cb: Callable[[int, "DreamCurioPPOAgent"], None] | None = None,
    ) -> dict[str, float]:
        vec = SyncVecEnv([env_fn for _ in range(num_envs)])
        obs = vec.reset(seed=seed)
        buf = RolloutBuffer(
            self.n_steps,
            num_envs,
            self.obs_dim,
            self.act_dim,
            continuous=self.continuous,
            dual_intrinsic=self.use_rnd,
        )
        dones = np.zeros(num_envs, dtype=np.float32)
        step = 0
        next_log = log_interval
        total_updates = max(1, total_steps // (self.n_steps * num_envs))
        update_idx = 0
        int_ep_ret = np.zeros(num_envs, dtype=np.float64)
        best_rolling_ret = -1e9
        plateau_updates = 0
        beta_int = self.int_coef_init if self.use_rnd else 0.0

        # Warm up observation normalization briefly
        self.obs_rms.update(obs)
        dyn_loss_val = 0.0
        rnd_loss_val = 0.0

        while step < total_steps:
            update_idx += 1
            frac = max(0.05, 1.0 - (update_idx - 1) / max(total_updates, 1))
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.lr * frac

            # Adaptive progress-modulated intrinsic exploration schedule
            if self.use_rnd and self.use_adaptive_beta:
                win_r = float(np.mean(vec.recent_wins)) if len(vec.recent_wins) >= 10 else 0.0
                mean_r = float(np.mean(vec.recent_returns)) if len(vec.recent_returns) >= 10 else -1e9
                if mean_r > best_rolling_ret + 1.0:
                    best_rolling_ret = mean_r
                    plateau_updates = 0
                else:
                    plateau_updates += 1
                # Keep curiosity bounded so extrinsic rewards always dominate once discovered
                plateau_boost = min(1.25, 1.0 + 0.02 * plateau_updates)
                exploit_anneal = max(0.05, 1.0 - 0.90 * win_r)
                beta_int = min(0.45, self.int_coef_init * plateau_boost * exploit_anneal * max(0.20, frac))
            elif self.use_rnd:
                beta_int = min(0.45, self.int_coef_init * max(0.15, frac))

            buf.reset()
            next_obs_hist = np.zeros((self.n_steps, num_envs, self.obs_dim), dtype=np.float32)
            term_hist = np.zeros((self.n_steps, num_envs), dtype=np.float32)

            for t in range(self.n_steps):
                o_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    act_t, lp_t, _, v_out = self.net.get_action_and_value(o_t)
                if self.use_rnd:
                    assert isinstance(v_out, tuple)
                    v_ext_np = v_out[0].cpu().numpy()
                    v_int_np = v_out[1].cpu().numpy()
                else:
                    assert isinstance(v_out, torch.Tensor)
                    v_ext_np = v_out.cpu().numpy()
                    v_int_np = None

                act_np = act_t.cpu().numpy()
                env_act = np.clip(act_np, -1.0, 1.0) if self.continuous else act_np
                next_obs, rews, terms, truncs, infos = vec.step(env_act)

                real_next = np.stack([infos[i].get("terminal_obs", next_obs[i]) for i in range(num_envs)])
                next_obs_hist[t] = real_next
                term_hist[t] = terms.astype(np.float32)

                # Compute RND intrinsic novelty reward on next_obs
                int_r_np: np.ndarray | None = None
                if self.use_rnd and self.rnd is not None:
                    self.obs_rms.update(real_next)
                    norm_next = self.obs_rms.normalize(real_next)
                    with torch.no_grad():
                        raw_int = self.rnd.intrinsic_reward(
                            torch.as_tensor(norm_next, dtype=torch.float32, device=self.device)
                        ).cpu().numpy()
                    int_ep_ret = self.gamma_int * int_ep_ret + raw_int
                    self.int_ret_rms.update(int_ep_ret)
                    int_r_np = np.clip(raw_int / (np.sqrt(self.int_ret_rms.var) + 1e-6), 0.0, 5.0).astype(np.float32)

                buf.add(obs, act_np, lp_t.cpu().numpy(), rews, dones, v_ext_np, int_r_np, v_int_np)
                obs = next_obs
                dones = (terms | truncs).astype(np.float32)
                step += num_envs
                if checkpoint_cb is not None:
                    checkpoint_cb(step, self)

            with torch.no_grad():
                last_v_out = self.net.get_value(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
            if self.use_rnd:
                assert isinstance(last_v_out, tuple)
                last_ve, last_vi = last_v_out[0].cpu().numpy(), last_v_out[1].cpu().numpy()
            else:
                assert isinstance(last_v_out, torch.Tensor)
                last_ve, last_vi = last_v_out.cpu().numpy(), None

            buf.compute_gae(
                last_ve,
                dones,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                last_int_values=last_vi,
                gamma_int=self.gamma_int,
            )
            data = buf.get_flat(self.device)

            # Train RND predictor on normalized visited states (25% random subsample avoids instant collapse)
            if self.use_rnd and self.rnd is not None and self.rnd_opt is not None:
                flat_next = next_obs_hist.reshape(-1, self.obs_dim)
                sub = np.random.choice(len(flat_next), size=max(64, len(flat_next) // 4), replace=False)
                norm_sub = torch.as_tensor(self.obs_rms.normalize(flat_next[sub]), dtype=torch.float32, device=self.device)
                pred_f, targ_f = self.rnd(norm_sub)
                rnd_loss = 0.5 * (pred_f - targ_f).pow(2).mean()
                self.rnd_opt.zero_grad()
                rnd_loss.backward()
                nn.utils.clip_grad_norm_(self.rnd.predictor.parameters(), 1.0)
                self.rnd_opt.step()
                rnd_loss_val = float(rnd_loss.item())

            # Compute uncertainty-filtered world-model imagination loss
            imag_v_loss_t = torch.tensor(0.0, device=self.device)
            if self.use_imagination:
                rew_flat = torch.as_tensor(buf.rewards.reshape(-1), device=self.device)
                next_flat = torch.as_tensor(next_obs_hist.reshape(-1, self.obs_dim), device=self.device)
                term_flat = torch.as_tensor(term_hist.reshape(-1), device=self.device)
                dyn_loss_val, imag_v_loss_t = self._fit_dynamics_and_imagine(
                    data["obs"], data["actions"], rew_flat, next_flat, term_flat
                )

            # Combined normalized extrinsic + intrinsic advantages
            ext_adv = (data["advantages"] - data["advantages"].mean()) / (data["advantages"].std() + 1e-8)
            if self.use_rnd:
                int_adv = (data["int_advantages"] - data["int_advantages"].mean()) / (data["int_advantages"].std() + 1e-8)
                total_adv = ext_adv + beta_int * int_adv
            else:
                total_adv = ext_adv

            batch_n = self.n_steps * num_envs
            inds = np.arange(batch_n)
            for ep_i in range(self.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_n, self.minibatch_size):
                    mb = inds[start : start + self.minibatch_size]
                    _, new_lp, ent, new_v_out = self.net.get_action_and_value(data["obs"][mb], action=data["actions"][mb])
                    ratio = (new_lp - data["log_probs"][mb]).exp()
                    mb_adv = total_adv[mb]

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    if self.use_rnd:
                        assert isinstance(new_v_out, tuple)
                        new_ve, new_vi = new_v_out
                        v_loss_e = F.mse_loss(new_ve, data["returns"][mb])
                        v_loss_i = F.mse_loss(new_vi, data["int_returns"][mb])
                        v_loss = 0.5 * (v_loss_e + v_loss_i)
                    else:
                        assert isinstance(new_v_out, torch.Tensor)
                        v_loss = 0.5 * F.mse_loss(new_v_out, data["returns"][mb])

                    loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * ent.mean()
                    # Apply uncertainty-filtered imagination critic regularization once per update
                    if self.use_imagination and ep_i == 0 and start == 0:
                        loss = loss + self.imagination_coef * imag_v_loss_t

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                    self.optimizer.step()

            if logger is not None and (step >= next_log or step >= total_steps):
                mean_r = float(np.mean(vec.recent_returns)) if vec.recent_returns else 0.0
                win_r = float(np.mean(vec.recent_wins)) if vec.recent_wins else 0.0
                logger.log(
                    step,
                    mean_return=mean_r,
                    win_rate=win_r,
                    beta_int=beta_int,
                    rnd_loss=rnd_loss_val,
                    dyn_loss=dyn_loss_val,
                )
                next_log += log_interval

        return {
            "final_mean_return": float(np.mean(vec.recent_returns)) if vec.recent_returns else 0.0,
            "final_win_rate": float(np.mean(vec.recent_wins)) if vec.recent_wins else 0.0,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"net": self.net.state_dict()}
        if self.rnd is not None:
            payload["rnd"] = self.rnd.state_dict()
        if self.dyn_ensemble is not None:
            payload["dyn_ensemble"] = self.dyn_ensemble.state_dict()
        torch.save(payload, path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(ckpt["net"])
        if self.rnd is not None and "rnd" in ckpt:
            self.rnd.load_state_dict(ckpt["rnd"])
        if self.dyn_ensemble is not None and "dyn_ensemble" in ckpt:
            self.dyn_ensemble.load_state_dict(ckpt["dyn_ensemble"])
