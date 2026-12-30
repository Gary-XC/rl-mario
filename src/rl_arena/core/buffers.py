"""Replay buffers, prioritized experience replay (SumTree), and vectorized GAE rollout buffers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch


class ReplayBuffer:
    """Fast pre-allocated ring buffer for off-policy algorithms (DQN, SAC, Model-Based)."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int = 1,
        continuous: bool = False,
    ) -> None:
        self.capacity = capacity
        self.continuous = continuous
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        if continuous:
            self.actions = np.zeros((capacity, act_dim), dtype=np.float32)
        else:
            self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray | int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_batch(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        n = obs.shape[0]
        for i in range(n):
            self.add(obs[i], actions[i], float(rewards[i]), next_obs[i], bool(dones[i]))

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[idx], device=device),
            "actions": torch.as_tensor(self.actions[idx], device=device),
            "rewards": torch.as_tensor(self.rewards[idx], device=device),
            "next_obs": torch.as_tensor(self.next_obs[idx], device=device),
            "dones": torch.as_tensor(self.dones[idx], device=device),
        }

    def __len__(self) -> int:
        return self.size


class SumTree:
    """Binary segment tree for O(log N) prioritized sampling."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity, dtype=np.float64)
        self.ptr = 0
        self.size = 0

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def update(self, data_idx: int, priority: float) -> None:
        idx = data_idx + self.capacity
        self.tree[idx] = priority
        idx //= 2
        while idx >= 1:
            self.tree[idx] = self.tree[2 * idx] + self.tree[2 * idx + 1]
            idx //= 2

    def add(self, priority: float) -> int:
        data_idx = self.ptr
        self.update(data_idx, priority)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return data_idx

    def sample(self, value: float) -> tuple[int, float]:
        idx = 1
        while idx < self.capacity:
            left = 2 * idx
            if value <= self.tree[left] or self.tree[left + 1] == 0.0:
                idx = left
            else:
                value -= self.tree[left]
                idx = left + 1
        data_idx = idx - self.capacity
        return data_idx, float(self.tree[idx])


class PrioritizedReplayBuffer:
    """Proportional Prioritized Experience Replay with n-step return support (Rainbow-lite)."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100_000,
        n_step: int = 3,
        gamma: float = 0.99,
        num_envs: int = 1,
    ) -> None:
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = max(beta_frames, 1)
        self.n_step = n_step
        self.gamma = gamma
        self.eps = 1e-5
        self.max_priority = 1.0
        self.frame = 0

        self.tree = SumTree(capacity)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
        self._nstep_deques: list[deque[tuple[np.ndarray, int, float, np.ndarray, bool]]] = [
            deque(maxlen=n_step) for _ in range(num_envs)
        ]

    def _push_raw(
        self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool
    ) -> None:
        idx = self.tree.add(self.max_priority ** self.alpha)
        self.obs[idx] = obs
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_obs[idx] = next_obs
        self.dones[idx] = float(done)

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        env_idx: int = 0,
    ) -> None:
        if self.n_step <= 1:
            self._push_raw(obs, action, reward, next_obs, done)
            return

        buf = self._nstep_deques[env_idx]
        buf.append((obs, action, reward, next_obs, done))
        if len(buf) == self.n_step:
            r_n = 0.0
            for i, (_, _, r_i, _, d_i) in enumerate(buf):
                r_n += (self.gamma ** i) * r_i
                if d_i:
                    self._push_raw(buf[0][0], buf[0][1], r_n, buf[i][3], True)
                    break
            else:
                self._push_raw(buf[0][0], buf[0][1], r_n, buf[-1][3], buf[-1][4])

        if done:
            # Flush remaining partial n-step transitions at episode end
            while len(buf) > 1:
                buf.popleft()
                r_n = 0.0
                for i, (_, _, r_i, _, _) in enumerate(buf):
                    r_n += (self.gamma ** i) * r_i
                self._push_raw(buf[0][0], buf[0][1], r_n, buf[-1][3], True)
            buf.clear()

    @property
    def beta(self) -> float:
        return min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor | np.ndarray]:
        self.frame += 1
        indices = np.zeros(batch_size, dtype=np.int64)
        priorities = np.zeros(batch_size, dtype=np.float64)
        total = max(self.tree.total, 1e-8)
        segment = total / batch_size

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            v = np.random.uniform(a, b)
            idx, prio = self.tree.sample(v)
            indices[i] = idx
            priorities[i] = max(prio, 1e-8)

        probs = priorities / total
        weights = (self.tree.size * probs) ** (-self.beta)
        weights /= weights.max() + 1e-8

        return {
            "obs": torch.as_tensor(self.obs[indices], device=device),
            "actions": torch.as_tensor(self.actions[indices], device=device),
            "rewards": torch.as_tensor(self.rewards[indices], device=device),
            "next_obs": torch.as_tensor(self.next_obs[indices], device=device),
            "dones": torch.as_tensor(self.dones[indices], device=device),
            "weights": torch.as_tensor(weights, dtype=torch.float32, device=device),
            "indices": indices,
        }

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        for idx, err in zip(indices, td_errors):
            prio = float(abs(err) + self.eps)
            self.max_priority = max(self.max_priority, prio)
            self.tree.update(int(idx), prio ** self.alpha)

    def __len__(self) -> int:
        return self.tree.size


class RolloutBuffer:
    """Vectorized on-policy rollout buffer supporting GAE and optional dual intrinsic rewards."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        obs_dim: int,
        act_dim: int,
        continuous: bool = False,
        dual_intrinsic: bool = False,
    ) -> None:
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.continuous = continuous
        self.dual_intrinsic = dual_intrinsic

        self.obs = np.zeros((num_steps, num_envs, obs_dim), dtype=np.float32)
        if continuous:
            self.actions = np.zeros((num_steps, num_envs, act_dim), dtype=np.float32)
        else:
            self.actions = np.zeros((num_steps, num_envs), dtype=np.int64)
        self.log_probs = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.rewards = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.dones = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.values = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.advantages = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.returns = np.zeros((num_steps, num_envs), dtype=np.float32)

        if dual_intrinsic:
            self.int_rewards = np.zeros((num_steps, num_envs), dtype=np.float32)
            self.int_values = np.zeros((num_steps, num_envs), dtype=np.float32)
            self.int_advantages = np.zeros((num_steps, num_envs), dtype=np.float32)
            self.int_returns = np.zeros((num_steps, num_envs), dtype=np.float32)

        self.step = 0

    def reset(self) -> None:
        self.step = 0

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
        int_rewards: np.ndarray | None = None,
        int_values: np.ndarray | None = None,
    ) -> None:
        t = self.step
        self.obs[t] = obs
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.rewards[t] = rewards
        self.dones[t] = dones
        self.values[t] = values
        if self.dual_intrinsic and int_rewards is not None and int_values is not None:
            self.int_rewards[t] = int_rewards
            self.int_values[t] = int_values
        self.step += 1

    def compute_gae(
        self,
        last_values: np.ndarray,
        last_dones: np.ndarray,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        last_int_values: np.ndarray | None = None,
        gamma_int: float = 0.999,
    ) -> None:
        last_gae = np.zeros(self.num_envs, dtype=np.float32)
        for t in reversed(range(self.num_steps)):
            if t == self.num_steps - 1:
                next_non_terminal = 1.0 - last_dones
                next_val = last_values
            else:
                next_non_terminal = 1.0 - self.dones[t + 1]
                next_val = self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values

        if self.dual_intrinsic and last_int_values is not None:
            # Non-episodic intrinsic GAE (never truncates exploration value at episode death)
            last_gae_i = np.zeros(self.num_envs, dtype=np.float32)
            for t in reversed(range(self.num_steps)):
                next_val_i = last_int_values if t == self.num_steps - 1 else self.int_values[t + 1]
                delta_i = self.int_rewards[t] + gamma_int * next_val_i - self.int_values[t]
                last_gae_i = delta_i + gamma_int * gae_lambda * last_gae_i
                self.int_advantages[t] = last_gae_i
            self.int_returns = self.int_advantages + self.int_values

    def get_flat(self, device: torch.device) -> dict[str, torch.Tensor]:
        batch = self.num_steps * self.num_envs
        out = {
            "obs": torch.as_tensor(self.obs.reshape(batch, -1), device=device),
            "actions": torch.as_tensor(
                self.actions.reshape(batch, -1) if self.continuous else self.actions.reshape(batch),
                device=device,
            ),
            "log_probs": torch.as_tensor(self.log_probs.reshape(batch), device=device),
            "values": torch.as_tensor(self.values.reshape(batch), device=device),
            "advantages": torch.as_tensor(self.advantages.reshape(batch), device=device),
            "returns": torch.as_tensor(self.returns.reshape(batch), device=device),
        }
        if self.dual_intrinsic:
            out["int_values"] = torch.as_tensor(self.int_values.reshape(batch), device=device)
            out["int_advantages"] = torch.as_tensor(self.int_advantages.reshape(batch), device=device)
            out["int_returns"] = torch.as_tensor(self.int_returns.reshape(batch), device=device)
        return out


@dataclass
class MARLTransition:
    """Single joint step across all agents for QMIX / IQL replay."""

    obs: np.ndarray  # [N, obs_dim]
    state: np.ndarray  # [state_dim]
    actions: np.ndarray  # [N]
    reward: float  # shared team reward (or [N] for IQL)
    rewards_per_agent: np.ndarray  # [N]
    next_obs: np.ndarray  # [N, obs_dim]
    next_state: np.ndarray  # [state_dim]
    done: bool


class MARLReplayBuffer:
    """Joint multi-agent replay buffer for QMIX and IQL."""

    def __init__(self, capacity: int, n_agents: int, obs_dim: int, state_dim: int) -> None:
        self.capacity = capacity
        self.n_agents = n_agents
        self.obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, n_agents), dtype=np.int64)
        self.team_rewards = np.zeros((capacity,), dtype=np.float32)
        self.agent_rewards = np.zeros((capacity, n_agents), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, tr: MARLTransition) -> None:
        i = self.ptr
        self.obs[i] = tr.obs
        self.next_obs[i] = tr.next_obs
        self.states[i] = tr.state
        self.next_states[i] = tr.next_state
        self.actions[i] = tr.actions
        self.team_rewards[i] = tr.reward
        self.agent_rewards[i] = tr.rewards_per_agent
        self.dones[i] = float(tr.done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[idx], device=device),
            "next_obs": torch.as_tensor(self.next_obs[idx], device=device),
            "states": torch.as_tensor(self.states[idx], device=device),
            "next_states": torch.as_tensor(self.next_states[idx], device=device),
            "actions": torch.as_tensor(self.actions[idx], device=device),
            "team_rewards": torch.as_tensor(self.team_rewards[idx], device=device),
            "agent_rewards": torch.as_tensor(self.agent_rewards[idx], device=device),
            "dones": torch.as_tensor(self.dones[idx], device=device),
        }

    def __len__(self) -> int:
        return self.size
