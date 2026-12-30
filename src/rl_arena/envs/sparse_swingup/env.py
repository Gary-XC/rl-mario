"""Low-Budget Pendulum / Cart-Pendulum Swing-Up (15,000-step Model-Based showcase)."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class LowBudgetSwingUpEnv(gym.Env):
    """Smooth nonlinear inverted-pendulum swing-up evaluated under a tight interaction budget.

    Starts hanging straight down (theta = pi). The agent must pump energy via continuous torque
    u in [-1, 1] and stabilize upright (theta = 0) within 200 steps.
    State (4-dim): [cos(theta), sin(theta), theta_dot / 8.0, prev_u]
    """

    DT = 0.05
    G = 9.81
    L = 1.0
    M = 1.0
    MAX_TORQUE = 3.2
    MAX_SPEED = 8.0

    def __init__(self, max_steps: int = 200) -> None:
        super().__init__()
        self.max_steps = max_steps
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.theta = math.pi
        self.theta_dot = 0.0
        self.prev_u = 0.0
        self.steps = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.theta = math.pi + float(self.np_random.uniform(-0.2, 0.2))
        self.theta_dot = float(self.np_random.uniform(-0.2, 0.2))
        self.prev_u = 0.0
        self.steps = 0
        return self._get_obs(), self._get_info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        u = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], -1.0, 1.0))
        torque = u * self.MAX_TORQUE

        # RK2 midpoint integration for smooth, learnable analytical dynamics
        def deriv(th: float, thd: float) -> tuple[float, float]:
            acc = (3.0 * self.G / (2.0 * self.L)) * math.sin(th) + (3.0 / (self.M * self.L * self.L)) * torque - 0.08 * thd
            return thd, acc

        k1_th, k1_thd = deriv(self.theta, self.theta_dot)
        k2_th, k2_thd = deriv(self.theta + 0.5 * self.DT * k1_th, self.theta_dot + 0.5 * self.DT * k1_thd)
        self.theta = ((self.theta + self.DT * k2_th + math.pi) % (2.0 * math.pi)) - math.pi
        self.theta_dot = float(np.clip(self.theta_dot + self.DT * k2_thd, -self.MAX_SPEED, self.MAX_SPEED))
        self.prev_u = u
        self.steps += 1

        # Smooth reward in [-0.15, 1.0]: +1 when balanced upright with minimal torque
        upright = 0.5 * (1.0 + math.cos(self.theta))
        reward = upright - 0.02 * (self.theta_dot ** 2) * 0.1 - 0.04 * (u ** 2)
        if upright > 0.92 and abs(self.theta_dot) < 1.2:
            reward += 0.35

        terminated = False
        truncated = self.steps >= self.max_steps
        return self._get_obs(), float(reward), terminated, truncated, self._get_info()

    def _get_obs(self) -> np.ndarray:
        return np.array(
            [
                math.cos(self.theta),
                math.sin(self.theta),
                self.theta_dot / self.MAX_SPEED,
                self.prev_u,
            ],
            dtype=np.float32,
        )

    def _get_info(self) -> dict[str, Any]:
        return {
            "theta": self.theta,
            "theta_dot": self.theta_dot,
            "upright": 0.5 * (1.0 + math.cos(self.theta)),
            "won": math.cos(self.theta) > 0.9,
            "step": self.steps,
        }
