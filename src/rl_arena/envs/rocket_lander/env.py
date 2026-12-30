"""Pure-NumPy 2D Continuous-Control Rocket Lander with wind gusts and discrete wrapper."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class RocketLanderEnv(gym.Env):
    """2D continuous rocket descent & precision pad landing (Box2D-free, 10k+ FPS).

    State (8-dim normalized):
      [x, y, vx, vy, angle, omega, wind, fuel]
    Continuous Action (2-dim in [-1, 1]):
      a[0] -> main engine throttle mapped to [0, 1]
      a[1] -> attitude/side thruster torque in [-1, 1]
    """

    DT = 0.04
    GRAVITY = 1.35
    MAIN_POWER = 2.85
    SIDE_TORQUE = 3.2
    SIDE_PUSH = 0.35
    PAD_HALF_W = 0.28
    MAX_X = 1.5
    MAX_Y = 2.2

    def __init__(self, wind_strength: float = 0.16, max_steps: int = 260) -> None:
        super().__init__()
        self.wind_strength = wind_strength
        self.max_steps = max_steps
        self.observation_space = spaces.Box(-3.0, 3.0, shape=(8,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self._init_state()

    def _init_state(self) -> None:
        self.x = 0.0
        self.y = 1.65
        self.vx = 0.0
        self.vy = 0.0
        self.angle = 0.0
        self.omega = 0.0
        self.fuel = 1.0
        self.wind_phase = 0.0
        self.wind = 0.0
        self.last_main = 0.0
        self.last_side = 0.0
        self.steps = 0
        self.landed = False
        self.crashed = False
        self.prev_shaping = 0.0

    def _potential(self) -> float:
        dist = math.sqrt(self.x * self.x + self.y * self.y)
        speed = math.sqrt(self.vx * self.vx + self.vy * self.vy)
        return -18.0 * dist - 8.5 * speed - 10.0 * abs(self.angle)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.x = float(self.np_random.uniform(-0.65, 0.65))
        self.y = 1.65 + float(self.np_random.uniform(-0.08, 0.08))
        self.vx = float(self.np_random.uniform(-0.22, 0.22))
        self.vy = float(self.np_random.uniform(-0.12, 0.05))
        self.angle = float(self.np_random.uniform(-0.22, 0.22))
        self.omega = float(self.np_random.uniform(-0.15, 0.15))
        self.fuel = 1.0
        self.wind_phase = float(self.np_random.uniform(0.0, 2.0 * math.pi))
        self.wind = self.wind_strength * math.sin(self.wind_phase)
        self.last_main = 0.0
        self.last_side = 0.0
        self.steps = 0
        self.landed = False
        self.crashed = False
        self.prev_shaping = self._potential()
        return self._get_obs(), self._get_info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        main_throttle = float(0.5 * (act[0] + 1.0)) if self.fuel > 0.0 else 0.0
        side_cmd = float(act[1]) if self.fuel > 0.0 else 0.0

        self.last_main = main_throttle
        self.last_side = side_cmd

        # Smooth wind gust
        self.steps += 1
        self.wind = self.wind_strength * math.sin(self.wind_phase + self.steps * 0.06)

        # Fuel usage
        fuel_burn = 0.0055 * main_throttle + 0.0012 * abs(side_cmd)
        self.fuel = max(0.0, self.fuel - fuel_burn)

        # Rigid body dynamics (angle=0 is upright; positive angle tilts right/clockwise)
        ax = self.MAIN_POWER * main_throttle * math.sin(self.angle) + self.SIDE_PUSH * side_cmd + self.wind
        ay = self.MAIN_POWER * main_throttle * math.cos(self.angle) - self.GRAVITY
        alpha = self.SIDE_TORQUE * side_cmd - 0.35 * self.omega

        self.vx += ax * self.DT
        self.vy += ay * self.DT
        self.x += self.vx * self.DT
        self.y += self.vy * self.DT
        self.omega += alpha * self.DT
        self.angle += self.omega * self.DT

        # Potential shaping reward
        shaping = self._potential()
        reward = (shaping - self.prev_shaping) - 0.04 * main_throttle - 0.01 * abs(side_cmd)
        self.prev_shaping = shaping

        terminated = False
        # Out of bounds or flipped upside down
        if abs(self.x) > self.MAX_X or self.y > self.MAX_Y or abs(self.angle) > 1.35:
            self.crashed = True
            reward -= 60.0
            terminated = True
        elif self.y <= 0.0:
            self.y = 0.0
            on_pad = abs(self.x) <= self.PAD_HALF_W
            soft = abs(self.vy) <= 0.42 and abs(self.vx) <= 0.35 and abs(self.angle) <= 0.28
            if on_pad and soft:
                self.landed = True
                precision = 1.0 - abs(self.x) / self.PAD_HALF_W
                softness = 1.0 - min(1.0, abs(self.vy) / 0.42)
                reward += 85.0 + 25.0 * precision + 15.0 * softness + 10.0 * self.fuel
            else:
                self.crashed = True
                reward -= 45.0 + 15.0 * min(2.0, abs(self.vy))
            terminated = True

        truncated = (not terminated) and (self.steps >= self.max_steps)
        return self._get_obs(), float(reward), terminated, truncated, self._get_info()

    def _get_obs(self) -> np.ndarray:
        return np.array(
            [
                self.x / self.MAX_X,
                self.y / self.MAX_Y,
                np.clip(self.vx / 2.0, -2.0, 2.0),
                np.clip(self.vy / 2.0, -2.0, 2.0),
                np.clip(self.angle / 1.5, -2.0, 2.0),
                np.clip(self.omega / 3.0, -2.0, 2.0),
                self.wind / max(self.wind_strength, 1e-3),
                self.fuel,
            ],
            dtype=np.float32,
        )

    def _get_info(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "vx": self.vx,
            "vy": self.vy,
            "angle": self.angle,
            "main": self.last_main,
            "side": self.last_side,
            "fuel": self.fuel,
            "landed": self.landed,
            "crashed": self.crashed,
            "won": self.landed,
            "step": self.steps,
        }


class RocketLanderDiscreteWrapper(gym.ActionWrapper):
    """Discretizes RocketLanderEnv into 9 bang-bang thruster combos for DQN / Tile-Coded Q."""

    ACTION_MAP = np.array(
        [
            [-1.0, 0.0],   # coast
            [0.0, 0.0],    # half main
            [1.0, 0.0],    # full main
            [-1.0, -1.0],  # left torque
            [-1.0, 1.0],   # right torque
            [0.2, -0.8],   # hover + left
            [0.2, 0.8],    # hover + right
            [1.0, -0.7],   # full + left
            [1.0, 0.7],    # full + right
        ],
        dtype=np.float32,
    )

    def __init__(self, env: RocketLanderEnv | None = None) -> None:
        super().__init__(env or RocketLanderEnv())
        self.action_space = spaces.Discrete(len(self.ACTION_MAP))

    def action(self, act: int) -> np.ndarray:
        return self.ACTION_MAP[int(act)]
