"""Stochastic Cliff-Dungeon: contrasts Q-Learning (cliff edge) vs SARSA (safe bridge) vs Dyna-Q."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class StochasticCliffDungeonEnv(gym.Env):
    """12x6 stochastic gridworld with molten lava cliff, icy ridge, and safe upper bridge.

    Layout (row 0 = top, row 5 = bottom):
      - Start: (5, 0), Goal: (5, 11) -> +25.0
      - Lava cliff: (5, 1..10) -> -25.0 and episode terminates
      - Slippery Ice Ridge: (4, 1..10) -> 12% chance of slipping DOWN into the lava cliff!
      - Safe Upper Bridge: rows 0..3 -> deterministic stone footing (0% slip)
      - Bonus Treasure Gem: (1, 6) -> +6.0 once per episode (rewards taking the upper safe route!)
    """

    ROWS = 6
    COLS = 12
    START = (5, 0)
    GOAL = (5, 11)
    GEM = (1, 6)

    # Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
    DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))

    def __init__(
        self,
        obs_mode: str = "tabular",
        ice_slip_prob: float = 0.08,
        max_steps: int = 80,
    ) -> None:
        super().__init__()
        self.obs_mode = obs_mode
        self.ice_slip_prob = ice_slip_prob
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(4)

        # Include gem_collected bit in state: 72 * 2 = 144 discrete states
        self.n_states = self.ROWS * self.COLS * 2
        if obs_mode == "tabular":
            self.observation_space = spaces.Discrete(self.n_states)
        elif obs_mode == "vector":
            # One-hot position (72) + normalized (r, c) + gem flag = 75 dims
            self.observation_space = spaces.Box(0.0, 1.0, shape=(75,), dtype=np.float32)
        else:
            raise ValueError(f"Unsupported obs_mode: {obs_mode}")

        self.row, self.col = self.START
        self.gem_collected = False
        self.steps = 0
        self.lava_falls = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        self.row, self.col = self.START
        self.gem_collected = False
        self.steps = 0
        return self._get_obs(), self._get_info()

    def is_lava(self, r: int, c: int) -> bool:
        return r == 5 and 1 <= c <= 10

    def is_ice(self, r: int, c: int) -> bool:
        return r == 4 and 1 <= c <= 10

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self.steps += 1
        a = int(action)

        # Slippery ice ridge directly above lava
        slipped = False
        if self.is_ice(self.row, self.col) and self.np_random.random() < self.ice_slip_prob:
            dr, dc = (1, 0)  # slip downward into lava
            slipped = True
        else:
            dr, dc = self.DELTAS[a]

        nr = int(np.clip(self.row + dr, 0, self.ROWS - 1))
        nc = int(np.clip(self.col + dc, 0, self.COLS - 1))
        self.row, self.col = nr, nc

        reward = -1.0  # classic CliffWalking step cost: lower cliff path is shortest!
        terminated = False

        if not self.gem_collected and (self.row, self.col) == self.GEM:
            self.gem_collected = True
            reward += 2.0

        fell_lava = False
        if self.is_lava(self.row, self.col):
            # Classic Sutton & Barto CliffWalking: heavy lava penalty & respawn at Start
            reward = -25.0
            fell_lava = True
            self.lava_falls += 1
            self.row, self.col = self.START
        elif (self.row, self.col) == self.GOAL:
            reward += 30.0
            terminated = True

        truncated = (not terminated) and (self.steps >= self.max_steps)
        info = self._get_info()
        info["slipped"] = slipped
        info["fell_lava"] = fell_lava
        return self._get_obs(), float(reward), terminated, truncated, info

    def _state_idx(self) -> int:
        base = self.row * self.COLS + self.col
        return base + (72 if self.gem_collected else 0)

    def _get_obs(self) -> Any:
        if self.obs_mode == "tabular":
            return self._state_idx()
        vec = np.zeros(75, dtype=np.float32)
        vec[self.row * self.COLS + self.col] = 1.0
        vec[72] = self.row / (self.ROWS - 1)
        vec[73] = self.col / (self.COLS - 1)
        vec[74] = 1.0 if self.gem_collected else 0.0
        return vec

    def _get_info(self) -> dict[str, Any]:
        return {
            "row": self.row,
            "col": self.col,
            "gem": self.gem_collected,
            "won": (self.row, self.col) == self.GOAL,
            "fell_lava": self.is_lava(self.row, self.col),
            "step": self.steps,
        }
