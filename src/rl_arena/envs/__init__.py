"""Benchmark environments for RL-Arena."""

from rl_arena.envs.marl_arena.env import SwitchCoinArenaEnv
from rl_arena.envs.rocket_lander.env import RocketLanderDiscreteWrapper, RocketLanderEnv
from rl_arena.envs.sparse_swingup.env import LowBudgetSwingUpEnv
from rl_arena.envs.stochastic_grid.env import StochasticCliffDungeonEnv
from rl_arena.envs.super_rl_bros.env import SuperRLBrosEnv

__all__ = [
    "SuperRLBrosEnv",
    "StochasticCliffDungeonEnv",
    "RocketLanderEnv",
    "RocketLanderDiscreteWrapper",
    "LowBudgetSwingUpEnv",
    "SwitchCoinArenaEnv",
]
