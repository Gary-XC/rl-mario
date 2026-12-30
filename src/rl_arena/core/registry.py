"""Central Environment & Algorithm Factory Registry for reproducible CLI and suite execution."""

from __future__ import annotations

from typing import Any, Callable

import gymnasium as gym
import torch

from rl_arena.algorithms.actor_critic.a2c import A2CAgent
from rl_arena.algorithms.actor_critic.ppo import PPOAgent
from rl_arena.algorithms.actor_critic.sac import SACAgent
from rl_arena.algorithms.custom.dreamcurio_ppo import DreamCurioPPOAgent
from rl_arena.algorithms.custom.evolution_strategies import OpenAIESAgent
from rl_arena.algorithms.marl.iql import IQLAgent
from rl_arena.algorithms.marl.mappo import IPPOAgent, MAPPOAgent
from rl_arena.algorithms.marl.qmix import QMIXAgent
from rl_arena.algorithms.model_based.dreamer_lite import DreamerLiteAgent
from rl_arena.algorithms.model_based.pets_mpc import PETSMPCAgent
from rl_arena.algorithms.policy_based.reinforce import REINFORCEAgent
from rl_arena.algorithms.tabular.dyna_q import DynaQAgent
from rl_arena.algorithms.tabular.q_learning import TabularQLearningAgent, TileCodedQLearningAgent
from rl_arena.algorithms.tabular.sarsa import TabularSARSAAgent
from rl_arena.algorithms.value_based.dqn import DQNAgent
from rl_arena.algorithms.value_based.rainbow_lite import RainbowLiteAgent
from rl_arena.envs.marl_arena.env import SwitchCoinArenaEnv
from rl_arena.envs.rocket_lander.env import RocketLanderDiscreteWrapper, RocketLanderEnv
from rl_arena.envs.sparse_swingup.env import LowBudgetSwingUpEnv
from rl_arena.envs.stochastic_grid.env import StochasticCliffDungeonEnv
from rl_arena.envs.super_rl_bros.env import SuperRLBrosEnv

TABULAR_ALGOS = {"q_learning", "sarsa", "expected_sarsa", "dyna_q", "dyna_q_plus"}
DISCRETE_ONLY_ALGOS = {"q_learning", "sarsa", "expected_sarsa", "dyna_q", "dyna_q_plus", "tile_q", "dqn", "rainbow_lite"}
MARL_ALGOS = {"iql", "ippo", "mappo", "qmix"}


def make_env_fn(env_id: str, algo_id: str) -> Callable[[], Any]:
    """Return a zero-argument factory producing the appropriately wrapped environment for algo_id."""
    if env_id == "super_rl_bros_1_1":
        mode = "tabular" if algo_id in TABULAR_ALGOS else "vector"
        return lambda: SuperRLBrosEnv(level_name="world_1_1", obs_mode=mode)
    if env_id == "super_rl_bros_1_2":
        mode = "tabular" if algo_id in TABULAR_ALGOS else "vector"
        return lambda: SuperRLBrosEnv(level_name="world_1_2", obs_mode=mode)
    if env_id == "super_rl_bros_1_3":
        mode = "tabular" if algo_id in TABULAR_ALGOS else "vector"
        return lambda: SuperRLBrosEnv(level_name="world_1_3", obs_mode=mode)
    if env_id == "cliff_dungeon":
        mode = "tabular" if algo_id in TABULAR_ALGOS else "vector"
        return lambda: StochasticCliffDungeonEnv(obs_mode=mode)
    if env_id == "rocket_lander":
        if algo_id in DISCRETE_ONLY_ALGOS:
            return lambda: RocketLanderDiscreteWrapper(RocketLanderEnv())
        return lambda: RocketLanderEnv()
    if env_id == "swingup":
        return lambda: LowBudgetSwingUpEnv()
    if env_id == "marl_arena":
        return lambda: SwitchCoinArenaEnv()
    raise ValueError(f"Unknown env_id: {env_id}")


def make_agent(
    env_id: str,
    algo_id: str,
    device: torch.device | None = None,
    overrides: dict[str, Any] | None = None,
) -> Any:
    """Instantiate an algorithm configured cleanly for the target environment's observation & action spaces."""
    kw = dict(overrides or {})
    if env_id == "marl_arena":
        env = SwitchCoinArenaEnv()
        common = dict(
            n_agents=env.N_AGENTS,
            obs_dim=env.obs_dim,
            state_dim=env.state_dim,
            act_dim=env.ACT_DIM,
            device=device,
        )
        common.update(kw)
        if algo_id == "iql":
            return IQLAgent(**common)
        if algo_id == "ippo":
            return IPPOAgent(**common)
        if algo_id == "mappo":
            return MAPPOAgent(**common)
        if algo_id == "qmix":
            return QMIXAgent(**common)
        raise ValueError(f"Unsupported MARL algo: {algo_id}")

    sample_env: gym.Env = make_env_fn(env_id, algo_id)()
    obs_space = sample_env.observation_space
    act_space = sample_env.action_space
    continuous = isinstance(act_space, gym.spaces.Box)

    if algo_id in TABULAR_ALGOS:
        assert isinstance(obs_space, gym.spaces.Discrete) and isinstance(act_space, gym.spaces.Discrete)
        n_s, n_a = int(obs_space.n), int(act_space.n)
        if algo_id == "q_learning":
            return TabularQLearningAgent(n_s, n_a, **kw)
        if algo_id == "sarsa":
            return TabularSARSAAgent(n_s, n_a, expected=False, **kw)
        if algo_id == "expected_sarsa":
            return TabularSARSAAgent(n_s, n_a, expected=True, **kw)
        if algo_id == "dyna_q":
            return DynaQAgent(n_s, n_a, plus=False, **kw)
        if algo_id == "dyna_q_plus":
            return DynaQAgent(n_s, n_a, plus=True, **kw)

    obs_dim = int(obs_space.shape[0])
    act_dim = int(act_space.shape[0]) if continuous else int(act_space.n)

    if algo_id == "tile_q":
        return TileCodedQLearningAgent(obs_dim, act_dim, **kw)
    if algo_id == "dqn":
        return DQNAgent(obs_dim, act_dim, device=device, **kw)
    if algo_id == "rainbow_lite":
        return RainbowLiteAgent(obs_dim, act_dim, device=device, **kw)
    if algo_id == "reinforce":
        return REINFORCEAgent(obs_dim, act_dim, continuous=continuous, device=device, **kw)
    if algo_id == "a2c":
        return A2CAgent(obs_dim, act_dim, continuous=continuous, device=device, **kw)
    if algo_id == "ppo":
        return PPOAgent(obs_dim, act_dim, continuous=continuous, device=device, **kw)
    if algo_id == "sac":
        return SACAgent(obs_dim, act_dim, continuous=continuous, device=device, **kw)
    if algo_id == "pets_mpc":
        return PETSMPCAgent(obs_dim, act_dim, device=device, **kw)
    if algo_id == "dreamer_lite":
        return DreamerLiteAgent(obs_dim, act_dim, continuous=continuous, device=device, **kw)
    if algo_id == "es":
        return OpenAIESAgent(obs_dim, act_dim, continuous=continuous, **kw)
    if algo_id == "dreamcurio_ppo":
        return DreamCurioPPOAgent(
            obs_dim, act_dim, continuous=continuous,
            use_rnd=True, use_imagination=True, use_adaptive_beta=True,
            algo_id="dreamcurio_ppo", device=device, **kw,
        )
    if algo_id == "ppo_rnd":
        return DreamCurioPPOAgent(
            obs_dim, act_dim, continuous=continuous,
            use_rnd=True, use_imagination=False, use_adaptive_beta=False,
            algo_id="ppo_rnd", device=device, **kw,
        )
    if algo_id == "ppo_imagination":
        return DreamCurioPPOAgent(
            obs_dim, act_dim, continuous=continuous,
            use_rnd=False, use_imagination=True, use_adaptive_beta=False,
            algo_id="ppo_imagination", device=device, **kw,
        )

    raise ValueError(f"Unknown algo_id: {algo_id}")
