"""Unit tests for all 5 benchmark environments: API conformance, physics invariants, and determinism."""

from __future__ import annotations

import numpy as np
import pytest

from rl_arena.envs.marl_arena.env import SwitchCoinArenaEnv
from rl_arena.envs.rocket_lander.env import RocketLanderDiscreteWrapper, RocketLanderEnv
from rl_arena.envs.sparse_swingup.env import LowBudgetSwingUpEnv
from rl_arena.envs.stochastic_grid.env import StochasticCliffDungeonEnv
from rl_arena.envs.super_rl_bros.env import SuperRLBrosEnv


@pytest.mark.parametrize("level_name", ["world_1_1", "world_1_2", "world_1_3"])
@pytest.mark.parametrize("obs_mode", ["vector", "tabular"])
def test_super_rl_bros_api_and_determinism(level_name: str, obs_mode: str) -> None:
    env1 = SuperRLBrosEnv(level_name=level_name, obs_mode=obs_mode)
    env2 = SuperRLBrosEnv(level_name=level_name, obs_mode=obs_mode)
    o1, _ = env1.reset(seed=123)
    o2, _ = env2.reset(seed=123)
    assert env1.observation_space.contains(o1)
    assert np.array_equal(o1, o2)

    # Running right + jumping moves Mario forward deterministically
    for step_i in range(40):
        act = 4 if step_i % 15 == 0 else 2
        no1, r1, t1, tr1, inf1 = env1.step(act)
        no2, r2, t2, tr2, inf2 = env2.step(act)
        assert env1.observation_space.contains(no1)
        assert np.array_equal(no1, no2)
        assert r1 == pytest.approx(r2)
        assert t1 == t2 and tr1 == tr2
        if t1 or tr1:
            break
    assert inf1["x"] > env1.level.spawn_x


def test_super_rl_bros_world_1_3_key_unlocks_gate() -> None:
    env = SuperRLBrosEnv(level_name="world_1_3", obs_mode="vector")
    env.reset(seed=0)
    assert env.state.has_key is False
    # Gate column blocks movement while key is uncollected
    assert env.physics._is_solid(46, 11, has_key=False) is True
    assert env.physics._is_solid(46, 11, has_key=True) is False


def test_super_rl_bros_no_constant_action_clears_world_1_1() -> None:
    """Verify genuine jump-timing is required: no single constant action can clear World 1-1."""
    for const_act in range(7):
        env = SuperRLBrosEnv(level_name="world_1_1", obs_mode="vector")
        env.reset(seed=42)
        info = {"won": False, "progress": 0.0}
        while True:
            _, _, term, trunc, info = env.step(const_act)
            if term or trunc:
                break
        assert info["won"] is False, f"Constant action {const_act} trivially cleared World 1-1!"
        assert info["progress"] < 0.30, f"Constant action {const_act} progressed too far: {info['progress']:.2f}"


@pytest.mark.parametrize("obs_mode", ["tabular", "vector"])
def test_stochastic_cliff_dungeon_invariants(obs_mode: str) -> None:
    env = StochasticCliffDungeonEnv(obs_mode=obs_mode, ice_slip_prob=0.0)
    obs, _ = env.reset(seed=7)
    assert env.observation_space.contains(obs)
    # Moving right from (5, 0) steps directly into lava at (5, 1) -> -25 and resets to Start
    _, r, term, _, info = env.step(1)
    assert term is False
    assert info["fell_lava"] is True
    assert (info["row"], info["col"]) == env.START
    assert r == pytest.approx(-25.0)


def test_rocket_lander_continuous_and_discrete() -> None:
    env = RocketLanderEnv()
    obs, _ = env.reset(seed=9)
    assert env.observation_space.contains(obs)
    for _ in range(30):
        obs, r, term, trunc, info = env.step(np.array([0.4, 0.0], dtype=np.float32))
        assert np.all(np.isfinite(obs))
        assert np.isfinite(r)
        if term or trunc:
            break

    wenv = RocketLanderDiscreteWrapper()
    obs, _ = wenv.reset(seed=9)
    assert wenv.action_space.n == 9
    obs, r, _, _, _ = wenv.step(2)
    assert np.all(np.isfinite(obs))


def test_low_budget_swingup_physics() -> None:
    env = LowBudgetSwingUpEnv()
    obs, _ = env.reset(seed=4)
    assert obs.shape == (4,)
    for _ in range(200):
        obs, r, term, trunc, _ = env.step(np.array([1.0], dtype=np.float32))
        assert np.all(np.isfinite(obs))
        assert np.isfinite(r)
        if term or trunc:
            break
    assert trunc is True


def test_marl_arena_switch_unlocks_vault() -> None:
    env = SwitchCoinArenaEnv()
    obs, state, info = env.reset(seed=0)
    assert obs.shape == (3, 24)
    assert state.shape == (44,)
    assert info["open_n"] is False and info["open_s"] is False
    # Place Agent 0 directly on Switch A -> North Gate unlocks immediately
    env.positions[0] = list(env.SWITCH_A)
    open_n, open_s = env._gates_open()
    assert open_n is True and open_s is False
    assert env._is_blocked(env.GATE_N[0], env.GATE_N[1], open_n, open_s) is False
    assert env._is_blocked(env.GATE_S[0], env.GATE_S[1], open_n, open_s) is True
