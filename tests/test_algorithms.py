"""Smoke tests verifying every single one of our 16 RL algorithms trains, predicts, and saves/loads cleanly."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rl_arena.core.registry import MARL_ALGOS, make_agent, make_env_fn
from rl_arena.core.seeding import seed_everything


SINGLE_CASES = [
    ("cliff_dungeon", "q_learning", 600),
    ("cliff_dungeon", "sarsa", 600),
    ("cliff_dungeon", "expected_sarsa", 600),
    ("cliff_dungeon", "dyna_q", 600),
    ("cliff_dungeon", "dyna_q_plus", 600),
    ("rocket_lander", "tile_q", 600),
    ("super_rl_bros_1_1", "dqn", 800),
    ("super_rl_bros_1_1", "rainbow_lite", 800),
    ("super_rl_bros_1_1", "reinforce", 800),
    ("super_rl_bros_1_1", "a2c", 640),
    ("super_rl_bros_1_1", "ppo", 1024),
    ("super_rl_bros_1_1", "sac", 800),
    ("rocket_lander", "sac", 800),
    ("swingup", "pets_mpc", 500),
    ("super_rl_bros_1_1", "dreamer_lite", 800),
    ("swingup", "dreamer_lite", 600),
    ("super_rl_bros_1_1", "es", 600),
    ("super_rl_bros_1_3", "dreamcurio_ppo", 1024),
    ("super_rl_bros_1_3", "ppo_rnd", 1024),
    ("super_rl_bros_1_3", "ppo_imagination", 1024),
]


@pytest.mark.parametrize("env_id,algo_id,steps", SINGLE_CASES)
def test_single_agent_train_act_save_load(
    env_id: str, algo_id: str, steps: int, tmp_path: Path
) -> None:
    seed_everything(0)
    dev = torch.device("cpu")
    overrides: dict = {}
    if algo_id in ("dqn", "rainbow_lite", "sac", "dreamer_lite"):
        overrides["learning_starts"] = 128
        overrides["batch_size"] = 32
    if algo_id == "pets_mpc":
        overrides.update({"warmup_steps": 150, "train_every": 150, "pop_size": 32, "num_elites": 8, "cem_iters": 2, "model_epochs": 2, "batch_size": 64})
    if algo_id in ("ppo", "dreamcurio_ppo", "ppo_rnd", "ppo_imagination"):
        overrides.update({"n_steps": 32, "minibatch_size": 64, "update_epochs": 2})
    if algo_id == "es":
        overrides.update({"pop_size": 4})

    agent = make_agent(env_id, algo_id, device=dev, overrides=overrides)
    env_fn = make_env_fn(env_id, algo_id)
    stats = agent.train(env_fn, total_steps=steps, seed=0)
    assert np.isfinite(stats["final_mean_return"])

    ckpt = tmp_path / f"{algo_id}.ckpt"
    agent.save(ckpt)
    agent2 = make_agent(env_id, algo_id, device=dev, overrides=overrides)
    agent2.load(ckpt)

    env = env_fn()
    obs, _ = env.reset(seed=5)
    agent.reset_episode()
    seed_everything(99)
    a1 = agent.act(obs, deterministic=True)
    agent2.reset_episode()
    seed_everything(99)
    a2 = agent2.act(obs, deterministic=True)
    assert np.allclose(a1, a2)


@pytest.mark.parametrize("algo_id", sorted(MARL_ALGOS))
def test_marl_agents_train_act_save_load(algo_id: str, tmp_path: Path) -> None:
    seed_everything(0)
    dev = torch.device("cpu")
    overrides: dict = {}
    if algo_id in ("ippo", "mappo"):
        overrides.update({"n_steps": 30, "num_envs": 4, "minibatch_size": 64, "update_epochs": 2})
    else:
        overrides.update({"batch_size": 32})

    agent = make_agent("marl_arena", algo_id, device=dev, overrides=overrides)
    env_fn = make_env_fn("marl_arena", algo_id)
    stats = agent.train(env_fn, total_steps=600, seed=0)
    assert np.isfinite(stats["final_mean_return"])

    ckpt = tmp_path / f"{algo_id}.pt"
    agent.save(ckpt)
    agent2 = make_agent("marl_arena", algo_id, device=dev, overrides=overrides)
    agent2.load(ckpt)

    env = env_fn()
    obs, _, _ = env.reset(seed=1)
    assert np.array_equal(agent.act(obs, deterministic=True), agent2.act(obs, deterministic=True))
