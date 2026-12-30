"""Standardized deterministic evaluator & compact trajectory recorder for simultaneous compositors."""

from __future__ import annotations

from typing import Any

import numpy as np

from rl_arena.core.registry import make_env_fn
from rl_arena.envs.marl_arena.env import SwitchCoinArenaEnv
from rl_arena.envs.marl_arena.renderer import MARLTrace
from rl_arena.envs.rocket_lander.fleet_compositor import RocketTrace
from rl_arena.envs.super_rl_bros.env import SuperRLBrosEnv
from rl_arena.envs.super_rl_bros.race_compositor import AgentTrace


def evaluate_single_agent(
    env_id: str,
    algo_id: str,
    agent: Any,
    n_episodes: int = 10,
    base_seed: int = 7000,
) -> dict[str, float]:
    """Run deterministic evaluation episodes and return summary stats."""
    env = make_env_fn(env_id, algo_id)()
    returns: list[float] = []
    wins: list[float] = []
    lengths: list[int] = []
    progresses: list[float] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=base_seed + ep)
        if hasattr(agent, "reset_episode"):
            agent.reset_episode()
        ep_r = 0.0
        steps = 0
        info: dict[str, Any] = {}
        while True:
            act = agent.act(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            ep_r += float(r)
            steps += 1
            if term or trunc:
                break
        returns.append(ep_r)
        wins.append(1.0 if info.get("won", False) else 0.0)
        lengths.append(steps)
        if "progress" in info:
            progresses.append(float(info["progress"]))

    out = {
        "eval_return_mean": float(np.mean(returns)),
        "eval_return_std": float(np.std(returns)),
        "eval_win_rate": float(np.mean(wins)),
        "eval_length_mean": float(np.mean(lengths)),
    }
    if progresses:
        out["eval_progress_mean"] = float(np.mean(progresses))
    return out


def evaluate_marl_agent(
    agent: Any,
    n_episodes: int = 15,
    base_seed: int = 7000,
) -> dict[str, float]:
    env = SwitchCoinArenaEnv()
    scores: list[float] = []
    vaults: list[float] = []
    clears: list[float] = []
    switches: list[float] = []
    for ep in range(n_episodes):
        obs, _, _ = env.reset(seed=base_seed + ep)
        info: dict[str, Any] = {}
        while True:
            acts = agent.act(obs, deterministic=True)
            obs, _, _, _, done, info = env.step(acts)
            if done:
                break
        scores.append(float(info["team_score"]))
        vaults.append(float(info["vault_collected"]))
        clears.append(1.0 if info["vault_cleared"] else 0.0)
        switches.append(float(info["switch_hold_ticks"]))
    return {
        "eval_return_mean": float(np.mean(scores)),
        "eval_return_std": float(np.std(scores)),
        "eval_vault_mean": float(np.mean(vaults)),
        "eval_win_rate": float(np.mean(clears)),
        "eval_switch_ticks": float(np.mean(switches)),
    }


def record_platformer_trace(
    level_name: str,
    algo_id: str,
    agent: Any,
    seed: int = 42,
    label_id: str | None = None,
) -> AgentTrace:
    """Record a single deterministic rollout trace for Super RL Bros Ghost-Race Compositor."""
    env_id = f"super_rl_bros_{level_name.replace('world_', '')}"
    env = make_env_fn(env_id, algo_id)()
    assert isinstance(env, SuperRLBrosEnv)
    obs, _ = env.reset(seed=seed)
    if hasattr(agent, "reset_episode"):
        agent.reset_episode()

    snaps = [env.snapshot_frame_state()]
    while True:
        act = agent.act(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(act)
        snaps.append(env.snapshot_frame_state())
        if term or trunc:
            break

    return AgentTrace(
        algo_id=label_id or algo_id,
        xs=np.array([s["x"] for s in snaps], dtype=np.float32),
        ys=np.array([s["y"] for s in snaps], dtype=np.float32),
        vxs=np.array([s["vx"] for s in snaps], dtype=np.float32),
        vys=np.array([s["vy"] for s in snaps], dtype=np.float32),
        facings=np.array([s["facing"] for s in snaps], dtype=np.int8),
        on_grounds=np.array([s["on_ground"] for s in snaps], dtype=bool),
        alives=np.array([s["alive"] for s in snaps], dtype=bool),
        wons=np.array([s["won"] for s in snaps], dtype=bool),
        has_keys=np.array([s["has_key"] for s in snaps], dtype=bool),
        scores=np.array([s["score"] for s in snaps], dtype=np.float32),
        progress=np.array([s["progress"] for s in snaps], dtype=np.float32),
    )


def record_rocket_trace(
    algo_id: str,
    agent: Any,
    seed: int = 101,
) -> RocketTrace:
    """Record a single deterministic descent trace on the exact same wind/spawn seed for Rocket Fleet."""
    env = make_env_fn("rocket_lander", algo_id)()
    obs, info = env.reset(seed=seed)
    if hasattr(agent, "reset_episode"):
        agent.reset_episode()

    xs, ys, angs, mains, sides = [info["x"]], [info["y"]], [info["angle"]], [0.0], [0.0]
    landed, crashed, scores = [False], [False], [0.0]
    cum_r = 0.0
    while True:
        act = agent.act(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(act)
        cum_r += float(r)
        xs.append(info["x"])
        ys.append(info["y"])
        angs.append(info["angle"])
        mains.append(info["main"])
        sides.append(info["side"])
        landed.append(info["landed"])
        crashed.append(info["crashed"])
        scores.append(cum_r)
        if term or trunc:
            break

    return RocketTrace(
        algo_id=algo_id,
        xs=np.array(xs, dtype=np.float32),
        ys=np.array(ys, dtype=np.float32),
        angles=np.array(angs, dtype=np.float32),
        mains=np.array(mains, dtype=np.float32),
        sides=np.array(sides, dtype=np.float32),
        landed=np.array(landed, dtype=bool),
        crashed=np.array(crashed, dtype=bool),
        scores=np.array(scores, dtype=np.float32),
    )


def record_marl_trace(algo_id: str, agent: Any, seed: int = 77) -> MARLTrace:
    """Record a deterministic multi-agent episode trace for split-screen rendering."""
    env = SwitchCoinArenaEnv()
    obs, _, info = env.reset(seed=seed)
    pos_l = [info["positions"]]
    cm_l = [info["courtyard_mask"]]
    vm_l = [info["vault_mask"]]
    dia_l = [info["diamond_alive"]]
    on_l = [info["open_n"]]
    os_l = [info["open_s"]]
    sc_l = [info["team_score"]]
    vc_l = [info["vault_collected"]]

    while True:
        acts = agent.act(obs, deterministic=True)
        obs, _, _, _, done, info = env.step(acts)
        pos_l.append(info["positions"])
        cm_l.append(info["courtyard_mask"])
        vm_l.append(info["vault_mask"])
        dia_l.append(info["diamond_alive"])
        on_l.append(info["open_n"])
        os_l.append(info["open_s"])
        sc_l.append(info["team_score"])
        vc_l.append(info["vault_collected"])
        if done:
            break

    return MARLTrace(
        algo_id=algo_id,
        positions=np.array(pos_l, dtype=np.int32),
        courtyard_masks=np.array(cm_l, dtype=bool),
        vault_masks=np.array(vm_l, dtype=bool),
        diamonds=np.array(dia_l, dtype=bool),
        open_ns=np.array(on_l, dtype=bool),
        open_ss=np.array(os_l, dtype=bool),
        scores=np.array(sc_l, dtype=np.float32),
        vault_counts=np.array(vc_l, dtype=np.int32),
    )
