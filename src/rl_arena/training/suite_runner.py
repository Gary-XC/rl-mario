"""Full 5-Environment Benchmark Suite & DreamCurio-PPO Ablation Runner."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from rl_arena.core.logger import MetricLogger
from rl_arena.core.registry import MARL_ALGOS, make_agent, make_env_fn
from rl_arena.core.seeding import get_device, seed_everything
from rl_arena.training.evaluator import (
    evaluate_marl_agent,
    evaluate_single_agent,
    record_marl_trace,
    record_platformer_trace,
    record_rocket_trace,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def load_benchmark_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else (REPO_ROOT / "configs" / "benchmark.yaml")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_single_experiment(
    env_id: str,
    algo_id: str,
    total_steps: int,
    seed: int,
    out_dir: Path,
    algo_overrides: dict[str, Any] | None = None,
    record_milestones: bool = False,
    log_interval: int | None = None,
    prefer_cuda: bool = False,
) -> dict[str, Any]:
    """Train one (env_id, algo_id, seed) pair, evaluate it, save artifacts & race traces."""
    seed_everything(seed)
    device = get_device(prefer_cuda=prefer_cuda)

    run_dir = out_dir / env_id / algo_id / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = MetricLogger(run_dir / "metrics.jsonl")

    agent = make_agent(env_id, algo_id, device=device, overrides=algo_overrides)
    env_fn = make_env_fn(env_id, algo_id)
    interval = log_interval or max(500, total_steps // 40)

    # Milestone recorder for Super RL Bros Training Evolution Timelapse!
    milestone_fracs = [0.08, 0.25, 0.55, 1.0]
    captured_milestones: set[int] = set()
    milestone_dir = run_dir / "milestones"

    def checkpoint_cb(cur_step: int, ag: Any) -> None:
        if not record_milestones or env_id != "super_rl_bros_1_1":
            return
        for idx, frac in enumerate(milestone_fracs):
            if idx not in captured_milestones and cur_step >= int(total_steps * frac):
                captured_milestones.add(idx)
                milestone_dir.mkdir(parents=True, exist_ok=True)
                tr = record_platformer_trace("world_1_1", algo_id, ag, seed=42, label_id=algo_id)
                tr.save_npz(str(milestone_dir / f"stage_{idx}_step_{cur_step}.npz"))

    t0 = time.perf_counter()
    if algo_id in MARL_ALGOS:
        train_stats = agent.train(env_fn, total_steps=total_steps, seed=seed, logger=logger, log_interval=interval)
    else:
        train_stats = agent.train(
            env_fn,
            total_steps=total_steps,
            seed=seed,
            logger=logger,
            log_interval=interval,
            checkpoint_cb=checkpoint_cb if record_milestones else None,
        )
    wall_time = time.perf_counter() - t0

    # Ensure final milestone is captured if requested
    if record_milestones and env_id == "super_rl_bros_1_1" and (len(milestone_fracs) - 1) not in captured_milestones:
        milestone_dir.mkdir(parents=True, exist_ok=True)
        tr = record_platformer_trace("world_1_1", algo_id, agent, seed=42, label_id=algo_id)
        tr.save_npz(str(milestone_dir / f"stage_{len(milestone_fracs) - 1}_step_{total_steps}.npz"))

    # Save trained checkpoint
    ext = ".npz" if hasattr(agent, "q_table") or hasattr(agent, "theta") or hasattr(agent, "weights") else ".pt"
    agent.save(run_dir / f"checkpoint{ext}")

    # Save Cliff-Dungeon Q-table / greedy policy grid for heatmap visualization
    if env_id == "cliff_dungeon":
        _save_cliff_policy_snapshot(algo_id, agent, run_dir / "policy_grid.npz")

    # Standardized evaluation
    if algo_id in MARL_ALGOS:
        eval_stats = evaluate_marl_agent(agent, n_episodes=15, base_seed=7000 + seed * 31)
    else:
        n_eval = 5 if algo_id == "pets_mpc" else 10
        eval_stats = evaluate_single_agent(env_id, algo_id, agent, n_episodes=n_eval, base_seed=7000 + seed * 31)

    # Record deterministic visual trace on primary seed
    if env_id == "super_rl_bros_1_1":
        tr = record_platformer_trace("world_1_1", algo_id, agent, seed=42)
        tr.save_npz(str(run_dir / "trace.npz"))
    elif env_id == "super_rl_bros_1_3":
        tr = record_platformer_trace("world_1_3", algo_id, agent, seed=42)
        tr.save_npz(str(run_dir / "trace.npz"))
    elif env_id == "rocket_lander":
        tr = record_rocket_trace(algo_id, agent, seed=101)
        tr.save_npz(str(run_dir / "trace.npz"))
    elif env_id == "marl_arena":
        tr = record_marl_trace(algo_id, agent, seed=77)
        tr.save_npz(str(run_dir / "trace.npz"))

    result = {
        "env_id": env_id,
        "algo_id": algo_id,
        "seed": seed,
        "total_steps": total_steps,
        "wall_time_sec": round(wall_time, 2),
        "steps_per_sec": round(total_steps / max(wall_time, 1e-3), 1),
        **train_stats,
        **eval_stats,
    }
    (run_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _save_cliff_policy_snapshot(algo_id: str, agent: Any, out_path: Path) -> None:
    """Extract greedy action grid (6x12) and state value grid (6x12) on Cliff-Dungeon (gem=False)."""
    from rl_arena.envs.stochastic_grid.env import StochasticCliffDungeonEnv

    rows, cols = StochasticCliffDungeonEnv.ROWS, StochasticCliffDungeonEnv.COLS
    actions = np.zeros((rows, cols), dtype=np.int32)
    values = np.zeros((rows, cols), dtype=np.float32)

    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            if hasattr(agent, "q_table"):
                q = agent.q_table[idx]
                actions[r, c] = int(np.argmax(q))
                values[r, c] = float(np.max(q))
            else:
                vec = np.zeros(75, dtype=np.float32)
                vec[idx] = 1.0
                vec[72] = r / (rows - 1)
                vec[73] = c / (cols - 1)
                actions[r, c] = int(agent.act(vec, deterministic=True))
                values[r, c] = 0.0
    np.savez_compressed(out_path, actions=actions, values=values)


def aggregate_results(all_runs: list[dict[str, Any]], results_dir: Path, filename_stem: str = "benchmark_summary") -> list[dict[str, Any]]:
    """Aggregate per-seed runs into mean +/- std summary JSON & CSV."""
    results_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in all_runs:
        grouped.setdefault((r["env_id"], r["algo_id"]), []).append(r)

    summary_rows: list[dict[str, Any]] = []
    for (env_id, algo_id), runs in grouped.items():
        eval_rets = [r["eval_return_mean"] for r in runs]
        win_rates = [r["eval_win_rate"] for r in runs]
        wall_times = [r["wall_time_sec"] for r in runs]
        row: dict[str, Any] = {
            "env_id": env_id,
            "algo_id": algo_id,
            "n_seeds": len(runs),
            "total_steps": runs[0]["total_steps"],
            "eval_return_mean": round(float(np.mean(eval_rets)), 2),
            "eval_return_std": round(float(np.std(eval_rets)), 2),
            "eval_win_rate_mean": round(float(np.mean(win_rates)), 3),
            "wall_time_mean_sec": round(float(np.mean(wall_times)), 2),
        }
        if "eval_progress_mean" in runs[0]:
            row["eval_progress_mean"] = round(float(np.mean([r["eval_progress_mean"] for r in runs])), 3)
        if "eval_vault_mean" in runs[0]:
            row["eval_vault_mean"] = round(float(np.mean([r["eval_vault_mean"] for r in runs])), 2)
        summary_rows.append(row)

    (results_dir / f"{filename_stem}.json").write_text(
        json.dumps({"summary": summary_rows, "runs": all_runs}, indent=2), encoding="utf-8"
    )
    if summary_rows:
        # Unified fieldnames across all rows
        fieldnames: list[str] = []
        for row in summary_rows:
            for k in row:
                if k not in fieldnames:
                    fieldnames.append(k)
        with (results_dir / f"{filename_stem}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
    return summary_rows
