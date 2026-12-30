"""CLI to run single experiments or the complete 5-environment RL benchmark suite (with multi-worker support)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
from typing import Any

from rl_arena.training.suite_runner import (
    REPO_ROOT,
    aggregate_results,
    load_benchmark_config,
    run_single_experiment,
)


def _worker_run(job: dict[str, Any]) -> dict[str, Any]:
    return run_single_experiment(
        env_id=job["env_id"],
        algo_id=job["algo_id"],
        total_steps=job["total_steps"],
        seed=job["seed"],
        out_dir=Path(job["out_dir"]),
        algo_overrides=job["overrides"],
        record_milestones=job["record_milestones"],
        prefer_cuda=job["prefer_cuda"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL-Arena benchmark suite.")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast", help="Benchmark profile.")
    parser.add_argument("--env", type=str, default=None, help="Optional single env_id filter.")
    parser.add_argument("--algo", type=str, default=None, help="Optional single algo_id filter.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override seed list.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument("--cuda", action="store_true", help="Force CUDA for compact MLPs.")
    parser.add_argument("--out-dir", type=str, default=None, help="Directory for raw runs.")
    parser.add_argument("--results-dir", type=str, default=None, help="Directory for aggregated results.")
    args = parser.parse_args()

    cfg = load_benchmark_config()
    profile = cfg["profiles"][args.mode]
    overrides_all = cfg.get("overrides", {})
    seeds = args.seeds or profile["seeds"]

    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "runs")
    results_dir = Path(args.results_dir) if args.results_dir else (REPO_ROOT / "results")

    all_runs: list[dict[str, Any]] = []
    bench_json = results_dir / "benchmark_summary.json"
    if (args.env or args.algo) and bench_json.exists():
        all_runs = json.loads(bench_json.read_text(encoding="utf-8")).get("runs", [])

    jobs: list[dict[str, Any]] = []
    for env_id, spec in profile["envs"].items():
        if args.env and env_id != args.env:
            continue
        base_steps = int(spec["total_steps"])
        for algo_id in spec["algos"]:
            if args.algo and algo_id != args.algo:
                continue
            ov = dict(overrides_all.get(env_id, {}).get(algo_id, {}))
            steps = int(ov.pop("total_steps", base_steps))
            if env_id == "rocket_lander" and algo_id == "pets_mpc":
                steps = min(steps, 4000 if args.mode == "fast" else 16000)

            for seed in seeds:
                all_runs = [
                    r for r in all_runs
                    if not (r["env_id"] == env_id and r["algo_id"] == algo_id and r["seed"] == seed)
                ]
                jobs.append(
                    {
                        "env_id": env_id,
                        "algo_id": algo_id,
                        "total_steps": steps,
                        "seed": seed,
                        "out_dir": str(out_dir),
                        "overrides": ov,
                        "record_milestones": (
                            env_id == "super_rl_bros_1_1"
                            and seed == seeds[0]
                            and algo_id in ("dreamcurio_ppo", "ppo")
                        ),
                        "prefer_cuda": bool(args.cuda),
                    }
                )

    print(f"Dispatching {len(jobs)} training jobs ({args.mode.upper()} mode, workers={args.workers})...", flush=True)

    if args.workers <= 1 or len(jobs) <= 1:
        for idx, job in enumerate(jobs, start=1):
            res = _worker_run(job)
            all_runs.append(res)
            print(
                f"[{idx:3d}/{len(jobs)}] env={res['env_id']:<18} algo={res['algo_id']:<15} s={res['seed']} | "
                f"ret={res['eval_return_mean']:7.2f} +/- {res['eval_return_std']:5.2f} | "
                f"win={res['eval_win_rate']*100:5.1f}% | wall={res['wall_time_sec']:5.1f}s",
                flush=True,
            )
            aggregate_results(all_runs, results_dir, filename_stem="benchmark_summary")
    else:
        ctx = multiprocessing.get_context("spawn")
        done_cnt = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futs = [ex.submit(_worker_run, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                done_cnt += 1
                all_runs.append(res)
                print(
                    f"[{done_cnt:3d}/{len(jobs)}] env={res['env_id']:<18} algo={res['algo_id']:<15} s={res['seed']} | "
                    f"ret={res['eval_return_mean']:7.2f} +/- {res['eval_return_std']:5.2f} | "
                    f"win={res['eval_win_rate']*100:5.1f}% | wall={res['wall_time_sec']:5.1f}s",
                    flush=True,
                )
                aggregate_results(all_runs, results_dir, filename_stem="benchmark_summary")

    print(f"\nCompleted {len(all_runs)} runs. Summary written to {results_dir / 'benchmark_summary.json'}")


if __name__ == "__main__":
    main()
