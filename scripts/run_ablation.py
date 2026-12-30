"""CLI to run the controlled 4-way DreamCurio-PPO ablation study (with multi-worker support)."""

from __future__ import annotations

import argparse
import concurrent.futures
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
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled 4-way DreamCurio-PPO ablation.")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_benchmark_config()
    abl = cfg["profiles"][args.mode]["ablation"]
    overrides_all = cfg.get("overrides", {})

    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "runs" / "ablation")
    results_dir = Path(args.results_dir) if args.results_dir else (REPO_ROOT / "results")

    jobs: list[dict[str, Any]] = []
    for env_id in abl["envs"]:
        for variant in abl["variants"]:
            ov = dict(overrides_all.get(env_id, {}).get(variant, {}))
            for seed in abl["seeds"]:
                jobs.append(
                    {
                        "env_id": env_id,
                        "algo_id": variant,
                        "total_steps": int(abl["total_steps"]),
                        "seed": seed,
                        "out_dir": str(out_dir),
                        "overrides": ov,
                    }
                )

    print(f"Dispatching {len(jobs)} ablation jobs ({args.mode.upper()}, workers={args.workers})...", flush=True)
    runs: list[dict[str, Any]] = []
    if args.workers <= 1:
        for idx, job in enumerate(jobs, start=1):
            res = _worker_run(job)
            runs.append(res)
            print(
                f"[ABL {idx:2d}/{len(jobs)}] env={res['env_id']:<18} var={res['algo_id']:<16} s={res['seed']} | "
                f"ret={res['eval_return_mean']:7.2f} | win={res['eval_win_rate']*100:5.1f}% | wall={res['wall_time_sec']:4.1f}s",
                flush=True,
            )
            aggregate_results(runs, results_dir, filename_stem="ablation_summary")
    else:
        ctx = multiprocessing.get_context("spawn")
        done_cnt = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futs = [ex.submit(_worker_run, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                done_cnt += 1
                runs.append(res)
                print(
                    f"[ABL {done_cnt:2d}/{len(jobs)}] env={res['env_id']:<18} var={res['algo_id']:<16} s={res['seed']} | "
                    f"ret={res['eval_return_mean']:7.2f} | win={res['eval_win_rate']*100:5.1f}% | wall={res['wall_time_sec']:4.1f}s",
                    flush=True,
                )
                aggregate_results(runs, results_dir, filename_stem="ablation_summary")

    print(f"\nAblation complete ({len(runs)} runs). Written to {results_dir / 'ablation_summary.json'}")


if __name__ == "__main__":
    main()
