"""CLI to render all showcase GIFs, full multi-act hero MP4, keyframes, and Matplotlib charts."""

from __future__ import annotations

import argparse
from pathlib import Path

from rl_arena.training.suite_runner import REPO_ROOT
from rl_arena.visualization.hero_montage import render_all_showcases
from rl_arena.visualization.plot_suite import generate_all_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Render all RL-Arena showcase videos, GIFs, and plots.")
    parser.add_argument("--runs-dir", type=str, default=str(REPO_ROOT / "runs"))
    parser.add_argument("--results-dir", type=str, default=str(REPO_ROOT / "results"))
    parser.add_argument("--assets-dir", type=str, default=str(REPO_ROOT / "assets"))
    parser.add_argument("--keyframes-dir", type=str, default=str(REPO_ROOT / "runs" / "keyframes"))
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    results_dir = Path(args.results_dir)
    assets_dir = Path(args.assets_dir)
    keyframes_dir = Path(args.keyframes_dir)

    print("Rendering showcase videos & README GIFs...", flush=True)
    media = render_all_showcases(runs_dir, assets_dir / "media", keyframes_dir=keyframes_dir)
    for k, p in media.items():
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f"  [MEDIA] {k:<26} -> {p} ({size_mb:.2f} MB)")

    print("\nGenerating publication-quality Matplotlib charts...", flush=True)
    plots = generate_all_plots(runs_dir, results_dir, assets_dir / "plots")
    for p in plots:
        print(f"  [PLOT]  {p}")


if __name__ == "__main__":
    main()
