"""Publication-quality dark-modern Matplotlib chart suite generated from real logged runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rl_arena.core.logger import MetricLogger
from rl_arena.envs.stochastic_grid.env import StochasticCliffDungeonEnv
from rl_arena.visualization.palette import get_style

BG_FIG = "#0B1020"
BG_AX = "#11182E"
GRID_COL = "#24304F"
TEXT_COL = "#F1F5F9"
MUTED_COL = "#94A3B8"


def _apply_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_FIG,
            "axes.facecolor": BG_AX,
            "axes.edgecolor": GRID_COL,
            "axes.labelcolor": TEXT_COL,
            "axes.titlecolor": TEXT_COL,
            "xtick.color": MUTED_COL,
            "ytick.color": MUTED_COL,
            "text.color": TEXT_COL,
            "grid.color": GRID_COL,
            "grid.alpha": 0.65,
            "legend.facecolor": "#0F172A",
            "legend.edgecolor": "#334155",
            "font.family": "DejaVu Sans",
            "font.size": 10,
        }
    )


def _load_algo_curve(runs_dir: Path, env_id: str, algo_id: str, metric: str = "mean_return") -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Interpolate multi-seed metrics onto a common step axis -> (steps, mean, std)."""
    adir = runs_dir / env_id / algo_id
    if not adir.exists():
        return None
    seed_curves: list[tuple[np.ndarray, np.ndarray]] = []
    for sdir in sorted(adir.glob("seed_*")):
        mp = sdir / "metrics.jsonl"
        if not mp.exists():
            continue
        rows = MetricLogger.load_jsonl(mp)
        xs = [r["step"] for r in rows if metric in r]
        ys = [r[metric] for r in rows if metric in r]
        if len(xs) >= 2:
            seed_curves.append((np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)))
    if not seed_curves:
        return None
    min_x = max(c[0][0] for c in seed_curves)
    max_x = min(c[0][-1] for c in seed_curves)
    if max_x <= min_x:
        max_x = max(c[0][-1] for c in seed_curves)
        min_x = min(c[0][0] for c in seed_curves)
    grid = np.linspace(min_x, max_x, 60)
    interped = np.stack([np.interp(grid, x, y) for x, y in seed_curves], axis=0)
    return grid, interped.mean(axis=0), interped.std(axis=0)


def _plot_env_curves_on_ax(
    ax: plt.Axes,
    runs_dir: Path,
    env_id: str,
    algos: list[str],
    title: str,
    ylabel: str = "Mean Episode Return",
    metric: str = "mean_return",
) -> None:
    for aid in algos:
        res = _load_algo_curve(runs_dir, env_id, aid, metric=metric)
        if res is None:
            continue
        x, mean, std = res
        st = get_style(aid)
        ax.plot(x / 1000.0, mean, label=st.name, color=st.color, linestyle=st.linestyle, linewidth=2.2)
        if np.any(std > 1e-6):
            ax.fill_between(x / 1000.0, mean - std, mean + std, color=st.color, alpha=0.14)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Environment Steps (thousands)")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", linewidth=0.7)
    ax.legend(fontsize=8, ncol=2, loc="best", framealpha=0.9)


def generate_all_plots(runs_dir: Path, results_dir: Path, plots_dir: Path) -> list[Path]:
    """Generate all 8 portfolio charts from saved JSONL metrics and summary JSONs."""
    _apply_theme()
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    bench_path = results_dir / "benchmark_summary.json"
    summary_rows: list[dict[str, Any]] = []
    if bench_path.exists():
        summary_rows = json.loads(bench_path.read_text(encoding="utf-8")).get("summary", [])

    # 1) Super RL Bros Learning Curves (World 1-1 Classic + World 1-3 Sparse)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)
    _plot_env_curves_on_ax(
        axes[0],
        runs_dir,
        "super_rl_bros_1_1",
        ["dreamcurio_ppo", "ppo", "sac", "rainbow_lite", "dqn", "dreamer_lite", "a2c", "es", "dyna_q", "q_learning", "sarsa", "reinforce"],
        "Super RL Bros · World 1-1 (All 12 Paradigms)",
    )
    _plot_env_curves_on_ax(
        axes[1],
        runs_dir,
        "super_rl_bros_1_3",
        ["dreamcurio_ppo", "ppo", "sac", "rainbow_lite", "dqn", "dreamer_lite"],
        "Super RL Bros · World 1-3 (Sparse Key & Gate)",
    )
    fig.tight_layout(pad=2.0)
    p1 = plots_dir / "01_super_rl_bros_curves.png"
    fig.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2) Stochastic Cliff-Dungeon: Learning Curves + Q-Learning vs SARSA vs Dyna-Q Policy Heatmaps
    fig = plt.figure(figsize=(15, 6.2), dpi=160)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.4, 1.0, 1.0], hspace=0.42, wspace=0.28)
    ax_curve = fig.add_subplot(gs[:, 0])
    _plot_env_curves_on_ax(
        ax_curve,
        runs_dir,
        "cliff_dungeon",
        ["dyna_q", "dyna_q_plus", "sarsa", "expected_sarsa", "q_learning", "dqn", "ppo", "reinforce"],
        "Stochastic Cliff-Dungeon: Learning Speed & Risk",
    )

    arrow_dx = {0: 0.0, 1: 0.34, 2: 0.0, 3: -0.34}
    arrow_dy = {0: -0.34, 1: 0.0, 2: 0.34, 3: 0.0}
    panel_algos = [
        ("q_learning", "Q-Learning (Off-Policy)", gs[0, 1]),
        ("sarsa", "SARSA (On-Policy Safe)", gs[0, 2]),
        ("dyna_q", "Dyna-Q (Model-Based)", gs[1, 1]),
        ("expected_sarsa", "Expected SARSA", gs[1, 2]),
    ]
    for aid, ptitle, spec in panel_algos:
        ax = fig.add_subplot(spec)
        pg = runs_dir / "cliff_dungeon" / aid / "seed_0" / "policy_grid.npz"
        if pg.exists():
            d = np.load(pg)
            vals = d["values"]
            acts = d["actions"]
            im = ax.imshow(vals, cmap="viridis", aspect="auto")
            for r in range(StochasticCliffDungeonEnv.ROWS):
                for c in range(StochasticCliffDungeonEnv.COLS):
                    if r == 5 and 1 <= c <= 10:
                        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#DC2626", alpha=0.85))
                        ax.text(c, r, "L", ha="center", va="center", color="white", fontsize=7, fontweight="bold")
                    elif (r, c) == StochasticCliffDungeonEnv.GOAL:
                        ax.text(c, r, "G", ha="center", va="center", color="#00F5D4", fontsize=9, fontweight="bold")
                    elif (r, c) == StochasticCliffDungeonEnv.GEM:
                        ax.text(c, r, "*", ha="center", va="center", color="#FACC15", fontsize=11, fontweight="bold")
                    else:
                        a = int(acts[r, c])
                        ax.arrow(c - arrow_dx[a] * 0.4, r - arrow_dy[a] * 0.4, arrow_dx[a] * 0.8, arrow_dy[a] * 0.8,
                                 head_width=0.22, head_length=0.2, fc="#F8FAFC", ec="#F8FAFC", alpha=0.9)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
        ax.set_title(ptitle, fontsize=10, fontweight="bold")
    p2 = plots_dir / "02_cliff_dungeon_analysis.png"
    fig.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3) Rocket Lander Continuous vs Discretized Control
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)
    r_algos = ["sac", "ppo", "dreamcurio_ppo", "pets_mpc", "a2c", "rainbow_lite", "dqn", "es", "tile_q", "reinforce"]
    _plot_env_curves_on_ax(
        axes[0],
        runs_dir,
        "rocket_lander",
        r_algos,
        "Rocket Lander: Continuous vs Discretized Control",
    )
    r_rows = [r for r in summary_rows if r["env_id"] == "rocket_lander"]
    r_rows.sort(key=lambda r: r["eval_return_mean"], reverse=True)
    if r_rows:
        labels = [get_style(r["algo_id"]).short_name for r in r_rows]
        vals = [r["eval_return_mean"] for r in r_rows]
        errs = [r["eval_return_std"] for r in r_rows]
        cols = [get_style(r["algo_id"]).color for r in r_rows]
        y_pos = np.arange(len(labels))
        axes[1].barh(y_pos, vals, xerr=errs, color=cols, alpha=0.9, edgecolor="#0F172A", capsize=3)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(labels)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Deterministic Evaluation Return")
        axes[1].set_title("Final Evaluation Score (Continuous vs Discretized)", fontsize=12, fontweight="bold")
        axes[1].grid(True, axis="x", linestyle="--", linewidth=0.7)
    fig.tight_layout(pad=2.0)
    p3 = plots_dir / "03_rocket_lander_curves.png"
    fig.savefig(p3, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4) Low-Budget Swing-Up Sample Efficiency (15,000-step Model-Based Showcase)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)
    s_algos = ["pets_mpc", "sac", "dreamer_lite", "dreamcurio_ppo", "ppo", "a2c", "es", "reinforce"]
    _plot_env_curves_on_ax(
        axes[0],
        runs_dir,
        "swingup",
        s_algos,
        "Low-Budget Swing-Up (Strict 15k-Step Sample Efficiency)",
    )
    s_rows = [r for r in summary_rows if r["env_id"] == "swingup"]
    s_rows.sort(key=lambda r: r["eval_return_mean"], reverse=True)
    if s_rows:
        labels = [get_style(r["algo_id"]).short_name for r in s_rows]
        vals = [r["eval_return_mean"] for r in s_rows]
        errs = [r["eval_return_std"] for r in s_rows]
        cols = [get_style(r["algo_id"]).color for r in s_rows]
        x_pos = np.arange(len(labels))
        axes[1].bar(x_pos, vals, yerr=errs, color=cols, alpha=0.92, capsize=4)
        axes[1].set_xticks(x_pos)
        axes[1].set_xticklabels(labels, rotation=28, ha="right")
        axes[1].set_ylabel("Final Eval Return (at 15k steps)")
        axes[1].set_title("Sample Efficiency Winner Under 15k Budget", fontsize=12, fontweight="bold")
        axes[1].grid(True, axis="y", linestyle="--", linewidth=0.7)
    fig.tight_layout(pad=2.0)
    p4 = plots_dir / "04_swingup_sample_efficiency.png"
    fig.savefig(p4, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # 5) Multi-Agent Arena (Team Score & Vault Loot)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), dpi=160)
    m_algos = ["mappo", "qmix", "ippo", "iql"]
    _plot_env_curves_on_ax(
        axes[0], runs_dir, "marl_arena", m_algos, "MARL Switch & Coin Arena · Team Return"
    )
    _plot_env_curves_on_ax(
        axes[1],
        runs_dir,
        "marl_arena",
        m_algos,
        "MARL Switch & Coin Arena · Cooperative Vault Loot (/7)",
        ylabel="Vault Treasures Collected",
        metric="vault_collected",
    )
    fig.tight_layout(pad=2.0)
    p5 = plots_dir / "05_marl_coordination.png"
    fig.savefig(p5, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    # 6) Cross-Environment Normalized Performance Heatmap
    if summary_rows:
        env_order = [
            ("super_rl_bros_1_1", "Super RL Bros\nWorld 1-1"),
            ("super_rl_bros_1_3", "Super RL Bros\n1-3 Sparse"),
            ("cliff_dungeon", "Stochastic\nCliff-Dungeon"),
            ("rocket_lander", "Rocket Lander\n(Continuous)"),
            ("swingup", "Low-Budget\nSwing-Up"),
            ("marl_arena", "MARL Switch\n& Coin Arena"),
        ]
        all_algos_present = []
        for aid in [
            "dreamcurio_ppo", "ppo", "sac", "rainbow_lite", "dqn", "a2c",
            "reinforce", "pets_mpc", "dreamer_lite", "es",
            "dyna_q", "dyna_q_plus", "q_learning", "sarsa", "expected_sarsa", "tile_q",
            "mappo", "qmix", "ippo", "iql",
        ]:
            if any(r["algo_id"] == aid for r in summary_rows):
                all_algos_present.append(aid)

        mat = np.full((len(all_algos_present), len(env_order)), np.nan)
        raw_mat = np.full_like(mat, np.nan)
        for j, (eid, _) in enumerate(env_order):
            e_rows = [r for r in summary_rows if r["env_id"] == eid]
            if not e_rows:
                continue
            lo = min(r["eval_return_mean"] for r in e_rows)
            hi = max(r["eval_return_mean"] for r in e_rows)
            span = max(hi - lo, 1e-6)
            for r in e_rows:
                if r["algo_id"] in all_algos_present:
                    i = all_algos_present.index(r["algo_id"])
                    raw_mat[i, j] = r["eval_return_mean"]
                    mat[i, j] = (r["eval_return_mean"] - lo) / span

        fig, ax = plt.subplots(figsize=(11.5, max(6.5, len(all_algos_present) * 0.42)), dpi=160)
        cmap = plt.cm.YlGnBu.copy()
        cmap.set_bad(color="#18223A")
        im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(env_order)))
        ax.set_xticklabels([lbl for _, lbl in env_order], fontsize=9.5, fontweight="bold")
        ax.set_yticks(range(len(all_algos_present)))
        ax.set_yticklabels([f"{get_style(a).name}  ({get_style(a).paradigm})" for a in all_algos_present], fontsize=9)
        for i in range(len(all_algos_present)):
            for j in range(len(env_order)):
                if not np.isnan(raw_mat[i, j]):
                    # YlGnBu is light yellow at 0.0 and dark navy at 1.0
                    txt_col = "#0B1020" if mat[i, j] < 0.48 else "#F8FAFC"
                    ax.text(j, i, f"{raw_mat[i, j]:.1f}", ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold")
                else:
                    ax.text(j, i, "—", ha="center", va="center", color="#475569", fontsize=9)
        ax.set_title("Cross-Environment Empirical Performance Matrix (Color = Normalized Within Env)", fontsize=12, fontweight="bold", pad=12)
        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label("Relative Performance (0 = Worst in Env, 1 = Best in Env)")
        fig.tight_layout()
        p6 = plots_dir / "06_cross_env_heatmap.png"
        fig.savefig(p6, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(p6)

    # 7) Paradigm Strengths Radar Chart (computed from actual normalized benchmark results!)
    if summary_rows:
        def norm_score(eid: str, aids: list[str]) -> float:
            e_rows = [r for r in summary_rows if r["env_id"] == eid]
            if not e_rows:
                return 0.0
            lo = min(r["eval_return_mean"] for r in e_rows)
            hi = max(r["eval_return_mean"] for r in e_rows)
            span = max(hi - lo, 1e-6)
            vals = [(r["eval_return_mean"] - lo) / span for r in e_rows if r["algo_id"] in aids]
            return float(np.mean(vals)) if vals else 0.0

        def speed_score(aids: list[str]) -> float:
            rows = [r for r in summary_rows if r["algo_id"] in aids]
            if not rows:
                return 0.0
            sps = [r["total_steps"] / max(r["wall_time_mean_sec"], 0.1) for r in rows]
            return float(np.clip(np.log10(max(np.mean(sps), 10.0)) / 5.0, 0.1, 1.0))

        axes_labels = [
            "Platformer\n(World 1-1)",
            "Sparse Exploration\n(World 1-3)",
            "Continuous Control\n(Rocket Lander)",
            "Sample Efficiency\n(15k Swing-Up)",
            "Discrete Risk\n(Cliff-Dungeon)",
            "Wall-Clock\nThroughput",
        ]
        paradigm_profiles = [
            ("Tabular / Dyna-Q", ["q_learning", "sarsa", "dyna_q"], "#2DD4BF"),
            ("Deep Value (Rainbow)", ["rainbow_lite", "dqn"], "#3B82F6"),
            ("Actor-Critic (PPO/SAC)", ["ppo", "sac"], "#A855F7"),
            ("Model-Based (PETS/Dreamer)", ["pets_mpc", "dreamer_lite"], "#EC4899"),
            ("Custom (DreamCurio-PPO)", ["dreamcurio_ppo"], "#00F5D4"),
        ]
        angles = np.linspace(0, 2 * np.pi, len(axes_labels), endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(9.6, 7.2), subplot_kw={"polar": True}, dpi=160)
        ax.set_facecolor(BG_AX)
        for pname, aids, col in paradigm_profiles:
            vals = [
                norm_score("super_rl_bros_1_1", aids),
                norm_score("super_rl_bros_1_3", aids),
                norm_score("rocket_lander", aids),
                norm_score("swingup", aids),
                norm_score("cliff_dungeon", aids),
                speed_score(aids),
            ]
            vals += vals[:1]
            ax.plot(angles, vals, color=col, linewidth=2.4, label=pname)
            ax.fill(angles, vals, color=col, alpha=0.14)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(axes_labels, fontsize=9.5, fontweight="bold")
        ax.tick_params(axis="x", pad=16)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=8)
        ax.set_title("Empirical RL Paradigm Strengths Radar", fontsize=13, fontweight="bold", pad=28)
        ax.legend(loc="upper left", bbox_to_anchor=(1.15, 1.05), fontsize=9.5)
        fig.tight_layout()
        p7 = plots_dir / "07_paradigm_radar.png"
        fig.savefig(p7, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(p7)

    # 8) DreamCurio-PPO Controlled 4-Way Ablation Study Plot
    abl_dir = runs_dir / "ablation"
    abl_summary_path = results_dir / "ablation_summary.json"
    if abl_dir.exists() or abl_summary_path.exists():
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)
        variants = ["ppo", "ppo_rnd", "ppo_imagination", "dreamcurio_ppo"]
        src_dir = abl_dir if abl_dir.exists() else runs_dir
        _plot_env_curves_on_ax(axes[0], src_dir, "super_rl_bros_1_1", variants, "Ablation · World 1-1 (Dense)")
        _plot_env_curves_on_ax(axes[1], src_dir, "super_rl_bros_1_3", variants, "Ablation · World 1-3 (Sparse Key & Gate)")

        if abl_summary_path.exists():
            arows = json.loads(abl_summary_path.read_text(encoding="utf-8")).get("summary", [])
            w11_map = {r["algo_id"]: (r["eval_return_mean"], r["eval_return_std"]) for r in arows if r["env_id"] == "super_rl_bros_1_1"}
            w13_map = {r["algo_id"]: (r["eval_return_mean"], r["eval_return_std"]) for r in arows if r["env_id"] == "super_rl_bros_1_3"}
            x = np.arange(len(variants))
            w = 0.36
            v11 = [w11_map.get(v, (0.0, 0.0))[0] for v in variants]
            e11 = [w11_map.get(v, (0.0, 0.0))[1] for v in variants]
            v13 = [w13_map.get(v, (0.0, 0.0))[0] for v in variants]
            e13 = [w13_map.get(v, (0.0, 0.0))[1] for v in variants]
            axes[2].bar(x - w / 2, v11, w, yerr=e11, label="World 1-1 (Dense)", color="#38BDF8", capsize=3)
            axes[2].bar(x + w / 2, v13, w, yerr=e13, label="World 1-3 (Sparse)", color="#00F5D4", capsize=3)
            axes[2].set_xticks(x)
            axes[2].set_xticklabels([get_style(v).short_name for v in variants], rotation=18)
            axes[2].set_ylabel("Final Eval Return")
            axes[2].set_title("Ablation Summary: Dense vs Sparse Impact", fontsize=11.5, fontweight="bold")
            axes[2].grid(True, axis="y", linestyle="--", linewidth=0.7)
            axes[2].legend(fontsize=8.5)
        fig.tight_layout(pad=2.0)
        p8 = plots_dir / "08_dreamcurio_ablation.png"
        fig.savefig(p8, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(p8)

    return saved
