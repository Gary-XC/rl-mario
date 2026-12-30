"""Hero Showcase Video & README GIF Generator (Ghost Race + Evolution + Rocket Fleet + MARL)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from rl_arena.envs.marl_arena.renderer import MARLTrace, render_marl_comparison_frames
from rl_arena.envs.rocket_lander.fleet_compositor import RocketTrace, render_rocket_fleet_frames
from rl_arena.envs.super_rl_bros.race_compositor import AgentTrace, render_ghost_race_frames
from rl_arena.envs.super_rl_bros.renderer import load_font
from rl_arena.visualization.palette import get_style, hex_to_rgb
from rl_arena.visualization.video_builder import encode_mp4, extract_keyframe_png, mp4_to_gif


def _make_title_card(
    title: str,
    subtitle: str,
    badges: list[tuple[str, str]],
    width_px: int = 1152,
    height_px: int = 648,
    n_frames: int = 55,
) -> Iterator[np.ndarray]:
    """Generate a sleek dark-arcade chapter card for the full MP4 showcase reel."""
    img = Image.new("RGB", (width_px, height_px), (12, 16, 28))
    draw = ImageDraw.Draw(img)

    # Subtle gridlines
    for x in range(0, width_px, 48):
        draw.line([(x, 0), (x, height_px)], fill=(22, 30, 50), width=1)
    for y in range(0, height_px, 48):
        draw.line([(0, y), (width_px, y)], fill=(22, 30, 50), width=1)

    # Neon accent bars
    draw.rectangle([72, 195, 164, 202], fill=(0, 245, 212))
    f_big = load_font(38)
    f_sub = load_font(19)
    f_badge = load_font(13, mono=True)

    draw.text((72, 222), title, fill=(248, 250, 252), font=f_big)
    draw.text((72, 284), subtitle, fill=(148, 163, 184), font=f_sub)

    bx, by = 72, 360
    for text, hex_col in badges:
        rgb = hex_to_rgb(hex_col)
        bbox = draw.textbbox((0, 0), text, font=f_badge)
        tw = bbox[2] - bbox[0] + 24
        if bx + tw > width_px - 72:
            bx = 72
            by += 38
        draw.rounded_rectangle([bx, by, bx + tw, by + 28], radius=8, fill=(20, 28, 46), outline=rgb, width=2)
        draw.text((bx + 12, by + 6), text, fill=(242, 246, 252), font=f_badge)
        bx += tw + 12

    arr = np.asarray(img, dtype=np.uint8)
    for _ in range(n_frames):
        yield arr


def _letterbox_frame(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w, _ = frame.shape
    if w == target_w and h == target_h:
        return frame
    scale = min(target_w / w, target_h / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = Image.fromarray(frame).resize((nw, nh), resample=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (12, 16, 28))
    canvas.paste(resized, ((target_w - nw) // 2, (target_h - nh) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def _best_seed_trace(runs_dir: Path, env_id: str, algo_id: str) -> Path | None:
    """Pick the highest-evaluating seed's trace.npz for visual clarity."""
    import json

    algo_dir = runs_dir / env_id / algo_id
    if not algo_dir.exists():
        return None
    best_score = -1e18
    best_path: Path | None = None
    for sdir in sorted(algo_dir.glob("seed_*")):
        tp = sdir / "trace.npz"
        sp = sdir / "summary.json"
        if not tp.exists():
            continue
        score = 0.0
        if sp.exists():
            score = float(json.loads(sp.read_text(encoding="utf-8")).get("eval_return_mean", 0.0))
        if score >= best_score:
            best_score = score
            best_path = tp
    return best_path


def render_all_showcases(runs_dir: Path, media_dir: Path, keyframes_dir: Path | None = None) -> dict[str, Path]:
    """Render all showcase GIFs and the full multi-act 60/30 FPS hero_race.mp4."""
    media_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    # 1) Hero Race: Super RL Bros World 1-1 Simultaneous Multi-Model Ghost Race
    w11_order = [
        "dreamcurio_ppo", "ppo", "sac", "rainbow_lite", "dqn",
        "dreamer_lite", "a2c", "es", "dyna_q", "q_learning", "sarsa", "reinforce",
    ]
    w11_traces: list[AgentTrace] = []
    for aid in w11_order:
        tp = _best_seed_trace(runs_dir, "super_rl_bros_1_1", aid)
        if tp is not None:
            w11_traces.append(AgentTrace.load_npz(str(tp)))

    if w11_traces:
        w11_mp4 = media_dir / "_tmp_w11.mp4"
        encode_mp4(
            render_ghost_race_frames(w11_traces, level_name="world_1_1", width_px=1152, height_px=648),
            w11_mp4,
            fps=30,
        )
        hero_gif = mp4_to_gif(w11_mp4, media_dir / "hero_race.gif", fps=16, width=768, max_colors=160)
        outputs["hero_race_gif"] = hero_gif
        if keyframes_dir is not None:
            extract_keyframe_png(w11_mp4, keyframes_dir / "hero_race_mid.png", timestamp_sec=4.5)
            extract_keyframe_png(w11_mp4, keyframes_dir / "hero_race_late.png", timestamp_sec=10.5)

    # 2) World 1-3 Sparse Curiosity Breakthrough Race
    w13_order = ["dreamcurio_ppo", "ppo", "sac", "rainbow_lite", "dqn", "dreamer_lite"]
    w13_traces: list[AgentTrace] = []
    for aid in w13_order:
        tp = _best_seed_trace(runs_dir, "super_rl_bros_1_3", aid)
        if tp is not None:
            w13_traces.append(AgentTrace.load_npz(str(tp)))
    if w13_traces:
        w13_mp4 = media_dir / "_tmp_w13.mp4"
        encode_mp4(
            render_ghost_race_frames(
                w13_traces,
                level_name="world_1_3",
                width_px=1152,
                height_px=648,
                subtitle="SPARSE REWARD KEY & GATE  |  ZERO DISTANCE SHAPING",
            ),
            w13_mp4,
            fps=30,
        )
        outputs["sparse_race_gif"] = mp4_to_gif(w13_mp4, media_dir / "world_1_3_sparse.gif", fps=14, width=720, max_colors=144)
        if keyframes_dir is not None:
            extract_keyframe_png(w13_mp4, keyframes_dir / "world_1_3_mid.png", timestamp_sec=3.5)

    # 3) Training Evolution Timelapse (same algorithm across 4 training milestones on World 1-1!)
    evo_traces: list[AgentTrace] = []
    evo_labels = [
        ("ppo_stage_0", "Early (8%)", "#94A3B8"),
        ("ppo_stage_1", "Mid (25%)", "#FBBF24"),
        ("ppo_stage_2", "Late (55%)", "#38BDF8"),
        ("ppo_stage_3", "Converged", "#00F5D4"),
    ]
    from rl_arena.visualization.palette import ALGO_STYLES, AlgoStyle

    for candidate_algo in ("dreamcurio_ppo", "ppo"):
        mdir = runs_dir / "super_rl_bros_1_1" / candidate_algo / "seed_0" / "milestones"
        if mdir.exists():
            files = sorted(mdir.glob("stage_*.npz"))
            if len(files) >= 2:
                for idx, fpath in enumerate(files[:4]):
                    lid, label, col = evo_labels[idx]
                    ALGO_STYLES[lid] = AlgoStyle(lid, label, label, "Milestone", col)
                    tr = AgentTrace.load_npz(str(fpath))
                    tr.algo_id = lid
                    evo_traces.append(tr)
                break

    if evo_traces:
        evo_mp4 = media_dir / "_tmp_evo.mp4"
        encode_mp4(
            render_ghost_race_frames(
                evo_traces,
                level_name="world_1_1",
                width_px=1152,
                height_px=648,
                subtitle="TRAINING EVOLUTION TIMELAPSE  |  EARLY -> CONVERGED",
            ),
            evo_mp4,
            fps=30,
        )
        outputs["training_timelapse_gif"] = mp4_to_gif(
            evo_mp4, media_dir / "training_timelapse.gif", fps=16, width=800
        )

    # 4) Rocket Lander Continuous Fleet Simultaneous Overlay
    rocket_order = ["sac", "ppo", "dreamcurio_ppo", "pets_mpc", "a2c", "rainbow_lite", "dqn", "es", "tile_q", "reinforce"]
    r_traces: list[RocketTrace] = []
    for aid in rocket_order:
        tp = _best_seed_trace(runs_dir, "rocket_lander", aid)
        if tp is not None:
            r_traces.append(RocketTrace.load_npz(str(tp)))
    if r_traces:
        r_mp4 = media_dir / "_tmp_rocket.mp4"
        encode_mp4(render_rocket_fleet_frames(r_traces, width_px=1024, height_px=600), r_mp4, fps=30)
        outputs["continuous_fleet_gif"] = mp4_to_gif(r_mp4, media_dir / "continuous_fleet.gif", fps=18, width=800)
        if keyframes_dir is not None:
            extract_keyframe_png(r_mp4, keyframes_dir / "rocket_fleet_mid.png", timestamp_sec=2.5)

    # 5) Multi-Agent Arena Split-Screen Coordination (IPPO vs MAPPO vs QMIX)
    marl_order = ["ippo", "mappo", "qmix"]
    m_traces: list[MARLTrace] = []
    for aid in marl_order:
        tp = _best_seed_trace(runs_dir, "marl_arena", aid)
        if tp is not None:
            m_traces.append(MARLTrace.load_npz(str(tp)))
    if m_traces:
        m_mp4 = media_dir / "_tmp_marl.mp4"
        encode_mp4(render_marl_comparison_frames(m_traces, substeps=3), m_mp4, fps=24)
        outputs["marl_arena_gif"] = mp4_to_gif(m_mp4, media_dir / "marl_arena.gif", fps=15, width=860)
        if keyframes_dir is not None:
            extract_keyframe_png(m_mp4, keyframes_dir / "marl_arena_mid.png", timestamp_sec=3.0)

    # 6) Stitch Full Multi-Act Showcase Reel (`hero_race.mp4`, 1152x648 @ 30 FPS)
    def full_reel_frames() -> Iterator[np.ndarray]:
        yield from _make_title_card(
            "SUPER RL BROS & THE RL PARADIGM ARENA",
            "16 From-Scratch RL Algorithms Benchmarked Across 5 Distinct Environments",
            [(get_style(a).short_name, get_style(a).color) for a in w11_order[:12]],
            n_frames=60,
        )
        if w11_traces:
            yield from render_ghost_race_frames(w11_traces, level_name="world_1_1", width_px=1152, height_px=648)
        if w13_traces:
            yield from _make_title_card(
                "ACT II  ·  SPARSE-REWARD EXPLORATION",
                "World 1-3 Key & Gate: Zero Distance Shaping — Testing DreamCurio-PPO Curiosity",
                [(get_style(a).short_name, get_style(a).color) for a in w13_order],
                n_frames=45,
            )
            yield from render_ghost_race_frames(
                w13_traces,
                level_name="world_1_3",
                width_px=1152,
                height_px=648,
                subtitle="SPARSE REWARD KEY & GATE  |  ZERO DISTANCE SHAPING",
            )
        if r_traces:
            yield from _make_title_card(
                "ACT III  ·  CONTINUOUS CONTROL FLEET",
                "Rocket Lander: Continuous SAC/PPO/PETS-MPC vs Discretized DQN & Tile-Coded Q",
                [(get_style(a).short_name, get_style(a).color) for a in rocket_order],
                n_frames=45,
            )
            for fr in render_rocket_fleet_frames(r_traces, width_px=1024, height_px=600):
                yield _letterbox_frame(fr, 1152, 648)
        if m_traces:
            yield from _make_title_card(
                "ACT IV  ·  MULTI-AGENT COORDINATION (MARL)",
                "Switch & Coin Vault Arena: Independent IPPO vs CTDE MAPPO & QMIX",
                [(get_style(a).name, get_style(a).color) for a in marl_order],
                n_frames=45,
            )
            for fr in render_marl_comparison_frames(m_traces, substeps=3):
                yield _letterbox_frame(fr, 1152, 648)

    hero_mp4 = encode_mp4(full_reel_frames(), media_dir / "hero_race.mp4", fps=30, crf=21)
    outputs["hero_race_mp4"] = hero_mp4

    # Clean up temporary intermediate mp4s
    for tmp in media_dir.glob("_tmp_*.mp4"):
        tmp.unlink(missing_ok=True)

    return outputs
