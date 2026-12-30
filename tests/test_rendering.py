"""Tests verifying ghost-race, rocket fleet, MARL split-screen compositors and ffmpeg encoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rl_arena.core.registry import make_agent
from rl_arena.envs.marl_arena.renderer import render_marl_comparison_frames
from rl_arena.envs.rocket_lander.fleet_compositor import render_rocket_fleet_frames
from rl_arena.envs.super_rl_bros.race_compositor import render_ghost_race_frames
from rl_arena.training.evaluator import (
    record_marl_trace,
    record_platformer_trace,
    record_rocket_trace,
)
from rl_arena.visualization.video_builder import encode_mp4, mp4_to_gif


def test_super_rl_bros_compositor_and_ffmpeg(tmp_path: Path) -> None:
    traces = [
        record_platformer_trace("world_1_1", aid, make_agent("super_rl_bros_1_1", aid), seed=42)
        for aid in ("ppo", "dqn", "q_learning")
    ]
    # Short slice for fast test
    frames = []
    for i, fr in enumerate(render_ghost_race_frames(traces, level_name="world_1_1", width_px=640, height_px=360, hold_end_frames=2)):
        assert fr.shape == (360, 640, 3)
        assert fr.dtype == np.uint8
        frames.append(fr)
        if i >= 14:
            break

    mp4 = encode_mp4(frames, tmp_path / "race.mp4", fps=15)
    assert mp4.exists() and mp4.stat().st_size > 1000
    gif = mp4_to_gif(mp4, tmp_path / "race.gif", fps=10, width=480)
    assert gif.exists() and gif.stat().st_size > 1000


def test_rocket_fleet_and_marl_renderers() -> None:
    r_traces = [
        record_rocket_trace(aid, make_agent("rocket_lander", aid), seed=101)
        for aid in ("sac", "ppo", "dqn")
    ]
    first_r = next(render_rocket_fleet_frames(r_traces, width_px=640, height_px=400, hold_end_frames=1))
    assert first_r.shape == (400, 640, 3)

    m_traces = [
        record_marl_trace(aid, make_agent("marl_arena", aid), seed=77)
        for aid in ("ippo", "mappo", "qmix")
    ]
    first_m = next(render_marl_comparison_frames(m_traces, substeps=2, hold_end_frames=1))
    assert first_m.ndim == 3 and first_m.shape[2] == 3
