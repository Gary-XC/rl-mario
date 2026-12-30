"""Side-by-side Split-Screen Multi-Agent Coordination Renderer (IPPO vs MAPPO vs QMIX)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from rl_arena.envs.marl_arena.env import SwitchCoinArenaEnv
from rl_arena.envs.super_rl_bros.renderer import load_font
from rl_arena.visualization.palette import get_style, hex_to_rgb


@dataclass
class MARLTrace:
    algo_id: str
    positions: np.ndarray  # [T, N_AGENTS, 2]
    courtyard_masks: np.ndarray  # [T, 3]
    vault_masks: np.ndarray  # [T, 6]
    diamonds: np.ndarray  # [T]
    open_ns: np.ndarray  # [T]
    open_ss: np.ndarray  # [T]
    scores: np.ndarray  # [T]
    vault_counts: np.ndarray  # [T]

    @property
    def length(self) -> int:
        return int(len(self.scores))

    def save_npz(self, path: str) -> None:
        np.savez_compressed(
            path,
            algo_id=self.algo_id,
            positions=self.positions,
            courtyard_masks=self.courtyard_masks,
            vault_masks=self.vault_masks,
            diamonds=self.diamonds,
            open_ns=self.open_ns,
            open_ss=self.open_ss,
            scores=self.scores,
            vault_counts=self.vault_counts,
        )

    @classmethod
    def load_npz(cls, path: str) -> "MARLTrace":
        d = np.load(path, allow_pickle=False)
        return cls(
            algo_id=str(d["algo_id"]),
            positions=d["positions"],
            courtyard_masks=d["courtyard_masks"],
            vault_masks=d["vault_masks"],
            diamonds=d["diamonds"],
            open_ns=d["open_ns"],
            open_ss=d["open_ss"],
            scores=d["scores"],
            vault_counts=d["vault_counts"],
        )


def _draw_arena_panel(
    draw: ImageDraw.ImageDraw,
    tr: MARLTrace,
    step_f: float,
    ox: int,
    oy: int,
    cell: int,
    panel_w: int,
) -> None:
    style = get_style(tr.algo_id)
    rgb = hex_to_rgb(style.color)
    t0 = min(int(step_f), tr.length - 1)
    t1 = min(t0 + 1, tr.length - 1)
    frac = step_f - int(step_f)

    f_head = load_font(15)
    f_hud = load_font(12, mono=True)
    f_sm = load_font(10)

    # Panel title badge (compact so title and score never collide)
    short_tag = "CTDE" if "CTDE" in style.paradigm else "Indep"
    draw.rounded_rectangle([ox, oy - 48, ox + panel_w, oy - 8], radius=8, fill=(18, 24, 40, 255), outline=(*rgb, 255), width=2)
    draw.ellipse([ox + 12, oy - 34, ox + 24, oy - 22], fill=(*rgb, 255))
    draw.text((ox + 32, oy - 38), f"{style.name} · {short_tag}", fill=(248, 250, 252, 255), font=f_head)
    draw.text(
        (ox + panel_w - 170, oy - 35),
        f"SCORE {tr.scores[t0]:5.1f} | V:{int(tr.vault_counts[t0])}/7",
        fill=(0, 245, 212, 255) if tr.vault_counts[t0] >= 5 else (203, 213, 225, 255),
        font=f_hud,
    )

    open_n = bool(tr.open_ns[t0])
    open_s = bool(tr.open_ss[t0])

    # Grid floor
    for r in range(SwitchCoinArenaEnv.ROWS):
        for c in range(SwitchCoinArenaEnv.COLS):
            x1, y1 = ox + c * cell, oy + r * cell
            x2, y2 = x1 + cell, y1 + cell
            if c > SwitchCoinArenaEnv.WALL_COL:
                fill = (42, 34, 24, 255)  # Golden vault floor
            elif c == SwitchCoinArenaEnv.WALL_COL:
                if (r, c) == SwitchCoinArenaEnv.GATE_N:
                    fill = (32, 92, 74, 255) if open_n else (168, 42, 52, 255)
                elif (r, c) == SwitchCoinArenaEnv.GATE_S:
                    fill = (32, 92, 74, 255) if open_s else (168, 42, 52, 255)
                else:
                    fill = (54, 64, 88, 255)
            else:
                fill = (24, 32, 52, 255)
            draw.rectangle([x1, y1, x2, y2], fill=fill, outline=(36, 46, 70, 255), width=1)

    # Pressure Switches + laser connection line when active
    for sw_pos, gate_pos, active, label in (
        (SwitchCoinArenaEnv.SWITCH_A, SwitchCoinArenaEnv.GATE_N, open_n, "SW-A"),
        (SwitchCoinArenaEnv.SWITCH_B, SwitchCoinArenaEnv.GATE_S, open_s, "SW-B"),
    ):
        sx = ox + sw_pos[1] * cell + cell // 2
        sy = oy + sw_pos[0] * cell + cell // 2
        gx = ox + gate_pos[1] * cell + cell // 2
        gy = oy + gate_pos[0] * cell + cell // 2
        sw_col = (0, 245, 212, 255) if active else (245, 158, 11, 200)
        draw.rounded_rectangle([sx - 15, sy - 15, sx + 15, sy + 15], radius=6, fill=(20, 30, 48, 255), outline=sw_col, width=3)
        draw.text((sx - 13, sy - 6), label, fill=sw_col, font=f_sm)
        if active:
            draw.line([(sx + 15, sy), (gx - 15, gy)], fill=(0, 245, 212, 180), width=3)

    # Courtyard coins (bronze)
    for idx, (r, c) in enumerate(SwitchCoinArenaEnv.COURTYARD_COINS):
        if tr.courtyard_masks[t0, idx]:
            cx, cy = ox + c * cell + cell // 2, oy + r * cell + cell // 2
            draw.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(196, 132, 82, 255), outline=(245, 208, 166, 255))

    # Vault coins (bright gold)
    for idx, (r, c) in enumerate(SwitchCoinArenaEnv.VAULT_COINS):
        if tr.vault_masks[t0, idx]:
            cx, cy = ox + c * cell + cell // 2, oy + r * cell + cell // 2
            draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(255, 214, 52, 255), outline=(255, 248, 196, 255), width=2)

    # Central Diamond
    if tr.diamonds[t0]:
        r, c = SwitchCoinArenaEnv.DIAMOND
        cx, cy = ox + c * cell + cell // 2, oy + r * cell + cell // 2
        draw.polygon([(cx, cy - 13), (cx + 12, cy), (cx, cy + 13), (cx - 12, cy)], fill=(56, 238, 255, 255), outline=(255, 255, 255, 255))

    # Smoothly interpolated 3 Agents
    agent_cols = [(96, 165, 250), (52, 211, 153), (244, 114, 182)]
    for i in range(SwitchCoinArenaEnv.N_AGENTS):
        r = tr.positions[t0, i, 0] * (1.0 - frac) + tr.positions[t1, i, 0] * frac
        c = tr.positions[t0, i, 1] * (1.0 - frac) + tr.positions[t1, i, 1] * frac
        cx = int(ox + (c + 0.5) * cell)
        cy = int(oy + (r + 0.5) * cell)
        acol = agent_cols[i % len(agent_cols)]
        draw.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=(*acol, 255), outline=(255, 255, 255, 255), width=2)
        draw.text((cx - 4, cy - 6), f"A{i+1}", fill=(12, 16, 28, 255), font=f_sm)


def render_marl_comparison_frames(
    traces: list[MARLTrace],
    substeps: int = 3,
    hold_end_frames: int = 30,
) -> Iterator[np.ndarray]:
    """Yield side-by-side split-screen frames comparing up to 3 MARL algorithms simultaneously."""
    panels = traces[:3]
    n = len(panels)
    cell = 42 if n == 3 else 48
    panel_w = SwitchCoinArenaEnv.COLS * cell
    panel_h = SwitchCoinArenaEnv.ROWS * cell
    gap = 24
    margin_x = 24
    top_h = 114
    bot_h = 34

    width_px = margin_x * 2 + n * panel_w + (n - 1) * gap
    height_px = top_h + panel_h + bot_h
    # Ensure even dimensions for H.264 libx264
    width_px += width_px % 2
    height_px += height_px % 2

    max_steps = max((t.length for t in panels), default=1)
    total_frames = (max_steps - 1) * substeps + 1 + hold_end_frames

    f_title = load_font(17)
    f_sub = load_font(12, mono=True)

    for fi in range(total_frames):
        step_f = min(fi / substeps, max_steps - 1.0)
        img = Image.new("RGBA", (width_px, height_px), (12, 16, 28, 255))
        draw = ImageDraw.Draw(img)

        draw.text(
            (margin_x, 14),
            "MULTI-AGENT SWITCH & COIN ARENA  ·  INDEPENDENT vs CTDE COORDINATION",
            fill=(248, 250, 252, 255),
            font=f_title,
        )
        draw.text(
            (margin_x, 38),
            "Hold Switch A/B (cyan) to open Vault Laser Gates so teammates collect Gold (+9) & Diamond (+20)",
            fill=(148, 163, 184, 255),
            font=f_sub,
        )
        draw.text(
            (width_px - 140, 16),
            f"STEP {int(step_f):02d}/{max_steps:02d}",
            fill=(0, 245, 212, 255),
            font=f_sub,
        )

        for idx, tr in enumerate(panels):
            ox = margin_x + idx * (panel_w + gap)
            _draw_arena_panel(draw, tr, step_f, ox, top_h, cell, panel_w)

        yield np.asarray(img.convert("RGB"), dtype=np.uint8)
