"""Simultaneous Multi-Model Ghost-Race Compositor for Super RL Bros.

Renders ALL trained RL algorithms racing head-to-head in the exact same scrolling world
with glowing motion trails, de-overlapped nameplates, a full-course top minimap progress bar,
and a live dynamically-reordering leaderboard HUD.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from rl_arena.envs.super_rl_bros.levels import LevelSpec, get_level
from rl_arena.envs.super_rl_bros.renderer import (
    build_hero_sprite,
    load_font,
    render_world_backdrop,
)
from rl_arena.visualization.palette import get_style, hex_to_rgb


@dataclass
class AgentTrace:
    """Recorded single-episode trajectory for one model."""

    algo_id: str
    xs: np.ndarray  # [T]
    ys: np.ndarray  # [T]
    vxs: np.ndarray  # [T]
    vys: np.ndarray  # [T]
    facings: np.ndarray  # [T]
    on_grounds: np.ndarray  # [T] bool
    alives: np.ndarray  # [T] bool
    wons: np.ndarray  # [T] bool
    has_keys: np.ndarray  # [T] bool
    scores: np.ndarray  # [T]
    progress: np.ndarray  # [T] 0..1

    @property
    def length(self) -> int:
        return int(len(self.xs))

    def save_npz(self, path: str) -> None:
        np.savez_compressed(
            path,
            algo_id=self.algo_id,
            xs=self.xs,
            ys=self.ys,
            vxs=self.vxs,
            vys=self.vys,
            facings=self.facings,
            on_grounds=self.on_grounds,
            alives=self.alives,
            wons=self.wons,
            has_keys=self.has_keys,
            scores=self.scores,
            progress=self.progress,
        )

    @classmethod
    def load_npz(cls, path: str) -> "AgentTrace":
        d = np.load(path, allow_pickle=False)
        return cls(
            algo_id=str(d["algo_id"]),
            xs=d["xs"],
            ys=d["ys"],
            vxs=d["vxs"],
            vys=d["vys"],
            facings=d["facings"],
            on_grounds=d["on_grounds"],
            alives=d["alives"],
            wons=d["wons"],
            has_keys=d["has_keys"],
            scores=d["scores"],
            progress=d["progress"],
        )


def _deoverlap_labels(items: list[tuple[int, int, str, tuple[int, int, int]]]) -> list[tuple[int, int, str, tuple[int, int, int]]]:
    """Gently push overlapping nameplate rectangles apart vertically so every tag stays legible."""
    placed: list[tuple[int, int, str, tuple[int, int, int]]] = []
    # Sort right-to-left (leader gets highest priority placement)
    for sx, sy, text, rgb in sorted(items, key=lambda it: -it[0]):
        cur_y = sy
        for _ in range(8):
            clash = False
            for px, py, _, _ in placed:
                if abs(sx - px) < 62 and abs(cur_y - py) < 19:
                    cur_y -= 20
                    clash = True
                    break
            if not clash:
                break
        placed.append((sx, max(96, cur_y), text, rgb))
    return placed


def render_ghost_race_frames(
    traces: list[AgentTrace],
    level_name: str = "world_1_1",
    width_px: int = 1152,
    height_px: int = 648,
    subtitle: str | None = None,
    hold_end_frames: int = 45,
) -> Iterator[np.ndarray]:
    """Yield RGB uint8 frames [H, W, 3] of all agents racing simultaneously."""
    level: LevelSpec = get_level(level_name)
    top_margin_px = 96
    tile_px = (height_px - top_margin_px) // level.height
    # Recompute exact top margin so ground sits flush at bottom
    top_margin_px = height_px - tile_px * level.height

    max_len = max((t.length for t in traces), default=1)
    # Stop shortly after all winners finish or max_len reached
    total_frames = max_len + hold_end_frames

    cam_x = 0.0
    view_tiles = width_px / tile_px

    f_title = load_font(17)
    f_sub = load_font(12, mono=True)
    f_tag = load_font(11)
    f_hud = load_font(12, mono=True)
    f_hud_bold = load_font(13)

    # Track finish frame for each winner
    finish_tick: dict[str, int] = {}
    for tr in traces:
        won_idx = np.where(tr.wons)[0]
        if len(won_idx) > 0:
            finish_tick[tr.algo_id] = int(won_idx[0])

    for frame_idx in range(total_frames):
        # Determine leader position among alive or winning agents for smooth camera tracking
        active_xs = []
        any_key = False
        for tr in traces:
            i = min(frame_idx, tr.length - 1)
            if tr.alives[i] or tr.wons[i]:
                active_xs.append(float(tr.xs[i]))
            if tr.has_keys[i]:
                any_key = True
        if not active_xs:
            active_xs = [float(tr.xs[min(frame_idx, tr.length - 1)]) for tr in traces]

        leader_x = max(active_xs)
        target_cam = np.clip(leader_x - view_tiles * 0.58, 0.0, max(0.0, level.width - view_tiles))
        cam_x = target_cam if frame_idx == 0 else (0.86 * cam_x + 0.14 * target_cam)

        img = render_world_backdrop(
            level=level,
            cam_x=cam_x,
            width_px=width_px,
            height_px=height_px,
            tile_px=tile_px,
            top_margin_px=top_margin_px,
            tick=frame_idx,
            gate_open=any_key,
        )
        overlay = Image.new("RGBA", (width_px, height_px), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)

        # Draw glowing motion trails first (sorted back-to-front so leader sits on top)
        ranked_traces = sorted(
            traces,
            key=lambda tr: (
                1 if tr.wons[min(frame_idx, tr.length - 1)] else 0,
                -finish_tick.get(tr.algo_id, 999999) if tr.wons[min(frame_idx, tr.length - 1)] else 0,
                float(tr.progress[min(frame_idx, tr.length - 1)]),
            ),
        )

        label_candidates: list[tuple[int, int, str, tuple[int, int, int]]] = []

        for tr in ranked_traces:
            style = get_style(tr.algo_id)
            rgb = hex_to_rgb(style.color)
            i = min(frame_idx, tr.length - 1)
            alive = bool(tr.alives[i])
            won = bool(tr.wons[i])

            # Motion trail (last 14 ticks)
            t0 = max(0, i - 14)
            pts: list[tuple[int, int]] = []
            for k in range(t0, i + 1):
                sx = int((tr.xs[k] + 0.36 - cam_x) * tile_px)
                sy = top_margin_px + int((tr.ys[k] + 0.50) * tile_px)
                pts.append((sx, sy))
            if len(pts) >= 2:
                for seg in range(len(pts) - 1):
                    alpha = int(170 * (seg + 1) / len(pts))
                    if not alive and not won:
                        alpha = alpha // 3
                    odraw.line([pts[seg], pts[seg + 1]], fill=(*rgb, alpha), width=4)

        img = Image.alpha_composite(img, overlay)

        # Composite hero sprites (back-to-front)
        sprite_overlay = Image.new("RGBA", (width_px, height_px), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(sprite_overlay)
        for tr in ranked_traces:
            style = get_style(tr.algo_id)
            rgb = hex_to_rgb(style.color)
            i = min(frame_idx, tr.length - 1)
            x = float(tr.xs[i])
            y = float(tr.ys[i])
            alive = bool(tr.alives[i])
            won = bool(tr.wons[i])

            sx = int((x - cam_x) * tile_px)
            sy = top_margin_px + int(y * tile_px)
            if -tile_px <= sx <= width_px + tile_px and sy < height_px + tile_px:
                if not alive and not won:
                    pose = "ko"
                elif not bool(tr.on_grounds[i]):
                    pose = "jump"
                elif abs(float(tr.vxs[i])) > 0.04:
                    pose = "run1" if (frame_idx // 4) % 2 == 0 else "run0"
                else:
                    pose = "run0"

                sp = build_hero_sprite(rgb, pose=pose, facing=int(tr.facings[i]), tile_px=tile_px)
                if not alive and not won:
                    # Ghost out eliminated models
                    r_ch, g_ch, b_ch, a_ch = sp.split()
                    a_ch = a_ch.point(lambda v: v // 3)
                    sp = Image.merge("RGBA", (r_ch, g_ch, b_ch, a_ch))
                    sy = min(sy, height_px - tile_px)
                sprite_overlay.alpha_composite(sp, (sx, max(top_margin_px, sy - 2)))

                if alive or won:
                    label_candidates.append((sx + tile_px // 2, sy - 18, style.short_name, rgb))

        # Draw de-overlapped crisp pill nameplates above active characters
        for lx, ly, text, rgb in _deoverlap_labels(label_candidates):
            bbox = sdraw.textbbox((0, 0), text, font=f_tag)
            tw = bbox[2] - bbox[0]
            x1, y1, x2, y2 = lx - tw // 2 - 6, ly - 2, lx + tw // 2 + 6, ly + 15
            sdraw.rounded_rectangle(
                [x1, y1, x2, y2], radius=6, fill=(14, 18, 30, 215), outline=(*rgb, 255), width=2
            )
            sdraw.text((x1 + 6, y1 + 1), text, fill=(248, 250, 252, 255), font=f_tag)

        img = Image.alpha_composite(img, sprite_overlay)

        # -------------------------------------------------------------------
        # Top HUD Bar: Title + Full-Course Progress Minimap + Live Leaderboard
        # -------------------------------------------------------------------
        hud = Image.new("RGBA", (width_px, height_px), (0, 0, 0, 0))
        hdraw = ImageDraw.Draw(hud)

        # Sleek dark top header bar
        hdraw.rectangle([0, 0, width_px, top_margin_px], fill=(12, 16, 28, 245))
        hdraw.line([(0, top_margin_px - 1), (width_px, top_margin_px - 1)], fill=(48, 62, 94, 255), width=2)

        header_title = f"SUPER RL BROS  ·  {level.title.upper()}"
        hdraw.text((18, 10), header_title, fill=(248, 250, 252, 255), font=f_title)
        sub_txt = subtitle or f"SIMULTANEOUS {len(traces)}-PARADIGM RACE  |  TICK {min(frame_idx, max_len):03d}/{max_len:03d}"
        hdraw.text((width_px - 390, 13), sub_txt, fill=(148, 163, 184, 255), font=f_sub)

        # Full-course progress minimap track (y = 46..78)
        bar_x1, bar_x2 = 22, width_px - 22
        bar_y = 64
        bar_w = bar_x2 - bar_x1
        hdraw.rounded_rectangle([bar_x1, bar_y - 4, bar_x2, bar_y + 4], radius=4, fill=(34, 44, 68, 255))
        hdraw.text((bar_x1, bar_y - 22), "START", fill=(148, 163, 184, 255), font=f_tag)
        hdraw.text((bar_x2 - 42, bar_y - 22), "FLAG", fill=(0, 245, 212, 255), font=f_tag)
        # Flag pole icon on minimap right
        hdraw.line([(bar_x2 - 2, bar_y - 10), (bar_x2 - 2, bar_y + 10)], fill=(0, 245, 212, 255), width=3)

        # Draw progress dots for EVERY model on the minimap
        for rank_rev, tr in enumerate(ranked_traces):
            style = get_style(tr.algo_id)
            rgb = hex_to_rgb(style.color)
            i = min(frame_idx, tr.length - 1)
            prog = float(tr.progress[i])
            alive = bool(tr.alives[i])
            won = bool(tr.wons[i])
            mx = bar_x1 + int(prog * (bar_w - 6))
            r_dot = 7 if (rank_rev == len(ranked_traces) - 1) else 5
            if alive or won:
                hdraw.ellipse(
                    [mx - r_dot, bar_y - r_dot, mx + r_dot, bar_y + r_dot],
                    fill=(*rgb, 255),
                    outline=(255, 255, 255, 255) if won else (12, 16, 28, 255),
                    width=2,
                )
            else:
                # Eliminated X marker on minimap
                hdraw.line([(mx - 4, bar_y - 4), (mx + 4, bar_y + 4)], fill=(*rgb, 180), width=2)
                hdraw.line([(mx - 4, bar_y + 4), (mx + 4, bar_y - 4)], fill=(*rgb, 180), width=2)

        # Live Leaderboard Panel (top-right inside playfield, compact translucent glass card)
        leaders = list(reversed(ranked_traces))
        lb_rows = min(len(leaders), 12)
        lb_w = 248
        row_h = 19
        lb_h = 28 + lb_rows * row_h + 8
        lb_x1 = width_px - lb_w - 14
        lb_y1 = top_margin_px + 12
        hdraw.rounded_rectangle(
            [lb_x1, lb_y1, lb_x1 + lb_w, lb_y1 + lb_h],
            radius=10,
            fill=(10, 14, 24, 198),
            outline=(56, 72, 108, 220),
            width=1,
        )
        hdraw.text((lb_x1 + 12, lb_y1 + 7), "LIVE RACE STANDINGS", fill=(203, 213, 225, 255), font=f_hud_bold)

        for rank, tr in enumerate(leaders[:lb_rows], start=1):
            style = get_style(tr.algo_id)
            rgb = hex_to_rgb(style.color)
            i = min(frame_idx, tr.length - 1)
            prog_pct = int(round(float(tr.progress[i]) * 100))
            won = bool(tr.wons[i])
            alive = bool(tr.alives[i])
            ry = lb_y1 + 28 + (rank - 1) * row_h

            # Color badge dot
            hdraw.ellipse([lb_x1 + 12, ry + 4, lb_x1 + 22, ry + 14], fill=(*rgb, 255))
            name_col = (248, 250, 252, 255) if (alive or won) else (130, 142, 162, 255)
            hdraw.text((lb_x1 + 28, ry + 2), f"{rank:2d}. {style.short_name:<11}", fill=name_col, font=f_hud)

            if won:
                status_txt = f"FLAG {finish_tick[tr.algo_id]/30.0:4.1f}s"
                s_col = (0, 245, 212, 255)
            elif alive:
                status_txt = f"{prog_pct:3d}%"
                s_col = (226, 232, 240, 255)
            else:
                status_txt = f"KO {prog_pct:2d}%"
                s_col = (248, 113, 113, 220)
            hdraw.text((lb_x1 + lb_w - 76, ry + 2), status_txt, fill=s_col, font=f_hud)

        img = Image.alpha_composite(img, hud)
        yield np.asarray(img.convert("RGB"), dtype=np.uint8)
