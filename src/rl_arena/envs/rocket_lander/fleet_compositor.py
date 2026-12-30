"""Simultaneous Multi-Model Fleet Overlay Renderer for Rocket Lander."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from rl_arena.envs.rocket_lander.env import RocketLanderEnv
from rl_arena.envs.super_rl_bros.renderer import load_font
from rl_arena.visualization.palette import get_style, hex_to_rgb


@dataclass
class RocketTrace:
    algo_id: str
    xs: np.ndarray
    ys: np.ndarray
    angles: np.ndarray
    mains: np.ndarray
    sides: np.ndarray
    landed: np.ndarray
    crashed: np.ndarray
    scores: np.ndarray

    @property
    def length(self) -> int:
        return int(len(self.xs))

    def save_npz(self, path: str) -> None:
        np.savez_compressed(
            path,
            algo_id=self.algo_id,
            xs=self.xs,
            ys=self.ys,
            angles=self.angles,
            mains=self.mains,
            sides=self.sides,
            landed=self.landed,
            crashed=self.crashed,
            scores=self.scores,
        )

    @classmethod
    def load_npz(cls, path: str) -> "RocketTrace":
        d = np.load(path, allow_pickle=False)
        return cls(
            algo_id=str(d["algo_id"]),
            xs=d["xs"],
            ys=d["ys"],
            angles=d["angles"],
            mains=d["mains"],
            sides=d["sides"],
            landed=d["landed"],
            crashed=d["crashed"],
            scores=d["scores"],
        )


def _rot(px: float, py: float, angle: float) -> tuple[float, float]:
    c, s = math.cos(angle), math.sin(angle)
    return px * c - py * s, px * s + py * c


def render_rocket_fleet_frames(
    traces: list[RocketTrace],
    width_px: int = 1024,
    height_px: int = 600,
    hold_end_frames: int = 40,
) -> Iterator[np.ndarray]:
    """Yield RGB frames showing all continuous & discretized models descending together."""
    max_len = max((t.length for t in traces), default=1)
    total_frames = max_len + hold_end_frames

    top_h = 62
    ground_y = height_px - 68
    play_h = ground_y - top_h

    def world_to_px(wx: float, wy: float) -> tuple[int, int]:
        sx = int((wx + RocketLanderEnv.MAX_X) / (2.0 * RocketLanderEnv.MAX_X) * width_px)
        sy = int(ground_y - (wy / RocketLanderEnv.MAX_Y) * play_h)
        return sx, sy

    f_title = load_font(16)
    f_tag = load_font(11)
    f_hud = load_font(12, mono=True)

    # Static starfield coordinates
    rng = np.random.default_rng(42)
    stars = [(int(rng.integers(0, width_px)), int(rng.integers(top_h, ground_y - 40)), int(rng.integers(1, 3))) for _ in range(90)]

    for frame_idx in range(total_frames):
        img = Image.new("RGBA", (width_px, height_px), (10, 14, 28, 255))
        draw = ImageDraw.Draw(img)

        # Deep-space gradient
        for y in range(top_h, ground_y):
            t = (y - top_h) / max(play_h, 1)
            draw.line([(0, y), (width_px, y)], fill=(int(10 + 14 * t), int(14 + 20 * t), int(30 + 36 * t), 255))

        for sx, sy, sr in stars:
            alpha = 140 + int(60 * math.sin(frame_idx * 0.1 + sx))
            draw.ellipse([sx, sy, sx + sr, sy + sr], fill=(226, 236, 255, alpha))

        # Lunar terrain & glowing landing pad
        pad_x1, _ = world_to_px(-RocketLanderEnv.PAD_HALF_W, 0.0)
        pad_x2, _ = world_to_px(RocketLanderEnv.PAD_HALF_W, 0.0)
        terrain_pts = [
            (0, ground_y - 42),
            (int(width_px * 0.14), ground_y - 68),
            (int(width_px * 0.28), ground_y - 26),
            (pad_x1 - 24, ground_y),
            (pad_x2 + 24, ground_y),
            (int(width_px * 0.72), ground_y - 28),
            (int(width_px * 0.86), ground_y - 72),
            (width_px, ground_y - 38),
            (width_px, height_px),
            (0, height_px),
        ]
        draw.polygon(terrain_pts, fill=(38, 46, 68, 255), outline=(92, 108, 144, 255))
        draw.rectangle([pad_x1, ground_y - 4, pad_x2, ground_y + 5], fill=(0, 245, 212, 255))
        # Landing beacon flags
        for bx in (pad_x1, pad_x2):
            draw.line([(bx, ground_y), (bx, ground_y - 24)], fill=(248, 250, 252, 255), width=2)
            draw.ellipse([bx - 4, ground_y - 28, bx + 4, ground_y - 20], fill=(0, 245, 212, 255))

        overlay = Image.new("RGBA", (width_px, height_px), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)

        for tr in traces:
            style = get_style(tr.algo_id)
            rgb = hex_to_rgb(style.color)
            i = min(frame_idx, tr.length - 1)
            crashed = bool(tr.crashed[i])
            landed = bool(tr.landed[i])

            # Trajectory trail
            t0 = max(0, i - 24)
            pts = [world_to_px(float(tr.xs[k]), float(tr.ys[k])) for k in range(t0, i + 1)]
            for s in range(len(pts) - 1):
                a = int(160 * (s + 1) / len(pts))
                odraw.line([pts[s], pts[s + 1]], fill=(*rgb, a // 2 if crashed else a), width=3)

            cx, cy = world_to_px(float(tr.xs[i]), float(tr.ys[i]))
            ang = float(tr.angles[i])
            main = float(tr.mains[i])

            if crashed:
                # Crash ring
                odraw.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], outline=(248, 113, 113, 190), width=2)
                odraw.line([(cx - 6, cy - 6), (cx + 6, cy + 6)], fill=(248, 113, 113, 220), width=2)
                odraw.line([(cx - 6, cy + 6), (cx + 6, cy - 6)], fill=(248, 113, 113, 220), width=2)
            else:
                # Thruster flame
                if main > 0.05 and not landed:
                    flen = 12 + int(main * 22) + (frame_idx % 3) * 3
                    fpts = [(-5, 11), (5, 11), (0, 11 + flen)]
                    rfpts = [(cx + _rot(px, py, ang)[0], cy + _rot(px, py, ang)[1]) for px, py in fpts]
                    odraw.polygon(rfpts, fill=(255, 186, 56, 225))
                # Rocket hull polygon
                hull = [(0, -14), (8, 8), (5, 11), (-5, 11), (-8, 8)]
                rhull = [(cx + _rot(px, py, ang)[0], cy + _rot(px, py, ang)[1]) for px, py in hull]
                odraw.polygon(rhull, fill=(*rgb, 235), outline=(248, 250, 252, 255))
                # Name tag
                odraw.text((cx + 12, cy - 12), style.short_name, fill=(*rgb, 255), font=f_tag)

        img = Image.alpha_composite(img, overlay)

        # Header + Scoreboard
        hud = Image.new("RGBA", (width_px, height_px), (0, 0, 0, 0))
        hdraw = ImageDraw.Draw(hud)
        hdraw.rectangle([0, 0, width_px, top_h], fill=(12, 16, 28, 242))
        hdraw.line([(0, top_h - 1), (width_px, top_h - 1)], fill=(48, 62, 94, 255), width=2)
        hdraw.text((18, 18), "ROCKET LANDER FLEET  ·  SIMULTANEOUS CONTINUOUS CONTROL", fill=(248, 250, 252, 255), font=f_title)
        hdraw.text((width_px - 220, 21), f"STEP {min(frame_idx, max_len):03d}/{max_len:03d}", fill=(148, 163, 184, 255), font=f_hud)

        # Right status card
        ranked = sorted(
            traces,
            key=lambda t: (
                2 if t.landed[min(frame_idx, t.length - 1)] else (0 if t.crashed[min(frame_idx, t.length - 1)] else 1),
                float(t.scores[min(frame_idx, t.length - 1)]),
            ),
            reverse=True,
        )
        lb_w, row_h = 232, 20
        lb_h = 26 + len(ranked) * row_h + 8
        lx, ly = width_px - lb_w - 14, top_h + 14
        hdraw.rounded_rectangle([lx, ly, lx + lb_w, ly + lb_h], radius=10, fill=(10, 14, 24, 202), outline=(56, 72, 108, 220))
        hdraw.text((lx + 12, ly + 6), "FLEET TELEMETRY", fill=(203, 213, 225, 255), font=f_hud)
        for idx, tr in enumerate(ranked):
            st = get_style(tr.algo_id)
            rgb = hex_to_rgb(st.color)
            i = min(frame_idx, tr.length - 1)
            ry = ly + 26 + idx * row_h
            hdraw.ellipse([lx + 12, ry + 4, lx + 21, ry + 13], fill=(*rgb, 255))
            hdraw.text((lx + 28, ry + 2), f"{st.short_name:<10}", fill=(242, 246, 252, 255), font=f_hud)
            if tr.landed[i]:
                tag, col = "LANDED", (0, 245, 212, 255)
            elif tr.crashed[i]:
                tag, col = "CRASH", (248, 113, 113, 255)
            else:
                tag, col = f"Y={tr.ys[i]:.2f}", (203, 213, 225, 255)
            hdraw.text((lx + lb_w - 72, ry + 2), tag, fill=col, font=f_hud)

        img = Image.alpha_composite(img, hud)
        yield np.asarray(img.convert("RGB"), dtype=np.uint8)
