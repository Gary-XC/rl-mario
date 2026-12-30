"""Crisp retro 16-bit-inspired procedural pixel-art sprite & world renderer using Pillow."""

from __future__ import annotations

import math
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from rl_arena.envs.super_rl_bros.levels import (
    TILE_BRICK,
    TILE_GATE,
    TILE_GROUND,
    TILE_PIPE_BODY,
    TILE_PIPE_TOP,
    TILE_QBLOCK,
    TILE_STAIR,
    LevelSpec,
)

FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


@lru_cache(maxsize=32)
def load_font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = FONT_MONO_PATH if mono else FONT_BOLD_PATH
    try:
        return ImageFont.truetype(path, size=size)
    except OSError:
        return ImageFont.load_default()


def _darken(rgb: tuple[int, int, int], factor: float = 0.65) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(c * factor))) for c in rgb)  # type: ignore[return-value]


def _lighten(rgb: tuple[int, int, int], factor: float = 0.35) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(c + (255 - c) * factor))) for c in rgb)  # type: ignore[return-value]


@lru_cache(maxsize=256)
def build_hero_sprite(
    color: tuple[int, int, int],
    pose: str = "run0",
    facing: int = 1,
    tile_px: int = 36,
) -> Image.Image:
    """Render a charming pixel-art platformer runner tinted in the algorithm's signature color."""
    w = int(tile_px * 0.85)
    h = int(tile_px * 1.0)
    grid_w, grid_h = 12, 14
    img = Image.new("RGBA", (grid_w, grid_h), (0, 0, 0, 0))
    px = img.load()

    cap = color
    cap_hi = _lighten(color, 0.45)
    shirt = _darken(color, 0.72)
    skin = (255, 212, 168)
    eye = (22, 24, 34)
    shoe = (72, 46, 28)
    white = (248, 250, 252)
    outline = (18, 22, 32)

    def put(x: int, y: int, c: tuple[int, int, int], a: int = 255) -> None:
        if 0 <= x < grid_w and 0 <= y < grid_h:
            px[x, y] = (c[0], c[1], c[2], a)

    # Cap + brim
    for x in range(3, 9):
        put(x, 1, cap)
    for x in range(2, 10):
        put(x, 2, cap)
    put(4, 1, cap_hi)
    put(5, 1, cap_hi)
    put(9, 2, cap_hi)  # forward brim

    # Head & face
    for y in range(3, 6):
        for x in range(3, 9):
            put(x, y, skin)
    put(7, 3, eye)
    put(7, 4, eye)
    put(3, 3, outline)
    put(3, 4, outline)

    # Torso & overalls
    for y in range(6, 10):
        for x in range(3, 9):
            put(x, y, cap if (y >= 8 or x in (4, 7)) else shirt)
    put(4, 7, white)  # overall button
    put(7, 7, white)

    # Arms & legs per pose
    if pose == "jump":
        put(9, 5, skin)
        put(10, 4, skin)
        put(2, 7, skin)
        for x in range(2, 5):
            put(x, 10, cap)
            put(x, 11, shoe)
        for x in range(7, 10):
            put(x, 11, cap)
            put(x, 12, shoe)
    elif pose == "run1":
        put(9, 7, skin)
        put(2, 8, skin)
        for x in range(2, 5):
            put(x, 10, cap)
            put(x, 11, shoe)
            put(x, 12, shoe)
        for x in range(7, 10):
            put(x, 10, cap)
            put(x, 11, cap)
            put(x, 12, shoe)
    elif pose == "ko":
        for x in range(2, 10):
            put(x, 11, (220, 60, 60))
    else:  # run0 / idle
        put(9, 8, skin)
        put(2, 8, skin)
        for x in range(3, 6):
            put(x, 10, cap)
            put(x, 11, cap)
            put(x, 12, shoe)
        for x in range(6, 9):
            put(x, 10, cap)
            put(x, 11, cap)
            put(x, 12, shoe)

    if facing < 0:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return img.resize((w, h), resample=Image.Resampling.NEAREST)


@lru_cache(maxsize=64)
def build_goomba_sprite(frame: int = 0, tile_px: int = 36) -> Image.Image:
    """Cute menacing retro stompable patrol enemy."""
    w = int(tile_px * 0.88)
    h = int(tile_px * 0.88)
    img = Image.new("RGBA", (12, 12), (0, 0, 0, 0))
    px = img.load()
    brown = (168, 86, 42)
    dark = (108, 48, 22)
    tan = (242, 206, 158)
    eye = (20, 20, 25)
    white = (250, 250, 250)

    def put(x: int, y: int, c: tuple[int, int, int]) -> None:
        if 0 <= x < 12 and 0 <= y < 12:
            px[x, y] = (*c, 255)

    # Mushroom dome
    for x in range(4, 8):
        put(x, 1, brown)
    for x in range(3, 9):
        put(x, 2, brown)
    for y in range(3, 7):
        for x in range(2, 10):
            put(x, y, brown)
    for x in range(1, 11):
        put(x, 6, dark)
    # Angry brows + eyes
    put(3, 4, white)
    put(4, 4, eye)
    put(7, 4, eye)
    put(8, 4, white)
    put(3, 3, eye)
    put(8, 3, eye)
    # Stem
    for y in range(7, 10):
        for x in range(4, 8):
            put(x, y, tan)
    # Alternating feet
    if frame % 2 == 0:
        for x in range(2, 5):
            put(x, 10, eye)
            put(x, 11, eye)
        for x in range(7, 10):
            put(x, 9, eye)
            put(x, 10, eye)
    else:
        for x in range(2, 5):
            put(x, 9, eye)
            put(x, 10, eye)
        for x in range(7, 10):
            put(x, 10, eye)
            put(x, 11, eye)

    return img.resize((w, h), resample=Image.Resampling.NEAREST)


def render_world_backdrop(
    level: LevelSpec,
    cam_x: float,
    width_px: int,
    height_px: int,
    tile_px: int,
    top_margin_px: int,
    tick: int,
    gate_open: bool = False,
) -> Image.Image:
    """Render scrolling sky, parallax hills/clouds, tiles, pipes, coins, flagpole & castle."""
    img = Image.new("RGBA", (width_px, height_px), (24, 34, 62, 255))
    draw = ImageDraw.Draw(img)

    # Rich dusk-arcade sky gradient (high contrast so neon/vivid agent colors pop!)
    play_h = height_px - top_margin_px
    for y in range(top_margin_px, height_px):
        t = (y - top_margin_px) / max(play_h, 1)
        r = int(26 + 38 * t)
        g = int(42 + 78 * t)
        b = int(88 + 92 * t)
        draw.line([(0, y), (width_px, y)], fill=(r, g, b, 255))

    # Parallax clouds
    for i in range(18):
        cx = int(((i * 220 - cam_x * tile_px * 0.28) % (width_px + 260)) - 130)
        cy = top_margin_px + 38 + (i % 3) * 42
        draw.rounded_rectangle(
            [cx, cy, cx + 88, cy + 28], radius=14, fill=(215, 232, 255, 58)
        )
        draw.rounded_rectangle(
            [cx + 18, cy - 14, cx + 68, cy + 16], radius=12, fill=(225, 240, 255, 68)
        )

    # Parallax distant hills
    ground_screen_y = top_margin_px + 12 * tile_px
    for i in range(14):
        hx = int(((i * 280 - cam_x * tile_px * 0.45) % (width_px + 340)) - 170)
        hh = 75 + (i % 3) * 32
        draw.pieslice(
            [hx, ground_screen_y - hh, hx + 220, ground_screen_y + hh],
            180,
            360,
            fill=(30, 82, 92, 165),
        )

    # Visible tile columns
    start_tx = max(0, int(math.floor(cam_x)) - 1)
    end_tx = min(level.width, int(math.ceil(cam_x + width_px / tile_px)) + 2)

    # Shade empty pit chasms at ground rows (12..13) dark abyssal slate so pits pop unmistakably
    for tx in range(start_tx, end_tx):
        if int(level.tiles[12, tx]) == 0:
            sx = int((tx - cam_x) * tile_px)
            sy = top_margin_px + 12 * tile_px
            draw.rectangle([sx, sy, sx + tile_px, height_px], fill=(10, 14, 26, 255))
            draw.rectangle([sx, sy, sx + tile_px, sy + 4], fill=(248, 113, 113, 110))

    for ty in range(level.height):
        sy = top_margin_px + ty * tile_px
        for tx in range(start_tx, end_tx):
            tid = int(level.tiles[ty, tx])
            if tid == 0:
                continue
            sx = int((tx - cam_x) * tile_px)
            x2, y2 = sx + tile_px, sy + tile_px

            if tid == TILE_GROUND:
                if ty == 12:
                    # Lush grassy top + rich earth brick below
                    draw.rectangle([sx, sy, x2, sy + 7], fill=(56, 178, 86, 255))
                    draw.rectangle([sx, sy + 7, x2, y2], fill=(134, 78, 44, 255))
                    draw.rectangle([sx, sy, x2, sy + 3], fill=(98, 224, 120, 255))
                else:
                    draw.rectangle([sx, sy, x2, y2], fill=(112, 62, 34, 255))
                draw.rectangle([sx, sy, x2, y2], outline=(76, 42, 24, 200), width=1)
            elif tid == TILE_BRICK:
                draw.rectangle([sx, sy, x2, y2], fill=(178, 86, 52, 255), outline=(92, 40, 24, 255))
                mid_y = sy + tile_px // 2
                draw.line([(sx, mid_y), (x2, mid_y)], fill=(92, 40, 24, 255), width=2)
                draw.line([(sx + tile_px // 2, sy), (sx + tile_px // 2, mid_y)], fill=(92, 40, 24, 255), width=2)
            elif tid == TILE_QBLOCK:
                pulse = int(12 * math.sin(tick * 0.18))
                gold = (245, min(255, 192 + pulse), 52, 255)
                draw.rounded_rectangle([sx + 1, sy + 1, x2 - 1, y2 - 1], radius=4, fill=gold, outline=(146, 94, 18, 255), width=2)
                f = load_font(max(12, int(tile_px * 0.55)))
                draw.text((sx + tile_px * 0.33, sy + tile_px * 0.14), "?", fill=(120, 62, 10, 255), font=f)
            elif tid == TILE_PIPE_TOP:
                draw.rectangle([sx - 3, sy, x2 + 3, y2], fill=(38, 178, 76, 255), outline=(18, 92, 40, 255), width=2)
                draw.rectangle([sx + 4, sy + 3, sx + 10, y2 - 3], fill=(118, 238, 142, 255))
            elif tid == TILE_PIPE_BODY:
                draw.rectangle([sx + 1, sy, x2 - 1, y2], fill=(30, 154, 66, 255), outline=(18, 86, 38, 255), width=2)
                draw.rectangle([sx + 6, sy, sx + 11, y2], fill=(102, 224, 128, 255))
            elif tid == TILE_STAIR:
                draw.rectangle([sx, sy, x2, y2], fill=(142, 148, 166, 255), outline=(66, 72, 90, 255), width=2)
                draw.line([(sx + 2, sy + 2), (x2 - 2, sy + 2)], fill=(205, 212, 228, 255), width=2)
            elif tid == TILE_GATE:
                if not gate_open:
                    draw.rectangle([sx + 6, sy, x2 - 6, y2], fill=(235, 178, 36, 230), outline=(120, 74, 12, 255), width=2)
                    draw.line([(sx + tile_px // 2, sy), (sx + tile_px // 2, y2)], fill=(255, 240, 160, 255), width=2)
                else:
                    draw.rectangle([sx + 10, sy, x2 - 10, y2], fill=(56, 238, 180, 48))

    # Spinning coins
    coin_w = max(4, int(abs(math.cos(tick * 0.16)) * (tile_px * 0.42)))
    coin_h = int(tile_px * 0.56)
    for cx, cy in level.coins:
        if start_tx <= cx <= end_tx:
            scx = int((cx + 0.5 - cam_x) * tile_px)
            scy = top_margin_px + int((cy + 0.5) * tile_px)
            draw.ellipse(
                [scx - coin_w, scy - coin_h // 2, scx + coin_w, scy + coin_h // 2],
                fill=(255, 214, 52, 255),
                outline=(180, 122, 16, 255),
                width=2,
            )

    # Golden Key (World 1-3)
    if level.key_pos is not None:
        kx, ky = level.key_pos
        if start_tx <= kx <= end_tx:
            skx = int((kx + 0.5 - cam_x) * tile_px)
            sky = top_margin_px + int((ky + 0.5) * tile_px + 3 * math.sin(tick * 0.2))
            draw.ellipse([skx - 10, sky - 10, skx + 4, sky + 4], outline=(255, 224, 66, 255), width=4)
            draw.line([(skx + 4, sky - 3), (skx + 15, sky - 3)], fill=(255, 224, 66, 255), width=4)
            draw.line([(skx + 11, sky - 3), (skx + 11, sky + 4)], fill=(255, 224, 66, 255), width=3)
            draw.line([(skx + 15, sky - 3), (skx + 15, sky + 5)], fill=(255, 224, 66, 255), width=3)

    # Patrolling enemies (world-deterministic visual position at tick)
    goomba_sprite = build_goomba_sprite(frame=(tick // 6) % 2, tile_px=tile_px)
    for esp in level.enemies:
        # Compute deterministic patrol position at `tick`
        span = max(0.1, esp.patrol_max - esp.patrol_min)
        phase = ((esp.x - esp.patrol_min) - esp.speed * tick) % (2 * span)
        ex = esp.patrol_min + (phase if phase <= span else 2 * span - phase)
        if start_tx - 1 <= ex <= end_tx + 1:
            sex = int((ex - cam_x) * tile_px)
            sey = top_margin_px + int(esp.y * tile_px)
            img.alpha_composite(goomba_sprite, (sex, sey))

    # Flagpole & Castle
    fx = int((level.flag_x - cam_x) * tile_px)
    if -40 <= fx <= width_px + 200:
        pole_top = top_margin_px + 3 * tile_px
        pole_bot = top_margin_px + 12 * tile_px
        draw.rectangle([fx - 3, pole_top, fx + 3, pole_bot], fill=(228, 236, 248, 255), outline=(92, 102, 120, 255))
        draw.ellipse([fx - 7, pole_top - 10, fx + 7, pole_top + 4], fill=(255, 214, 52, 255))
        wave = int(4 * math.sin(tick * 0.22))
        draw.polygon(
            [(fx + 3, pole_top + 6), (fx + 42, pole_top + 18 + wave), (fx + 3, pole_top + 32)],
            fill=(0, 245, 212, 255),
        )
        # Castle silhouette behind flagpole
        cx = fx + int(2.2 * tile_px)
        cy = pole_bot - int(3.8 * tile_px)
        cw = int(4.0 * tile_px)
        draw.rectangle([cx, cy, cx + cw, pole_bot], fill=(122, 130, 152, 255), outline=(54, 60, 78, 255), width=2)
        for batt in range(4):
            bx = cx + batt * (cw // 4)
            draw.rectangle([bx + 3, cy - 12, bx + cw // 4 - 4, cy], fill=(122, 130, 152, 255), outline=(54, 60, 78, 255))
        # Castle archway
        draw.rounded_rectangle(
            [cx + cw // 3, pole_bot - int(1.8 * tile_px), cx + 2 * cw // 3, pole_bot],
            radius=18,
            fill=(24, 28, 42, 255),
        )

    return img
