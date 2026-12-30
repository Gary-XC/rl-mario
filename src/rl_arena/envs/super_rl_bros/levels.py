"""Crafted deterministic levels for Super RL Bros (World 1-1, World 1-2, World 1-3 Sparse)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Tile IDs
TILE_AIR = 0
TILE_GROUND = 1
TILE_BRICK = 2
TILE_QBLOCK = 3
TILE_PIPE_BODY = 4
TILE_PIPE_TOP = 5
TILE_STAIR = 6
TILE_GATE = 7  # Solid until key is collected (World 1-3)

SOLID_TILES = {TILE_GROUND, TILE_BRICK, TILE_QBLOCK, TILE_PIPE_BODY, TILE_PIPE_TOP, TILE_STAIR}


@dataclass(frozen=True)
class EnemySpawn:
    x: float
    y: float
    patrol_min: float
    patrol_max: float
    speed: float = 0.055


@dataclass(frozen=True)
class LevelSpec:
    name: str
    title: str
    width: int
    height: int
    tiles: np.ndarray  # [height, width] uint8
    spawn_x: float
    spawn_y: float
    flag_x: float
    coins: tuple[tuple[int, int], ...]  # (tx, ty)
    enemies: tuple[EnemySpawn, ...]
    key_pos: tuple[float, float] | None = None
    gate_col: int | None = None
    sparse_reward: bool = False
    max_steps: int = 600


def _add_pipe(tiles: np.ndarray, x: int, height: int, ground_y: int = 12) -> None:
    top_y = ground_y - height
    tiles[top_y, x : x + 2] = TILE_PIPE_TOP
    if height > 1:
        tiles[top_y + 1 : ground_y, x : x + 2] = TILE_PIPE_BODY


def _add_pit(tiles: np.ndarray, x_start: int, width: int, ground_y: int = 12) -> None:
    tiles[ground_y:, x_start : x_start + width] = TILE_AIR


def _add_stairs(
    tiles: np.ndarray, x_start: int, max_h: int, ascending: bool = True, ground_y: int = 12
) -> None:
    for i in range(max_h):
        h = (i + 1) if ascending else (max_h - i)
        tiles[ground_y - h : ground_y, x_start + i] = TILE_STAIR


def build_world_1_1() -> LevelSpec:
    """World 1-1: Classic Flag Run — iconic pipes, pits, coin arcs, stompable Goombas, flagpole."""
    w, h = 126, 14
    ground_y = 12
    tiles = np.zeros((h, w), dtype=np.uint8)
    tiles[ground_y:, :] = TILE_GROUND

    # Opening ?-blocks and brick canopy
    tiles[8, 9:13] = TILE_BRICK
    tiles[8, 10] = TILE_QBLOCK
    tiles[8, 12] = TILE_QBLOCK

    # Pipe 1 (height 2)
    _add_pipe(tiles, 19, height=2)

    # Mid brick platform & coin deck
    tiles[8, 25:30] = TILE_BRICK
    tiles[8, 27] = TILE_QBLOCK

    # Pipe 2 (height 2) & Pipe 3 (height 3)
    _add_pipe(tiles, 34, height=2)
    _add_pipe(tiles, 42, height=3)

    # Pit 1 (3 tiles wide)
    _add_pit(tiles, 49, width=3)

    # Multi-tier brick platforms
    tiles[9, 56:62] = TILE_BRICK
    tiles[6, 59:64] = TILE_QBLOCK

    # Pit 2 (3 tiles wide) + Pipe 4
    _add_pit(tiles, 67, width=3)
    _add_pipe(tiles, 74, height=2)

    # Elevated brick ridge
    tiles[9, 81:85] = TILE_BRICK

    # Iconic pyramid jump across Pit 3 (3 tiles wide)
    _add_stairs(tiles, 88, max_h=3, ascending=True)
    _add_pit(tiles, 91, width=3)
    _add_stairs(tiles, 94, max_h=3, ascending=False)

    # Final victory staircase + Flagpole
    _add_stairs(tiles, 108, max_h=4, ascending=True)

    coins: list[tuple[int, int]] = [
        # Starting arc
        (9, 7), (10, 6), (11, 6), (12, 7),
        # Over Pipe 1
        (19, 8), (20, 8),
        # Above brick deck
        (26, 7), (27, 7), (28, 7),
        # Over Pipe 3
        (42, 7), (43, 7),
        # Jump arc over Pit 1
        (49, 9), (50, 8), (51, 9),
        # Upper bonus deck
        (59, 5), (60, 5), (61, 5), (62, 5),
        # Jump arc over Pit 2
        (67, 9), (68, 8), (69, 9),
        # Pyramid jump arc over Pit 3
        (91, 7), (92, 6), (93, 7),
        # Victory staircase coins
        (109, 9), (110, 8), (111, 7),
    ]

    enemies = (
        EnemySpawn(x=15.0, y=11.1, patrol_min=11.0, patrol_max=18.2, speed=0.045),
        EnemySpawn(x=28.0, y=11.1, patrol_min=22.0, patrol_max=33.2, speed=0.050),
        EnemySpawn(x=38.5, y=11.1, patrol_min=36.2, patrol_max=41.2, speed=0.048),
        EnemySpawn(x=60.0, y=11.1, patrol_min=53.0, patrol_max=66.2, speed=0.052),
        EnemySpawn(x=81.5, y=11.1, patrol_min=76.5, patrol_max=87.2, speed=0.052),
        EnemySpawn(x=102.0, y=11.1, patrol_min=97.5, patrol_max=107.2, speed=0.055),
    )

    return LevelSpec(
        name="world_1_1",
        title="World 1-1: Classic Flag Run",
        width=w,
        height=h,
        tiles=tiles,
        spawn_x=2.0,
        spawn_y=11.0,
        flag_x=118.0,
        coins=tuple(coins),
        enemies=enemies,
        sparse_reward=False,
        max_steps=560,
    )


def build_world_1_2() -> LevelSpec:
    """World 1-2: Skyway Gauntlet — higher verticality, tighter gaps, denser patrols."""
    w, h = 112, 14
    ground_y = 12
    tiles = np.zeros((h, w), dtype=np.uint8)
    tiles[ground_y:, :] = TILE_GROUND

    _add_pipe(tiles, 14, height=2)
    _add_pit(tiles, 20, width=3)
    tiles[9, 24:29] = TILE_BRICK
    _add_pit(tiles, 30, width=4)
    tiles[8, 35:40] = TILE_BRICK
    _add_pit(tiles, 41, width=3)
    _add_pipe(tiles, 48, height=3)
    _add_pit(tiles, 54, width=3)
    tiles[9, 59:65] = TILE_BRICK
    tiles[6, 63:69] = TILE_QBLOCK
    _add_pit(tiles, 71, width=4)
    _add_pipe(tiles, 79, height=3)
    _add_stairs(tiles, 86, max_h=3, ascending=True)
    _add_pit(tiles, 89, width=4)
    _add_stairs(tiles, 93, max_h=3, ascending=False)

    coins = (
        (20, 9), (21, 8), (22, 9),
        (25, 8), (26, 8), (27, 8),
        (31, 7), (32, 7), (36, 7), (37, 7), (38, 7),
        (55, 8), (64, 5), (65, 5), (66, 5),
        (72, 8), (73, 8), (90, 6), (91, 6),
    )
    enemies = (
        EnemySpawn(x=11.0, y=11.1, patrol_min=6.0, patrol_max=13.2, speed=0.055),
        EnemySpawn(x=26.0, y=8.1, patrol_min=24.1, patrol_max=28.2, speed=0.045),
        EnemySpawn(x=46.0, y=11.1, patrol_min=44.2, patrol_max=47.3, speed=0.045),
        EnemySpawn(x=61.0, y=11.1, patrol_min=57.5, patrol_max=70.2, speed=0.058),
        EnemySpawn(x=83.0, y=11.1, patrol_min=81.2, patrol_max=85.2, speed=0.050),
        EnemySpawn(x=99.0, y=11.1, patrol_min=96.2, patrol_max=103.5, speed=0.058),
    )
    return LevelSpec(
        name="world_1_2",
        title="World 1-2: Skyway Gauntlet",
        width=w,
        height=h,
        tiles=tiles,
        spawn_x=2.0,
        spawn_y=11.0,
        flag_x=105.0,
        coins=coins,
        enemies=enemies,
        sparse_reward=False,
        max_steps=560,
    )


def build_world_1_3_sparse() -> LevelSpec:
    """World 1-3: Key & Gate — Pure Sparse-Reward Exploration Challenge for DreamCurio-PPO!

    The agent receives ZERO distance shaping. To reach the flagpole at x=62, it must climb
    the stepped alcove platforms (x=14..32), collect the Golden Key at (29, 5) to open the
    Locked Gate at col=46, drop back down, leap a pit, and reach the flagpole.
    """
    w, h = 72, 14
    ground_y = 12
    tiles = np.zeros((h, w), dtype=np.uint8)
    tiles[ground_y:, :] = TILE_GROUND

    # Stepping platforms leading up to the elevated Key Alcove
    tiles[10, 12:16] = TILE_BRICK
    tiles[8, 17:22] = TILE_BRICK
    tiles[6, 24:33] = TILE_QBLOCK

    # Small pipe obstacle on lower path
    _add_pipe(tiles, 21, height=2)

    # Pit before gate
    _add_pit(tiles, 37, width=3)

    # Full-height Locked Gate at col 46 (opens when key collected!)
    tiles[0:ground_y, 46] = TILE_GATE

    # Small celebratory pipe + staircase past gate
    _add_pipe(tiles, 52, height=2)
    _add_stairs(tiles, 58, max_h=2, ascending=True)

    coins = ((14, 9), (19, 7), (26, 5), (31, 5), (53, 9))
    enemies = (
        EnemySpawn(x=31.0, y=11.1, patrol_min=24.0, patrol_max=36.2, speed=0.045),
        EnemySpawn(x=50.0, y=11.1, patrol_min=47.2, patrol_max=51.3, speed=0.045),
    )

    return LevelSpec(
        name="world_1_3",
        title="World 1-3: Key & Gate (Sparse)",
        width=w,
        height=h,
        tiles=tiles,
        spawn_x=2.0,
        spawn_y=11.0,
        flag_x=65.0,
        coins=coins,
        enemies=enemies,
        key_pos=(29.0, 5.0),
        gate_col=46,
        sparse_reward=True,
        max_steps=500,
    )


LEVEL_BUILDERS = {
    "world_1_1": build_world_1_1,
    "world_1_2": build_world_1_2,
    "world_1_3": build_world_1_3_sparse,
}


def get_level(name: str = "world_1_1") -> LevelSpec:
    if name not in LEVEL_BUILDERS:
        raise ValueError(f"Unknown level '{name}'. Choose from {list(LEVEL_BUILDERS)}")
    return LEVEL_BUILDERS[name]()
