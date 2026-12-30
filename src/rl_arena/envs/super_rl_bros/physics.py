"""Fast pure-NumPy 2D platformer physics engine for Super RL Bros."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_arena.envs.super_rl_bros.levels import (
    SOLID_TILES,
    TILE_GATE,
    LevelSpec,
)

# Physics constants calibrated for crisp 30-FPS Mario-like feel
PLAYER_W = 0.72
PLAYER_H = 0.90
ENEMY_W = 0.78
ENEMY_H = 0.80

GRAVITY = 0.048
MAX_FALL = 0.68
JUMP_VEL = -0.60
JUMP_HOLD_BOOST = -0.015  # Variable-height jump while holding jump & rising
STOMP_BOUNCE_VEL = -0.44
ACCEL_GROUND = 0.065
ACCEL_AIR = 0.042
FRICTION_GROUND = 0.80
FRICTION_AIR = 0.94
MAX_VX = 0.27
SPRINT_MAX_VX = 0.34
COYOTE_TICKS = 2


@dataclass
class EnemyState:
    x: float
    y: float
    vx: float
    patrol_min: float
    patrol_max: float
    alive: bool = True


@dataclass
class PlatformerState:
    x: float
    y: float
    vx: float
    vy: float
    facing: int  # +1 right, -1 left
    on_ground: bool
    coyote_timer: int
    jump_hold_ticks: int
    jump_was_held: bool
    alive: bool
    won: bool
    has_key: bool
    step: int
    max_x: float
    score: float
    coins_collected: int
    stomps: int
    coin_mask: np.ndarray  # bool array len(level.coins)
    enemies: list[EnemyState]


class PlatformerPhysics:
    """Deterministic sub-tile AABB platformer simulator."""

    def __init__(self, level: LevelSpec) -> None:
        self.level = level
        self.solid_grid = np.isin(level.tiles, list(SOLID_TILES))
        self.gate_grid = level.tiles == TILE_GATE

    def reset(self) -> PlatformerState:
        enemies = [
            EnemyState(
                x=e.x,
                y=e.y,
                vx=-e.speed,
                patrol_min=e.patrol_min,
                patrol_max=e.patrol_max,
                alive=True,
            )
            for e in self.level.enemies
        ]
        return PlatformerState(
            x=self.level.spawn_x,
            y=self.level.spawn_y,
            vx=0.0,
            vy=0.0,
            facing=1,
            on_ground=True,
            coyote_timer=COYOTE_TICKS,
            jump_hold_ticks=0,
            jump_was_held=False,
            alive=True,
            won=False,
            has_key=(self.level.key_pos is None),
            step=0,
            max_x=self.level.spawn_x,
            score=0.0,
            coins_collected=0,
            stomps=0,
            coin_mask=np.zeros(len(self.level.coins), dtype=bool),
            enemies=enemies,
        )

    def _is_solid(self, tx: int, ty: int, has_key: bool) -> bool:
        if tx < 0 or tx >= self.level.width:
            return True
        if ty < 0:
            return False
        if ty >= self.level.height:
            return False
        if self.solid_grid[ty, tx]:
            return True
        if not has_key and self.gate_grid[ty, tx]:
            return True
        return False

    def _resolve_horizontal(self, x: float, y: float, vx: float, has_key: bool) -> tuple[float, float]:
        nx = x + vx
        top_ty = int(np.floor(y + 0.05))
        bot_ty = int(np.floor(y + PLAYER_H - 0.05))
        if vx > 0:
            right_tx = int(np.floor(nx + PLAYER_W))
            for ty in range(top_ty, bot_ty + 1):
                if self._is_solid(right_tx, ty, has_key):
                    nx = float(right_tx) - PLAYER_W - 1e-4
                    vx = 0.0
                    break
        elif vx < 0:
            left_tx = int(np.floor(nx))
            for ty in range(top_ty, bot_ty + 1):
                if self._is_solid(left_tx, ty, has_key):
                    nx = float(left_tx + 1) + 1e-4
                    vx = 0.0
                    break
        nx = max(0.05, min(nx, self.level.width - PLAYER_W - 0.05))
        return nx, vx

    def _resolve_vertical(
        self, x: float, y: float, vy: float, has_key: bool
    ) -> tuple[float, float, bool]:
        ny = y + vy
        left_tx = int(np.floor(x + 0.06))
        right_tx = int(np.floor(x + PLAYER_W - 0.06))
        on_ground = False

        if vy >= 0:
            bot_ty = int(np.floor(ny + PLAYER_H))
            for tx in range(left_tx, right_tx + 1):
                if self._is_solid(tx, bot_ty, has_key):
                    ny = float(bot_ty) - PLAYER_H
                    vy = 0.0
                    on_ground = True
                    break
        else:
            top_ty = int(np.floor(ny))
            for tx in range(left_tx, right_tx + 1):
                if self._is_solid(tx, top_ty, has_key):
                    ny = float(top_ty + 1) + 1e-4
                    vy = 0.0
                    break

        return ny, vy, on_ground

    def step(self, st: PlatformerState, action: int) -> dict[str, float | bool]:
        """Advance physics by one tick and return event flags/deltas."""
        if not st.alive or st.won:
            return {"dx": 0.0, "coin": False, "stomp": False, "key": False, "died": False, "won": False}

        # Decode 7 discrete actions:
        # 0: NOOP, 1: LEFT, 2: RIGHT, 3: JUMP, 4: RIGHT+JUMP, 5: LEFT+JUMP, 6: SPRINT+RIGHT+JUMP
        move_dir = 0
        want_jump = False
        sprint = False
        if action == 1:
            move_dir = -1
        elif action == 2:
            move_dir = 1
        elif action == 3:
            want_jump = True
        elif action == 4:
            move_dir = 1
            want_jump = True
        elif action == 5:
            move_dir = -1
            want_jump = True
        elif action == 6:
            move_dir = 1
            want_jump = True
            sprint = True

        prev_x = st.x
        accel = ACCEL_GROUND if st.on_ground else ACCEL_AIR
        max_vx = SPRINT_MAX_VX if sprint else MAX_VX

        if move_dir != 0:
            st.facing = move_dir
            st.vx += move_dir * accel
            st.vx = float(np.clip(st.vx, -max_vx, max_vx))
        else:
            st.vx *= FRICTION_GROUND if st.on_ground else FRICTION_AIR
            if abs(st.vx) < 0.008:
                st.vx = 0.0

        # Authentic NES jump-release latch: holding jump does NOT auto-bunny-hop on landing!
        if want_jump and (not st.jump_was_held) and (st.on_ground or st.coyote_timer > 0):
            st.vy = JUMP_VEL
            st.on_ground = False
            st.coyote_timer = 0
            st.jump_hold_ticks = 1
        elif want_jump and st.vy < -0.10 and 0 < st.jump_hold_ticks < 9:
            st.vy += JUMP_HOLD_BOOST
            st.jump_hold_ticks += 1
        else:
            st.jump_hold_ticks = 0
        st.jump_was_held = want_jump

        # Gravity
        st.vy = min(st.vy + GRAVITY, MAX_FALL)

        # Resolve collisions
        st.x, st.vx = self._resolve_horizontal(st.x, st.y, st.vx, st.has_key)
        st.y, st.vy, st.on_ground = self._resolve_vertical(st.x, st.y, st.vy, st.has_key)
        if st.on_ground:
            st.coyote_timer = COYOTE_TICKS
        elif st.coyote_timer > 0:
            st.coyote_timer -= 1

        st.step += 1

        # Update patrolling enemies
        for e in st.enemies:
            if not e.alive:
                continue
            e.x += e.vx
            if e.x <= e.patrol_min:
                e.x = e.patrol_min
                e.vx = abs(e.vx)
            elif e.x >= e.patrol_max:
                e.x = e.patrol_max
                e.vx = -abs(e.vx)

        # Check pit fall
        died = False
        if st.y > self.level.height - 0.2:
            st.alive = False
            died = True

        # Check enemy collisions (stomp vs hurt)
        stomped = False
        if st.alive:
            px1, py1, px2, py2 = st.x, st.y, st.x + PLAYER_W, st.y + PLAYER_H
            for e in st.enemies:
                if not e.alive:
                    continue
                ex1, ey1, ex2, ey2 = e.x, e.y, e.x + ENEMY_W, e.y + ENEMY_H
                if px2 > ex1 + 0.08 and px1 < ex2 - 0.08 and py2 > ey1 + 0.06 and py1 < ey2:
                    # Stomp if falling onto top half of enemy
                    if st.vy > 0.0 and (py2 - st.vy) <= ey1 + 0.42:
                        e.alive = False
                        st.vy = STOMP_BOUNCE_VEL
                        st.stomps += 1
                        stomped = True
                    else:
                        st.alive = False
                        died = True
                        break

        # Check coin pickups
        got_coin = False
        if st.alive:
            pcx, pcy = st.x + PLAYER_W * 0.5, st.y + PLAYER_H * 0.5
            for idx, (cx, cy) in enumerate(self.level.coins):
                if st.coin_mask[idx]:
                    continue
                if abs(pcx - (cx + 0.5)) < 0.72 and abs(pcy - (cy + 0.5)) < 0.75:
                    st.coin_mask[idx] = True
                    st.coins_collected += 1
                    got_coin = True

        # Check key pickup (World 1-3)
        got_key = False
        if st.alive and not st.has_key and self.level.key_pos is not None:
            kx, ky = self.level.key_pos
            pcx, pcy = st.x + PLAYER_W * 0.5, st.y + PLAYER_H * 0.5
            if abs(pcx - (kx + 0.5)) < 0.85 and abs(pcy - (ky + 0.5)) < 0.85:
                st.has_key = True
                got_key = True

        # Check flagpole victory
        won = False
        if st.alive and st.x + PLAYER_W >= self.level.flag_x:
            st.won = True
            won = True

        dx = st.x - prev_x
        new_max = max(0.0, st.x - st.max_x)
        if st.x > st.max_x:
            st.max_x = st.x

        return {
            "dx": dx,
            "new_max_dx": new_max,
            "coin": got_coin,
            "stomp": stomped,
            "key": got_key,
            "died": died,
            "won": won,
        }
