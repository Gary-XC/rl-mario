"""Gymnasium-compatible wrapper for Super RL Bros supporting vector and tabular observation modes."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_arena.envs.super_rl_bros.levels import TILE_GATE, LevelSpec, get_level
from rl_arena.envs.super_rl_bros.physics import (
    MAX_FALL,
    PLAYER_H,
    PLAYER_W,
    SPRINT_MAX_VX,
    PlatformerPhysics,
    PlatformerState,
)


class SuperRLBrosEnv(gym.Env):
    """Mario-inspired 2D platformer supporting continuous vector and discretized tabular obs."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        level_name: str = "world_1_1",
        obs_mode: str = "vector",
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.level: LevelSpec = get_level(level_name)
        self.level_name = level_name
        self.obs_mode = obs_mode
        self.render_mode = render_mode
        self.physics = PlatformerPhysics(self.level)
        self.state: PlatformerState = self.physics.reset()
        self.action_space = spaces.Discrete(7)

        if obs_mode == "vector":
            # 8 player + 13 relative sensors + 5x7 local terrain/entity grid = 56 dims
            self.observation_space = spaces.Box(
                low=-2.0, high=2.0, shape=(56,), dtype=np.float32
            )
        elif obs_mode == "tabular":
            # Discretized state index (exact size = 22 * 3 * 3 * 4 * 2 * 2 = 3168)
            self.observation_space = spaces.Discrete(3168)
        else:
            raise ValueError(f"Unsupported obs_mode '{obs_mode}'. Use 'vector' or 'tabular'.")

        self._no_progress_steps = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        self.state = self.physics.reset()
        self._no_progress_steps = 0
        return self._get_obs(), self._get_info()

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        ev = self.physics.step(self.state, int(action))
        st = self.state

        # Compute reward (dense for 1-1 / 1-2, pure sparse for 1-3!)
        if self.level.sparse_reward:
            reward = -0.01
            if ev["key"]:
                reward += 15.0
            if ev["coin"]:
                reward += 1.0
            if ev["stomp"]:
                reward += 2.0
            if ev["won"]:
                reward += 100.0 + 20.0 * (1.0 - st.step / self.level.max_steps)
            if ev["died"]:
                reward -= 5.0
        else:
            reward = 1.0 * float(ev["new_max_dx"]) + 0.10 * float(ev["dx"]) - 0.02
            if ev["coin"]:
                reward += 3.0
            if ev["stomp"]:
                reward += 6.0
            if ev["won"]:
                reward += 80.0 + 30.0 * (1.0 - st.step / self.level.max_steps)
            if ev["died"]:
                reward -= 5.0

        st.score += reward

        if float(ev["new_max_dx"]) > 0.02 or ev["key"]:
            self._no_progress_steps = 0
        else:
            self._no_progress_steps += 1

        terminated = bool(ev["died"] or ev["won"])
        # Early stall truncation in dense levels speeds up training dramatically
        stall_limit = self.level.max_steps if self.level.sparse_reward else 150
        truncated = (not terminated) and (
            st.step >= self.level.max_steps or self._no_progress_steps >= stall_limit
        )
        return self._get_obs(), float(reward), terminated, truncated, self._get_info()

    def _scan_ahead_sensors(self) -> tuple[float, float, float, float]:
        """Compute normalized distance/width to next pit and distance/height to next obstacle."""
        st = self.state
        px_tile = int(np.floor(st.x + PLAYER_W))
        ground_y = 12
        max_scan = 12

        # Next pit
        pit_dist = max_scan
        pit_width = 0
        for d in range(0, max_scan):
            tx = px_tile + d
            if tx >= self.level.width:
                break
            if not self.physics._is_solid(tx, ground_y, st.has_key):
                pit_dist = d
                w = 0
                while tx + w < self.level.width and not self.physics._is_solid(tx + w, ground_y, st.has_key):
                    w += 1
                pit_width = w
                break

        # Next wall/pipe obstacle standing on ground ahead
        obs_dist = max_scan
        obs_h = 0
        for d in range(0, max_scan):
            tx = px_tile + d
            if tx >= self.level.width:
                break
            if self.physics._is_solid(tx, ground_y - 1, st.has_key):
                obs_dist = d
                h = 0
                while ground_y - 1 - h >= 0 and self.physics._is_solid(tx, ground_y - 1 - h, st.has_key):
                    h += 1
                obs_h = h
                break

        return pit_dist / max_scan, pit_width / 6.0, obs_dist / max_scan, min(obs_h, 6) / 6.0

    def _get_vector_obs(self) -> np.ndarray:
        st = self.state
        lvl = self.level
        obs = np.zeros(56, dtype=np.float32)

        # 8 player kinematics & flags
        obs[0] = st.x / lvl.width
        obs[1] = st.y / lvl.height
        obs[2] = st.vx / SPRINT_MAX_VX
        obs[3] = st.vy / MAX_FALL
        obs[4] = 1.0 if st.on_ground else 0.0
        obs[5] = 1.0 if (not st.jump_was_held and (st.on_ground or st.coyote_timer > 0)) else 0.0
        obs[6] = 1.0 if st.has_key else 0.0
        obs[7] = 1.0 if (lvl.gate_col is None or st.has_key) else 0.0

        # 4 ahead pit & obstacle sensors
        pit_d, pit_w, obs_d, obs_h = self._scan_ahead_sensors()
        obs[8] = pit_d
        obs[9] = pit_w
        obs[10] = obs_d
        obs[11] = obs_h

        # Nearest alive enemy (relative dx, dy, vx)
        best_ex, best_ey, best_evx = 1.0, 0.0, 0.0
        best_dist = 999.0
        for e in st.enemies:
            if not e.alive:
                continue
            dx = e.x - st.x
            if -2.0 <= dx <= 12.0 and abs(dx) < best_dist:
                best_dist = abs(dx)
                best_ex = np.clip(dx / 12.0, -1.0, 1.0)
                best_ey = np.clip((e.y - st.y) / 6.0, -1.0, 1.0)
                best_evx = np.sign(e.vx)
        obs[12], obs[13], obs[14] = best_ex, best_ey, best_evx

        # Nearest uncollected coin
        best_cx, best_cy = 1.0, 0.0
        best_cd = 999.0
        for idx, (cx, cy) in enumerate(lvl.coins):
            if st.coin_mask[idx]:
                continue
            dx = cx - st.x
            dy = cy - st.y
            d = abs(dx) + abs(dy)
            if -2.0 <= dx <= 14.0 and d < best_cd:
                best_cd = d
                best_cx = np.clip(dx / 14.0, -1.0, 1.0)
                best_cy = np.clip(dy / 8.0, -1.0, 1.0)
        obs[15], obs[16] = best_cx, best_cy

        # Key relative position (if uncollected)
        if not st.has_key and lvl.key_pos is not None:
            obs[17] = np.clip((lvl.key_pos[0] - st.x) / 30.0, -1.0, 1.0)
            obs[18] = np.clip((lvl.key_pos[1] - st.y) / 10.0, -1.0, 1.0)
        else:
            obs[17], obs[18] = 0.0, 0.0

        # Flag progress
        obs[19] = np.clip((lvl.flag_x - st.x) / lvl.width, 0.0, 1.0)
        obs[20] = np.clip(st.x / lvl.flag_x, 0.0, 1.0)

        # 5x7 local forward-biased terrain/entity window (rows -2..+2, cols -1..+5 around player)
        base_tx = int(np.floor(st.x + 0.35))
        base_ty = int(np.floor(st.y + 0.45))
        idx_out = 21
        for dy in range(-2, 3):
            for dx in range(-1, 6):
                tx = base_tx + dx
                ty = base_ty + dy
                val = 0.0
                if ty >= lvl.height:
                    val = -1.0  # Pit void
                elif self.physics._is_solid(tx, ty, st.has_key):
                    val = 1.0
                    if 0 <= tx < lvl.width and 0 <= ty < lvl.height and lvl.tiles[ty, tx] == TILE_GATE:
                        val = 0.8
                else:
                    # Check nearby enemy in tile
                    for e in st.enemies:
                        if e.alive and int(e.x + 0.4) == tx and int(e.y + 0.4) == ty:
                            val = -0.8
                            break
                obs[idx_out] = val
                idx_out += 1

        return obs

    def _get_tabular_obs(self) -> int:
        st = self.state
        pit_d, _, obs_d, obs_h = self._scan_ahead_sensors()
        pit_tiles = pit_d * 12.0
        obs_tiles = obs_d * 12.0

        x_zone = min(21, max(0, int(st.x // 6)))
        pit_bin = 0 if pit_tiles <= 1.8 else (1 if pit_tiles <= 3.8 else 2)
        if obs_tiles <= 2.6 and obs_h >= 0.45:
            wall_bin = 2
        elif obs_tiles <= 2.6 and obs_h > 0.0:
            wall_bin = 1
        else:
            wall_bin = 0

        enemy_bin = 0
        for e in st.enemies:
            if not e.alive:
                continue
            dx = e.x - st.x
            if -0.5 <= dx <= 2.2:
                enemy_bin = 3 if (st.y + PLAYER_H < e.y + 0.2) else 1
                break
            if 2.2 < dx <= 5.0:
                enemy_bin = 2

        grounded = 1 if st.on_ground else 0
        jump_ready = 1 if (not st.jump_was_held and (st.on_ground or st.coyote_timer > 0)) else 0

        # Pack into [0, 3168)
        key = (((((x_zone * 3 + pit_bin) * 3 + wall_bin) * 4 + enemy_bin) * 2 + grounded) * 2 + jump_ready)
        return int(key)

    def _get_obs(self) -> Any:
        if self.obs_mode == "tabular":
            return self._get_tabular_obs()
        return self._get_vector_obs()

    def _get_info(self) -> dict[str, Any]:
        st = self.state
        progress = float(np.clip((st.x - self.level.spawn_x) / (self.level.flag_x - self.level.spawn_x), 0.0, 1.0))
        return {
            "x": st.x,
            "y": st.y,
            "vx": st.vx,
            "vy": st.vy,
            "facing": st.facing,
            "on_ground": st.on_ground,
            "alive": st.alive,
            "won": st.won,
            "has_key": st.has_key,
            "progress": progress,
            "score": st.score,
            "coins": st.coins_collected,
            "stomps": st.stomps,
            "step": st.step,
        }

    def snapshot_frame_state(self) -> dict[str, Any]:
        """Compact per-tick state snapshot for simultaneous ghost-race recording."""
        st = self.state
        return {
            "x": float(st.x),
            "y": float(st.y),
            "vx": float(st.vx),
            "vy": float(st.vy),
            "facing": int(st.facing),
            "on_ground": bool(st.on_ground),
            "alive": bool(st.alive),
            "won": bool(st.won),
            "has_key": bool(st.has_key),
            "score": float(st.score),
            "coins": int(st.coins_collected),
            "stomps": int(st.stomps),
            "progress": float(
                np.clip((st.x - self.level.spawn_x) / (self.level.flag_x - self.level.spawn_x), 0.0, 1.0)
            ),
        }
