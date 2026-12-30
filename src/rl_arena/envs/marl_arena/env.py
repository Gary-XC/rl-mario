"""3-Agent Cooperative Switch & Coin Arena isolating MARL non-stationarity & CTDE."""

from __future__ import annotations

from typing import Any

import numpy as np


class SwitchCoinArenaEnv:
    """3-agent parallel cooperative arena (11x9 grid).

    Mechanics:
      - Agents (N=3) spawn in the left courtyard (cols 1..2).
      - A Golden Vault occupies cols 8..10, sealed behind laser gates at col 7.
      - Holding Pressure Switch A at (2, 4) unlocks the North Gate (2, 7).
      - Holding Pressure Switch B at (6, 4) unlocks the South Gate (6, 7).
      - Courtyard contains 3 small Bronze Coins (+1.0 each) tempting selfish independent agents.
      - The Vault contains 6 Gold Coins (+6.0 each; +10.0 if a teammate is actively holding a switch!)
        plus a central Diamond (+18.0).
      - Per-agent local observation (24-dim) is partially observable (only sees teammates within
        radius 4 cleanly, noisy outside). Global state (46-dim) exposes exact full arena state
        for CTDE algorithms (MAPPO Centralized Critic & QMIX Mixing Network).
    """

    ROWS = 7
    COLS = 9
    N_AGENTS = 3
    ACT_DIM = 5  # 0=STAY, 1=UP, 2=RIGHT, 3=DOWN, 4=LEFT
    DELTAS = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1))

    SWITCH_A = (1, 3)
    SWITCH_B = (5, 3)
    GATE_N = (1, 5)
    GATE_S = (5, 5)
    WALL_COL = 5

    COURTYARD_COINS = ((0, 2), (3, 2), (6, 2))
    VAULT_COINS = ((0, 6), (1, 7), (3, 6), (5, 7), (6, 6), (3, 8))
    DIAMOND = (3, 7)

    def __init__(self, max_steps: int = 70) -> None:
        self.max_steps = max_steps
        self.obs_dim = 24
        self.state_dim = 44
        self.rng = np.random.default_rng(0)
        self.reset(seed=0)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.positions = np.array([[1, 1], [3, 1], [5, 1]], dtype=np.int32)
        self.courtyard_mask = np.ones(len(self.COURTYARD_COINS), dtype=bool)
        self.vault_mask = np.ones(len(self.VAULT_COINS), dtype=bool)
        self.diamond_alive = True
        self.steps = 0
        self.team_score = 0.0
        self.vault_collected = 0
        self.switch_hold_ticks = 0
        return self._get_obs(), self._get_global_state(), self._get_info()

    def _gates_open(self) -> tuple[bool, bool]:
        # Standing on or immediately adjacent vertically (1-tile tolerance) activates pressure plate
        open_n = any(p[1] == self.SWITCH_A[1] and abs(p[0] - self.SWITCH_A[0]) <= 1 for p in self.positions)
        open_s = any(p[1] == self.SWITCH_B[1] and abs(p[0] - self.SWITCH_B[0]) <= 1 for p in self.positions)
        return open_n, open_s

    def _is_blocked(self, r: int, c: int, open_n: bool, open_s: bool) -> bool:
        if r < 0 or r >= self.ROWS or c < 0 or c >= self.COLS:
            return True
        if c == self.WALL_COL:
            if (r, c) == self.GATE_N and open_n:
                return False
            if (r, c) == self.GATE_S and open_s:
                return False
            return True
        return False

    def step(
        self, actions: np.ndarray | list[int]
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, bool, dict[str, Any]]:
        acts = [int(a) for a in actions]
        open_n, open_s = self._gates_open()
        self.steps += 1

        # Move each agent sequentially (prevent overlapping same cell)
        new_pos = self.positions.copy()
        for i in range(self.N_AGENTS):
            dr, dc = self.DELTAS[acts[i]]
            nr = int(self.positions[i, 0] + dr)
            nc = int(self.positions[i, 1] + dc)
            if not self._is_blocked(nr, nc, open_n, open_s):
                # Avoid agent overlap
                occupied = any(
                    j != i and new_pos[j, 0] == nr and new_pos[j, 1] == nc
                    for j in range(self.N_AGENTS)
                )
                if not occupied:
                    new_pos[i] = [nr, nc]
        self.positions = new_pos
        open_n, open_s = self._gates_open()

        team_r = -0.04  # small time pressure
        indiv_r = np.full(self.N_AGENTS, -0.04, dtype=np.float32)

        any_switch = open_n or open_s
        if any_switch:
            self.switch_hold_ticks += 1
            team_r += 0.12  # modest team signal for opening laser gates

        # Shaping: strong cooperative signal when one holds switch and teammate enters/raids vault
        in_vault_count = sum(1 for p in self.positions if p[1] >= self.WALL_COL)
        if any_switch and in_vault_count > 0:
            team_r += 0.45

        # Check coin & diamond pickups
        for i in range(self.N_AGENTS):
            pos = (int(self.positions[i, 0]), int(self.positions[i, 1]))
            for idx, cpos in enumerate(self.COURTYARD_COINS):
                if self.courtyard_mask[idx] and pos == cpos:
                    self.courtyard_mask[idx] = False
                    team_r += 1.0
                    indiv_r[i] += 1.0
            for idx, vpos in enumerate(self.VAULT_COINS):
                if self.vault_mask[idx] and pos == vpos:
                    self.vault_mask[idx] = False
                    val = 9.0 if any_switch else 6.0
                    team_r += val
                    indiv_r[i] += val
                    self.vault_collected += 1
            if self.diamond_alive and pos == self.DIAMOND:
                self.diamond_alive = False
                val = 20.0 if any_switch else 14.0
                team_r += val
                indiv_r[i] += val
                self.vault_collected += 1

        # Full vault clear bonus!
        vault_cleared = (not self.vault_mask.any()) and (not self.diamond_alive)
        if vault_cleared:
            team_r += 25.0
            indiv_r += 8.0

        self.team_score += team_r
        done = vault_cleared or (self.steps >= self.max_steps)
        return self._get_obs(), self._get_global_state(), float(team_r), indiv_r, bool(done), self._get_info()

    def _nearest_loot(self, r: int, c: int, vault_only: bool = False) -> tuple[float, float]:
        targets: list[tuple[int, int]] = []
        if not vault_only:
            for idx, pos in enumerate(self.COURTYARD_COINS):
                if self.courtyard_mask[idx]:
                    targets.append(pos)
        for idx, pos in enumerate(self.VAULT_COINS):
            if self.vault_mask[idx]:
                targets.append(pos)
        if self.diamond_alive:
            targets.append(self.DIAMOND)
        if not targets:
            return 0.0, 0.0
        best = min(targets, key=lambda t: abs(t[0] - r) + abs(t[1] - c))
        return (best[0] - r) / self.ROWS, (best[1] - c) / self.COLS

    def _get_obs(self) -> np.ndarray:
        """Per-agent partially observable 24-dim observation [N_AGENTS, 24]."""
        open_n, open_s = self._gates_open()
        obs = np.zeros((self.N_AGENTS, self.obs_dim), dtype=np.float32)
        for i in range(self.N_AGENTS):
            r, c = int(self.positions[i, 0]), int(self.positions[i, 1])
            o = obs[i]
            o[0] = r / (self.ROWS - 1)
            o[1] = c / (self.COLS - 1)
            o[2 + i] = 1.0  # agent one-hot ID
            # Relative to Switch A & B
            o[5] = (self.SWITCH_A[0] - r) / self.ROWS
            o[6] = (self.SWITCH_A[1] - c) / self.COLS
            o[7] = (self.SWITCH_B[0] - r) / self.ROWS
            o[8] = (self.SWITCH_B[1] - c) / self.COLS
            # Gate statuses
            o[9] = 1.0 if open_n else 0.0
            o[10] = 1.0 if open_s else 0.0
            # Nearest any coin & nearest vault coin
            dr_a, dc_a = self._nearest_loot(r, c, vault_only=False)
            dr_v, dc_v = self._nearest_loot(r, c, vault_only=True)
            o[11], o[12], o[13], o[14] = dr_a, dc_a, dr_v, dc_v
            # Teammate visibility (genuine partial observability: only senses adjacent teammates within Manhattan dist <= 2)
            slot = 15
            for j in range(self.N_AGENTS):
                if j == i:
                    continue
                tr, tc = int(self.positions[j, 0]), int(self.positions[j, 1])
                dist = abs(tr - r) + abs(tc - c)
                if dist <= 2:
                    o[slot] = (tr - r) / self.ROWS
                    o[slot + 1] = (tc - c) / self.COLS
                    o[slot + 2] = 1.0  # visible
                else:
                    o[slot] = 0.0
                    o[slot + 1] = 0.0
                    o[slot + 2] = 0.0
                slot += 3
            # Time remaining, vault loot remaining fraction, self on switch
            o[21] = 1.0 - self.steps / self.max_steps
            o[22] = (int(self.vault_mask.sum()) + int(self.diamond_alive)) / 7.0
            on_sw = (c == self.SWITCH_A[1] and abs(r - self.SWITCH_A[0]) <= 1) or (
                c == self.SWITCH_B[1] and abs(r - self.SWITCH_B[0]) <= 1
            )
            o[23] = 1.0 if on_sw else 0.0
        return obs

    def _get_global_state(self) -> np.ndarray:
        """Full unmasked global arena state [44] for CTDE critics / QMIX."""
        open_n, open_s = self._gates_open()
        st = np.zeros(self.state_dim, dtype=np.float32)
        idx = 0
        for i in range(self.N_AGENTS):
            st[idx] = self.positions[i, 0] / (self.ROWS - 1)
            st[idx + 1] = self.positions[i, 1] / (self.COLS - 1)
            st[idx + 2] = 1.0 if self.positions[i, 1] >= self.WALL_COL else 0.0
            st[idx + 3] = 1.0 if tuple(self.positions[i]) in (self.SWITCH_A, self.SWITCH_B) else 0.0
            idx += 4
        # Pairwise distances (3 pairs)
        for i in range(self.N_AGENTS):
            for j in range(i + 1, self.N_AGENTS):
                st[idx] = (abs(self.positions[i, 0] - self.positions[j, 0]) + abs(self.positions[i, 1] - self.positions[j, 1])) / 20.0
                idx += 1
        st[idx] = 1.0 if open_n else 0.0
        st[idx + 1] = 1.0 if open_s else 0.0
        idx += 2
        st[idx : idx + 3] = self.courtyard_mask.astype(np.float32)
        idx += 3
        st[idx : idx + 6] = self.vault_mask.astype(np.float32)
        idx += 6
        st[idx] = 1.0 if self.diamond_alive else 0.0
        st[idx + 1] = 1.0 - self.steps / self.max_steps
        st[idx + 2] = self.vault_collected / 7.0
        return st

    def _get_info(self) -> dict[str, Any]:
        open_n, open_s = self._gates_open()
        return {
            "team_score": float(self.team_score),
            "vault_collected": int(self.vault_collected),
            "vault_cleared": (not self.vault_mask.any()) and (not self.diamond_alive),
            "switch_hold_ticks": int(self.switch_hold_ticks),
            "open_n": open_n,
            "open_s": open_s,
            "step": self.steps,
            "positions": self.positions.copy(),
            "courtyard_mask": self.courtyard_mask.copy(),
            "vault_mask": self.vault_mask.copy(),
            "diamond_alive": bool(self.diamond_alive),
        }
