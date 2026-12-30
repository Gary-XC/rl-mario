"""Unified abstract base class and metadata specification for all RL agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AgentSpec:
    """Metadata describing an algorithm's taxonomy and visual identity."""

    id: str
    name: str
    short_name: str
    paradigm: str
    model_based: bool
    on_policy: bool
    multi_agent: bool
    color: str  # Hex color string e.g. "#22C55E"
    obs_mode: str = "vector"  # "vector" | "tabular" | "marl"


class BaseAgent(ABC):
    """Common interface implemented by all single-agent RL algorithms in RL-Arena."""

    spec: AgentSpec

    @abstractmethod
    def act(self, obs: Any, deterministic: bool = False) -> Any:
        """Select an action for a single observation."""

    def act_batch(self, obs_batch: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Select actions for a batch of observations (default loops over act)."""
        return np.asarray([self.act(o, deterministic=deterministic) for o in obs_batch])

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist model weights / tables to disk."""

    @abstractmethod
    def load(self, path: str | Path) -> None:
        """Restore model weights / tables from disk."""

    def reset_episode(self) -> None:
        """Optional hook called at the start of an evaluation episode (e.g. recurrent/MPC state)."""
        return None
