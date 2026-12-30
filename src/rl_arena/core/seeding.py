"""Deterministic seeding and compute device utilities."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = False) -> torch.device:
    """Return optimal compute device.

    For compact vector-state MLPs (obs_dim <= 128), 2-thread CPU avoids CUDA kernel-launch
    latency and runs 2-15x faster while allowing parallel multi-seed workers across CPU cores.
    Pass prefer_cuda=True for large-batch GPU workloads.
    """
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    torch.set_num_threads(2)
    return torch.device("cpu")
