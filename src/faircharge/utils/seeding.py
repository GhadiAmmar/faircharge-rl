"""Seed Python, NumPy and PyTorch; same seed -> same run.

Owner: A (task A2). Contracts: Team Playbook v2.1, Section 3.
"""
import random

import numpy as np


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
