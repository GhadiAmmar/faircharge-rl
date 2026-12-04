"""Rule baselines as PolicyFns in priority mode, so they use the same allocator (Playbook 2.5, 3.4).

Owner: C (task C1). Contracts: Team Playbook v2.1, Section 3.
"""

import numpy as np


def afap(obs, env) -> np.ndarray:
    """As fast as possible: full rate in arrival order until the station limit."""
    raise NotImplementedError("TODO(C1)")


def rr(obs, env) -> np.ndarray:
    """Round-robin: split the station limit equally, redistributing what full cars cannot use."""
    raise NotImplementedError("TODO(C1)")


def edf(obs, env) -> np.ndarray:
    """Earliest (estimated) departure first, full budget."""
    raise NotImplementedError("TODO(C1)")


def llf(obs, env) -> np.ndarray:
    """Least laxity first, full budget."""
    raise NotImplementedError("TODO(C1)")


def price_llf(obs, env) -> np.ndarray:
    """LLF, but above the day's median price only cars with laxity under 1 h charge (threshold tuned on val)."""
    raise NotImplementedError("TODO(C1)")
