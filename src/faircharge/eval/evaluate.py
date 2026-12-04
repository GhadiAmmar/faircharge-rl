"""Deterministic evaluation of any PolicyFn on a fixed scenario list (Playbook 2.6, 3.4).

Owner: C (task C1, evaluate() due Fri 19:00). Contracts: Team Playbook v2.1, Section 3.
"""

import pandas as pd

SUMMARY_KEYS = (
    "method", "algo", "owner", "tag", "seed", "split", "n_scenarios", "cost_eur_day", "cost_per_kwh",
    "energy_kwh", "unmet_kwh", "delivered_pct", "served95_pct", "urgent_served_pct", "jain", "gini",
    "min_served", "blocked", "peak_kw", "return", "env_steps", "expert_labels", "wallclock_min",
)


def evaluate(policy, scenarios, cfg, action_mode, name) -> tuple[pd.DataFrame, dict]:
    """Returns (per-scenario table, summary dict with SUMMARY_KEYS)."""
    raise NotImplementedError("TODO(C1)")
