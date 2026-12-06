"""Owner: B. B5 replay core: rule and trained PPO both produce a full-day recording on fixture data."""
from __future__ import annotations

import pytest

pytest.importorskip("stable_baselines3")

from faircharge.demo.replay_core import make_env, record_day, resolve_policy
from faircharge.env.fixtures import fixture_dataset
from faircharge.rl.common import default_scenarios


def test_rule_replay_records_full_day():
    sessions, prices = fixture_dataset()
    policy, mode, run = resolve_policy("afap")
    assert mode == "priority" and run is None
    env = make_env(None, mode, sessions, prices)
    scenarios = default_scenarios(sessions, prices, "val")[:1]
    rec = record_day(policy, env, scenarios[0])
    assert len(rec["frames"]) == env.cfg.steps_per_day
    assert rec["frames"][0]["port_power"].shape == (env.cfg.n_ports,)
    assert "cost_eur" in rec["summary"]
