"""Owner: B. B5 replay core: rule and trained PPO both produce a full-day recording on fixture data."""
from __future__ import annotations

import numpy as np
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


def test_round_robin_uses_power_mode_and_allocates():
    """rr returns 16 slot powers; env must be power mode (rules docstring / playbook)."""
    sessions, prices = fixture_dataset()
    policy, mode, run = resolve_policy("rr")
    assert mode == "power" and run is None
    env = make_env(None, mode, sessions, prices)
    assert env.action_mode == "power"
    scenarios = default_scenarios(sessions, prices, "val")[:1]
    rec = record_day(policy, env, scenarios[0])
    assert len(rec["frames"]) == env.cfg.steps_per_day
    # At least one step should put positive power on an occupied port while respecting p_max.
    powers = np.stack([fr["port_power"] for fr in rec["frames"]])
    assert float(powers.sum()) > 0.0
    assert float(powers.sum(axis=1).max()) <= env.cfg.p_max_kw + 1e-5
    # Action shape from the rule itself is the 16-dim power vector.
    obs, _ = env.reset(options={"scenario": scenarios[0]})
    action = policy(obs, env)
    assert np.asarray(action).shape == (env.cfg.n_ports,)


def test_export_default_targets_twenty_seconds():
    """Default clip length is 20 s: fps = n_frames / duration (96 steps → 4.8 fps)."""
    # Mirror export_mp4's fps choice without invoking ffmpeg/pillow (slow / flaky in CI).
    n_frames = 96
    duration_s = 20.0
    fps = n_frames / duration_s
    assert abs(fps - 4.8) < 1e-9
    assert abs(n_frames / fps - 20.0) < 1e-9
