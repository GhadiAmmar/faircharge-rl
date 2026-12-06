"""D2 checks for the oracle's priority encoding and its allocator behavior."""
import numpy as np
import pytest

from faircharge.baselines.lp_oracle import power_to_priority
from faircharge.env.allocator import allocate
from faircharge.utils.config import EnvConfig


def test_zero_power_produces_zero_float32_action():
    cfg = EnvConfig()

    action = power_to_priority(np.zeros(cfg.n_ports), cfg)

    assert action.shape == (17,)
    assert action.dtype == np.float32
    np.testing.assert_array_equal(action, np.zeros(17))


def test_encoding_uses_total_power_for_budget_and_keeps_slot_priority_order():
    cfg = EnvConfig()
    powers = np.zeros(cfg.n_ports)
    powers[[0, 3, 8]] = [3.5, 7.0, 1.75]

    action = power_to_priority(powers, cfg)

    assert action[0] == pytest.approx(12.25 / 50.0)
    expected = np.zeros(cfg.n_ports)
    expected[[0, 3, 8]] = [0.5, 1.0, 0.25]
    np.testing.assert_array_equal(action[1:], expected)
    assert action[4] > action[1] > action[9] > action[2]


def test_budget_is_capped_and_allocator_respects_station_and_port_limits():
    cfg = EnvConfig()
    powers = np.full(cfg.n_ports, cfg.rate_kw)
    need = powers.copy()
    need[0] = 1.25
    need[-1] = 0.0

    action = power_to_priority(powers, cfg)
    applied = allocate(need, action[1:], float(action[0]) * cfg.p_max_kw, cfg.rate_kw)

    assert action[0] == 1.0
    assert applied.sum() == pytest.approx(cfg.p_max_kw)
    assert np.all(applied >= 0.0)
    assert np.all(applied <= need)
    assert np.all(applied <= cfg.rate_kw)
    assert applied[0] == 1.25
    assert applied[-1] == 0.0


@pytest.mark.parametrize(
    ("target", "expected"),
    [([7.0, 5.5], [7.0, 5.5]), ([4.0, 3.0], [7.0, 0.0])],
    ids=["exact-reproduction", "redistribution"],
)
def test_converted_action_through_allocator(target, expected):
    cfg = EnvConfig()
    powers = np.zeros(cfg.n_ports)
    powers[:2] = target
    need = np.zeros(cfg.n_ports)
    need[:2] = cfg.rate_kw

    action = power_to_priority(powers, cfg)
    applied = allocate(need, action[1:], float(action[0]) * cfg.p_max_kw, cfg.rate_kw)

    expected_powers = np.zeros(cfg.n_ports)
    expected_powers[:2] = expected
    np.testing.assert_allclose(applied, expected_powers, atol=1e-6, rtol=0)
    assert applied.sum() == pytest.approx(sum(target), abs=1e-6, rel=0)
