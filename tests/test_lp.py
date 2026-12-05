"""Owner: D. The three LP checks of Playbook 9.1."""
import numpy as np
import pytest

from faircharge.baselines.lp_oracle import solve_oracle
from faircharge.utils.config import EnvConfig


def test_cheap_hour():
    cfg = EnvConfig()

    cars = [(0, 16, 7.0)]

    price = np.full(96, 0.30)
    price[8:12] = 0.05

    result = solve_oracle(cars, price, cfg)
    p = result["p"]

    assert np.allclose(p[0, 8:12], 7.0)
    assert np.allclose(p[0, :8], 0.0)
    assert np.allclose(p[0, 12:], 0.0)

    assert result["unmet"][0] == pytest.approx(0.0)
    assert result["z"] == pytest.approx(1.0)
    assert result["cost_eur"] == pytest.approx(0.35)


def test_fair_split():
    cfg = EnvConfig()

    cars = [(0, 8, 20.0) for _ in range(10)]

    price = np.full(96, 0.30)

    result = solve_oracle(cars, price, cfg)
    p = result["p"]

    delivered = p.sum(axis=1) * cfg.dt_h

    assert np.allclose(delivered, 10.0)
    assert np.allclose(result["unmet"], 10.0)
    assert result["z"] == pytest.approx(0.5)


def test_configured_weights_and_explicit_override():
    cfg = EnvConfig(w_c=2.0, w_u=1.0, w_f=0.0)
    cars = [(0, 1, 1.0)]
    price = np.full(cfg.steps_per_day, 0.30)

    # At this price and these weights, charging costs more than leaving demand unmet.
    configured = solve_oracle(cars, price, cfg)
    np.testing.assert_array_equal(configured["p"], np.zeros((1, cfg.steps_per_day)))
    assert configured["unmet"][0] == pytest.approx(1.0)
    assert configured["cost_eur"] == pytest.approx(0.0)

    overridden = solve_oracle(cars, price, cfg, w=(1.0, 6.0, 0.0))
    assert overridden["p"][0, 0] == pytest.approx(1.0 / cfg.dt_h)
    np.testing.assert_array_equal(overridden["p"][0, 1:], 0.0)
    assert overridden["unmet"][0] == pytest.approx(0.0)
    assert overridden["cost_eur"] == pytest.approx(0.30)


def test_physical_constraints():
    cfg = EnvConfig()
    rng = np.random.default_rng(42)

    cars = []

    for _ in range(25):
        a = int(rng.integers(0, 80))
        d = min(a + int(rng.integers(4, 17)), 96)
        e = float(rng.uniform(1, min(20, (d-a)*0.25*7)))

        cars.append((a, d, e))

    price = rng.uniform(0.10, 0.40, 96)

    result = solve_oracle(cars, price, cfg)
    p = result["p"]

    tol = 1e-6

    # Station power limit
    assert np.all(p.sum(axis=0) <= cfg.p_max_kw + tol)

    # Individual charging power limits
    assert np.all(p <= cfg.rate_kw + tol)
    assert np.all(p >= -tol)

    for j, (a, d, e) in enumerate(cars):
        # Car availability
        assert np.allclose(p[j, :a], 0)
        assert np.allclose(p[j, d:], 0)

        # No overcharging
        delivered = p[j].sum() * cfg.dt_h
        assert delivered <= e + tol
