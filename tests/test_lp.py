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
