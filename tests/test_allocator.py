"""Owner: A. The allocator never exceeds budget, rate or need (property test, 10k random inputs)."""
import numpy as np

from faircharge.env.allocator import allocate

RATE, P_MAX, TOL = 7.0, 50.0, 1e-9


def test_property_10k_random_inputs():
    rng = np.random.default_rng(0)
    for _ in range(10_000):
        need = rng.uniform(0.0, RATE, size=16) * (rng.random(16) < 0.8)   # about 20% empty slots
        priority = rng.random(16)
        budget = rng.choice([0.0, rng.uniform(0.0, P_MAX), P_MAX])
        p = allocate(need, priority, budget, RATE)
        assert p.shape == (16,)
        assert np.all(p >= 0.0)
        assert np.all(p <= need + TOL)
        assert np.all(p <= RATE + TOL)
        assert p.sum() <= budget + TOL
        # no budget is wasted: either every car is fully served or the budget is used up
        assert np.isclose(p.sum(), min(budget, need.sum()))


def test_higher_priority_is_served_first():
    need = np.array([7.0, 7.0, 7.0])
    p = allocate(need, priority=np.array([0.1, 0.9, 0.5]), budget_kw=10.0, rate_kw=RATE)
    np.testing.assert_allclose(p, [0.0, 7.0, 3.0])


def test_ties_follow_slot_order():
    need = np.array([5.0, 5.0, 5.0])
    p = allocate(need, priority=np.ones(3), budget_kw=8.0, rate_kw=RATE)
    np.testing.assert_allclose(p, [5.0, 3.0, 0.0])


def test_empty_slots_get_nothing():
    need = np.array([0.0, 4.0, 0.0])
    p = allocate(need, priority=np.array([1.0, 0.0, 1.0]), budget_kw=50.0, rate_kw=RATE)
    np.testing.assert_allclose(p, [0.0, 4.0, 0.0])
