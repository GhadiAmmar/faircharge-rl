"""Owner: A. Jain = 1 for equal inputs and 1/n for one non-zero input; Gini and on-track ratio edge cases."""
import numpy as np
import pytest

from faircharge.env.fairness import gini, jain, on_track_ratio


@pytest.mark.parametrize("n", [2, 5, 16])
def test_jain_bounds(n):
    assert jain(np.full(n, 0.7)) == pytest.approx(1.0)
    one = np.zeros(n)
    one[0] = 1.0
    assert jain(one) == pytest.approx(1.0 / n)


def test_jain_edge_cases():
    assert jain([]) == 1.0
    assert jain([0.3]) == 1.0
    assert jain([0.0, 0.0, 0.0]) == 1.0


@pytest.mark.parametrize("n", [2, 5, 16])
def test_gini_bounds(n):
    assert gini(np.full(n, 0.4)) == pytest.approx(0.0)
    one = np.zeros(n)
    one[-1] = 1.0
    assert gini(one) == pytest.approx((n - 1) / n)


def test_gini_edge_cases():
    assert gini([]) == 0.0
    assert gini([0.7]) == 0.0
    assert gini([0.0, 0.0, 0.0]) == 0.0


def test_on_track_ratio():
    x = on_track_ratio(delivered_kwh=[0.0, 2.0, 10.0, 0.0],
                       requested_kwh=[10.0, 10.0, 10.0, 0.0],
                       elapsed_share=[0.0, 0.5, 0.5, 0.5])
    # just arrived -> 1; 2 of the expected 5 kWh -> 0.4; ahead of schedule -> capped at 1; nothing requested -> 1
    np.testing.assert_allclose(x, [1.0, 0.4, 1.0, 1.0])
