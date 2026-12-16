import numpy as np
import pytest

from metrics import align_mod90, anees_bounds, converged_step, nees
from rbpf import rotate90


def test_align_mod90_recovers_rotation_for_hunter_and_target():
    true_h = np.array([[2.0, 3.0, 0.4], [5.0, 1.0, -2.0]])
    true_t = np.array([[8.0, 8.0, 0.0, 1.0, 0.0], [7.0, 9.0, 0.0, 0.0, -2.0]])
    est_h = rotate90(true_h, 3, 12.0)  # the filter settled on the 270-degree copy
    h, t, k = align_mod90(est_h, true_h, true_t)
    np.testing.assert_array_equal(k, [3, 3])
    np.testing.assert_allclose(h, est_h, atol=1e-12)
    # Target position rotates with the hunter; velocity (1, 0) turns into (0, -1).
    np.testing.assert_allclose(t[0, :2], rotate90(np.array([8.0, 8.0, 0.0]), 3, 12.0)[:2])
    np.testing.assert_allclose(t[0, 3:], [0.0, -1.0], atol=1e-12)


def test_nees_and_bounds():
    e = np.array([[1.0, 2.0]])
    P = np.array([np.diag([1.0, 4.0])])
    assert nees(e, P)[0] == pytest.approx(2.0)
    lo, hi = anees_bounds(3, 50)
    assert (lo, hi) == pytest.approx((2.36, 3.72), abs=0.01)  # the values quoted in the spec


def test_converged_step():
    assert converged_step(np.array([3.0, 0.2, 0.7, 0.1, 0.1])) == 3
    assert converged_step(np.array([0.1, 0.1])) == 0
    assert converged_step(np.array([0.1, 2.0])) == 2
