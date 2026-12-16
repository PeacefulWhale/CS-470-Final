import numpy as np

from config import Config
from rbpf import RBPF, fold, rotate90, systematic_resample
from sim import motion_step, odom_from_cmd, true_ranges


def test_systematic_resample_counts_stay_within_one_of_expectation():
    rng = np.random.default_rng(1)
    w = rng.dirichlet(np.ones(50))
    counts = np.bincount(systematic_resample(w, rng), minlength=50)
    assert counts.sum() == 50
    assert np.all(np.abs(counts - 50 * w) < 1)


def test_rotate90():
    p = np.array([[2.0, 3.0, 0.4]])
    np.testing.assert_allclose(rotate90(p, 4, 12.0), p, atol=1e-12)
    np.testing.assert_allclose(rotate90(p, 1, 12.0), [[9.0, 2.0, 0.4 + np.pi / 2]], atol=1e-12)


def test_fold_stacks_symmetric_copies():
    ref = np.array([2.0, 3.0, 0.4])
    copies = rotate90(ref[None], np.arange(4)[:, None], 12.0)[:, 0]
    np.testing.assert_allclose(fold(copies, ref, 12.0)[0], np.tile(ref, (4, 1)), atol=1e-12)


def test_global_localization_converges_in_empty_arena():
    cfg = Config()
    cfg.target_present = False
    pf = RBPF(cfg, np.random.default_rng(0))
    truth = np.array([3.0, 4.0, 0.3])
    for _ in range(20):
        pf.update(true_ranges(truth, None, pf.angles, cfg.arena.L, cfg.arena.r))
        truth = motion_step(truth, odom_from_cmd(1.0, 0.5, cfg.dt), None, cfg.arena.L, cfg.arena.r)
        pf.predict(1.0, 0.5)
    mean = pf.belief()[0][:3]
    aligned = fold(truth[None], mean, cfg.arena.L)[0][0]
    assert np.hypot(*(mean[:2] - aligned[:2])) < 0.1


def one_particle_filter():
    cfg = Config()
    cfg.filter.M = 1
    pf = RBPF(cfg, np.random.default_rng(0))
    pf.poses[:] = [2.0, 6.0, 0.0]
    pf.mu[:] = [6.0, 6.5, 0.0, 0.0]
    pf.P[:] = np.diag([1.0, 1.0, 4.0, 4.0])
    return cfg, pf


def test_target_kalman_update_matches_hand_computation():
    cfg, pf = one_particle_filter()
    z = np.array([[3.5]])  # one beam straight ahead (phi = 0) hits the target surface at x = 5.5
    x, y, phi = pf.poses[:, :1], pf.poses[:, 1:2], np.zeros((1, 1))
    pf.target_update(x, y, (np.cos(phi), np.sin(phi)), z, np.array([[True]]))
    # Hand computation: center measurement p = (2 + 3.5 + pi r / 4, 6), H = [I 0],
    # R = diag(sigma_along^2, r^2 / 3) because the ray points along +x.
    r = cfg.arena.r
    p = np.array([2 + 3.5 + np.pi * r / 4, 6.0])
    R = np.diag([pf.sig2 + (0.22 * r) ** 2, r**2 / 3])
    P0 = np.diag([1.0, 1.0, 4.0, 4.0])
    H = np.hstack([np.eye(2), np.zeros((2, 2))])
    K = P0 @ H.T @ np.linalg.inv(H @ P0 @ H.T + R)
    mu = np.array([6.0, 6.5, 0, 0]) + K @ (p - np.array([6.0, 6.5]))
    np.testing.assert_allclose(pf.mu[0], mu, atol=1e-12)
    np.testing.assert_allclose(pf.P[0], (np.eye(4) - K @ H) @ P0, atol=1e-12)


def test_target_predict_respects_walls_and_top_speed():
    cfg, pf = one_particle_filter()
    mu = np.array([[11.4, 6.0, 10.0, 0.0]])  # too fast, heading into the right wall
    mu2, _ = pf.target_predict(mu, pf.P.copy())
    assert mu2[0, 0] == cfg.arena.L - cfg.arena.r  # stopped at the wall
    assert mu2[0, 2] == 0.0  # no velocity into the wall
    mu3, _ = pf.target_predict(np.array([[6.0, 6.0, 30.0, 40.0]]), pf.P.copy())
    assert np.hypot(mu3[0, 2], mu3[0, 3]) == np.float64(cfg.target.v_max)
