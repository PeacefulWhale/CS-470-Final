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
    np.testing.assert_allclose(fold(copies, ref, 12.0), np.tile(ref, (4, 1)), atol=1e-12)


def test_global_localization_converges_in_empty_arena():
    cfg = Config()
    cfg.target_present = False
    pf = RBPF(cfg, np.random.default_rng(0))
    truth = np.array([3.0, 4.0, 0.3])
    for _ in range(20):
        pf.update(true_ranges(truth, None, pf.angles, cfg.arena.L, cfg.arena.r))
        truth = motion_step(truth, odom_from_cmd(1.0, 0.5, cfg.dt), None, cfg.arena.L, cfg.arena.r)
        pf.predict(1.0, 0.5)
    mean, _, _ = pf.fold_to_mode()
    aligned = fold(truth[None], mean, cfg.arena.L)[0]
    assert np.hypot(*(mean[:2] - aligned[:2])) < 0.1
