"""Paired Monte Carlo: for one seed, the target's path is the same whatever the hunter's sensors or noise."""

from functools import partial

import numpy as np

from controller import FilterAgent
from runner import make_cfg
from sim import run_trial


def test_world_is_paired_across_configs():
    paths = []
    for formation, N, noise in [("360", 4, "default"), ("front", 32, "high"), ("front_eyes", 8, "low")]:
        cfg = make_cfg(formation, N, noise=noise, closed_loop=False, M=200)
        cfg.T = 1.0
        log = run_trial(cfg, seed=3, make_agent=partial(FilterAgent, drive="belief"))
        paths.append(log["target"])
    for p in paths[1:]:
        np.testing.assert_array_equal(p, paths[0])
