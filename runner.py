"""Paired Monte Carlo runner. Every configuration in a grid plays the same seeds 0..S-1.

  uv run python runner.py --grid m2 --seeds 50          # writes ../data/m2/{trials.csv, series.npz}

trials.csv has one row of scalar metrics per (config, seed); series.npz holds the per-step NEES
arrays (configs x seeds x steps, NaN where not scored) for the ANEES tables and plots.
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from config import Config
from controller import FilterAgent
from metrics import BURN_IN_S, FT_TO_IN, episode_metrics, rmse_in
from sim import run_trial


def make_cfg(formation="360", N=8, target=True, **filter_overrides):
    """A Config for one grid cell. With the target present the match runs the full T (no stop on
    collision) so every run gives 30 s of tracking data."""
    cfg = Config()
    cfg.target_present = target
    cfg.stop_on_collision = False
    cfg.sensors.formation, cfg.sensors.N = formation, N
    for key, val in filter_overrides.items():
        setattr(cfg.filter, key, val)
    return cfg


FORMATIONS = ("360", "hemisphere", "front", "front_eyes")
COUNTS = (4, 8, 16, 32)

GRIDS = {
    # Milestone 2: hunter-only filter, empty arena, wander driving, tuned tempering.
    "m2": lambda: [(f"{f} N={N}", make_cfg(f, N, target=False), "wander") for f in FORMATIONS for N in COUNTS],
    # The tuning that chose beta0: no tempering, the textbook B_eff/N rule, constant beta.
    "m2_tune": lambda: [
        (name, make_cfg("360", N, target=False, beta0=b0, B_eff=B), "wander")
        for N in COUNTS
        for name, b0, B in [
            (f"none N={N}", 1.0, np.inf),
            (f"B_eff=3 N={N}", 1.0, 3.0),
            (f"beta=0.6 N={N}", 0.6, np.inf),
            (f"beta=0.75 N={N}", 0.75, np.inf),
            (f"beta=0.85 N={N}", 0.85, np.inf),
        ]
    ],
    # Milestone 3: full RBPF with the target present, wander driving.
    "m3": lambda: [(f"{f} N={N}", make_cfg(f, N), "wander") for f in FORMATIONS for N in COUNTS],
    # The same with the pose weighted by walls only (no target terms in the particle weights).
    "m3_wallw": lambda: [
        (f"{f} N={N}", make_cfg(f, N, target_in_weights=False, ni_weights=False), "wander")
        for f in FORMATIONS
        for N in COUNTS
    ],
    # Negative-information ablation.
    "m3_ni": lambda: [
        (f"{f} N={N} NI={ni}", make_cfg(f, N, neg_info=ni), "wander")
        for f in ("360", "front")
        for N in (4, 16)
        for ni in (True, False)
    ],
}


def one_trial(job):
    name, cfg, drive, seed = job
    t0 = time.perf_counter()
    log = run_trial(cfg, seed, partial(FilterAgent, drive=drive))
    runtime = time.perf_counter() - t0
    m = episode_metrics(log, cfg.arena.L)
    n = len(log["hunter"])
    burn = round(BURN_IN_S / cfg.dt)
    tgt = max(burn, m["first_lock"])  # target errors only once it has been seen

    def mean(x):
        return float(np.nanmean(x)) if np.any(~np.isnan(x)) else np.nan

    row = {
        "config": name,
        "seed": seed,
        "formation": cfg.sensors.formation,
        "N": cfg.sensors.N,
        "beta": cfg.filter.beta0 * min(1.0, cfg.filter.B_eff / cfg.sensors.N),
        "t_converge": m["conv"] * cfg.dt if m["conv"] < n else np.nan,
        "t_first_seen": m["first_lock"] * cfg.dt if m["first_lock"] < n else np.nan,
        "hunter_rmse_in": rmse_in(m["filt_err"][burn:, :2]),
        "hunter_pred_rmse_in": rmse_in(m["pred_err"][burn:, :2]),
        "target_rmse_in": rmse_in(m["filt_err"][tgt:, 3:5]) if tgt < n else np.nan,
        "target_pred_rmse_in": rmse_in(m["pred_err"][tgt:, 3:5]) if tgt < n else np.nan,
        "target_vel_rmse_in_s": rmse_in(m["filt_err"][tgt:, 5:7]) if tgt < n else np.nan,
        "hunter_nees_mean": mean(m["filt_nees3"][burn:]),
        "joint_nees7_mean": mean(m["filt_nees7"][burn:]),
        "collided": log["collided"],
        "t_end": log["t_end"],
        "final_dist_in": FT_TO_IN * log["final_dist"],
        "runtime_s": runtime,
    }
    return row, {k: v for k, v in m.items() if "nees" in k}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True, choices=GRIDS)
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--out", default=None, help="output folder (default ../data/<grid>)")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()

    configs = GRIDS[a.grid]()
    jobs = [(name, cfg, drive, seed) for name, cfg, drive in configs for seed in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(one_trial, jobs, chunksize=1))

    out = a.out or os.path.join("..", "data", a.grid)
    os.makedirs(out, exist_ok=True)
    rows = [r for r, _ in results]
    with open(os.path.join(out, "trials.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n_steps = round(configs[0][1].T / configs[0][1].dt) + 1
    arrays = {}
    for key in results[0][1]:
        arr = np.full((len(configs), a.seeds, n_steps), np.nan)
        for i, (_, series) in enumerate(results):
            arr[i // a.seeds, i % a.seeds, : len(series[key])] = series[key]
        arrays[key] = arr
    np.savez(os.path.join(out, "series.npz"), names=[c[0] for c in configs], dt=configs[0][1].dt, **arrays)
    print(f"wrote {len(rows)} trials to {out}")


if __name__ == "__main__":
    main()
