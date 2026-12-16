"""Paired Monte Carlo runner. Every configuration in a grid plays the same seeds 0..S-1.

  uv run python runner.py --grid m2 --seeds 50          # writes ../data/m2/{trials.csv, series.npz}

trials.csv has one row of scalar metrics per (config, seed); series.npz holds per-step NEES
arrays (configs x seeds x steps, NaN after a match ends) for the ANEES-over-time plots.
"""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from config import Config
from controller import FilterAgent
from metrics import BURN_IN_S, FT_TO_IN, hunter_metrics, rmse_in
from sim import run_trial


def m2_cfg(N, beta0=None, B_eff=None, formation="360"):
    cfg = Config()
    cfg.target_present = False
    cfg.sensors.formation, cfg.sensors.N = formation, N
    if beta0 is not None:
        cfg.filter.beta0 = beta0
    if B_eff is not None:
        cfg.filter.B_eff = B_eff
    return cfg


GRIDS = {
    # Milestone 2: hunter-only filter, empty arena, wander driving, tuned tempering.
    "m2": lambda: [
        (f"{form} N={N}", m2_cfg(N, formation=form), "wander")
        for form in ("360", "hemisphere", "front", "front_eyes")
        for N in (4, 8, 16, 32)
    ],
    # The tuning that chose beta0: no tempering, the textbook B_eff/N rule, constant beta.
    "m2_tune": lambda: [
        (name, m2_cfg(N, b0, B), "wander")
        for N in (4, 8, 16, 32)
        for name, b0, B in [
            (f"none N={N}", 1.0, np.inf),
            (f"B_eff=3 N={N}", 1.0, 3.0),
            (f"beta=0.6 N={N}", 0.6, np.inf),
            (f"beta=0.75 N={N}", 0.75, np.inf),
            (f"beta=0.85 N={N}", 0.85, np.inf),
        ]
    ],
}


def one_trial(job):
    name, cfg, drive, seed = job
    log = run_trial(cfg, seed, partial(FilterAgent, drive=drive))
    hm = hunter_metrics(log, cfg.arena.L)
    burn = int(BURN_IN_S / cfg.dt)
    row = {
        "config": name,
        "seed": seed,
        "formation": cfg.sensors.formation,
        "N": cfg.sensors.N,
        "beta": cfg.filter.beta0 * min(1.0, cfg.filter.B_eff / cfg.sensors.N),
        "hunter_rmse_in": rmse_in(hm["err"][burn:, :2]),
        "hunter_final_err_in": FT_TO_IN * np.hypot(*hm["err"][-1, :2]),
        "t_converge": hm["conv"] * cfg.dt if hm["conv"] < len(hm["err"]) else np.nan,
        "hunter_nees_mean": float(np.nanmean(hm["nees"][burn:])) if hm["conv"] < len(hm["err"]) else np.nan,
        "collided": log["collided"],
        "t_end": log["t_end"],
        "final_dist_in": FT_TO_IN * log["final_dist"],
    }
    return row, hm["nees"]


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
    nees = np.full((len(configs), a.seeds, n_steps), np.nan)
    for i, (_, series) in enumerate(results):
        nees[i // a.seeds, i % a.seeds, : len(series)] = series
    np.savez(
        os.path.join(out, "series.npz"),
        names=[c[0] for c in configs],
        hunter_nees=nees,
        dt=configs[0][1].dt,
    )
    print(f"wrote {len(rows)} trials to {out}")


if __name__ == "__main__":
    main()
