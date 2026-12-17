"""Paired Monte Carlo runner. Every configuration in a grid plays the same seeds 0..S-1.

  uv run python runner.py --grid m2 --seeds 50          # writes ../data/m2/{trials.csv, series.npz}

Milestones 2-3 run the full 30 s with test driving and score errors after a 5 s burn-in. The
closed-loop grids (m4*) stop at collision and score from the first step, so the time spent
becoming confident counts; t_converge (truth: position error below 6 in for good) and t_track
(belief: the controller leaves its search mode) report how long that takes.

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

# Noise levels: sensor tau and sigma_b scale by s, odometry alpha (a variance coefficient) by s^2.
NOISE = {"low": 0.25, "default": 1.0, "high": 2.0, "x4": 4.0, "x8": 8.0}  # x4, x8: stress tests
LEVELS = ("low", "default", "high")  # the main sweep


def make_cfg(
    formation="360",
    N=8,
    target=True,
    noise="default",
    speed=1.0,
    closed_loop=False,
    search=None,
    lam=None,
    **filter_overrides,
):
    """A Config for one grid cell.

    Open loop (Milestones 2-3) runs the full T (no stop on collision) so every run gives 30 s of
    tracking data. closed_loop stops at collision. speed scales the target's v_max and w_max
    (target/hunter speed ratio = speed, since both default to 4 ft/s). search overrides the lost-target
    behaviour (Control.search, default from config.py); lam overrides the PN constant (0 = pure pursuit).
    """
    cfg = Config()
    cfg.target_present = target
    cfg.stop_on_collision = closed_loop
    cfg.sensors.formation, cfg.sensors.N = formation, N
    s = NOISE[noise]
    cfg.noise.tau *= s
    cfg.noise.sigma_b *= s
    cfg.hunter.alpha = tuple(a * s**2 for a in cfg.hunter.alpha)
    cfg.target.v_max *= speed
    cfg.target.w_max *= speed
    if search is not None:
        cfg.control.search = search
    if lam is not None:
        cfg.control.lam = lam
    for key, val in filter_overrides.items():
        setattr(cfg.filter, key, val)
    return cfg


FORMATIONS = ("360", "hemisphere", "front", "front_eyes")
COUNTS = (4, 8, 16, 32)
SPEEDS = (1.0, 1.25, 1.5, 1.75, 2.0)  # target/hunter speed ratio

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
    # Milestone 4: closed loop. Every formation x N x noise level steering on the filter's belief,
    # plus a perfect-information baseline per noise level (guidance on the true state; the trajectory
    # does not depend on the sensors, so one formation suffices).
    "m4": lambda: (
        [
            (f"{f} N={N} {lvl}", make_cfg(f, N, noise=lvl, closed_loop=True), "belief")
            for lvl in LEVELS
            for f in FORMATIONS
            for N in COUNTS
        ]
        + [(f"oracle {lvl}", make_cfg(noise=lvl, closed_loop=True), "oracle") for lvl in LEVELS]
    ),
    # Speed sensitivity: target/hunter speed ratio from equal to 2x, every formation and N, at default
    # and high noise, plus the perfect-information baseline on the same seeds.
    "m4_speed": lambda: (
        [
            (f"{f} N={N} {lvl} x{k}", make_cfg(f, N, noise=lvl, speed=k, closed_loop=True), "belief")
            for lvl in ("default", "high")
            for k in SPEEDS
            for f in FORMATIONS
            for N in COUNTS
        ]
        + [
            (f"oracle {lvl} x{k}", make_cfg(noise=lvl, speed=k, closed_loop=True), "oracle")
            for lvl in ("default", "high")
            for k in SPEEDS
        ]
    ),
    # Where it starts to miss: sensor and odometry noise 4x and 8x the default, target twice as fast.
    "m4_stress": lambda: (
        [
            (f"{f} N={N} {lvl}", make_cfg(f, N, noise=lvl, speed=2.0, closed_loop=True), "belief")
            for lvl in ("x4", "x8")
            for f in FORMATIONS
            for N in COUNTS
        ]
        + [(f"oracle {lvl}", make_cfg(noise=lvl, speed=2.0, closed_loop=True), "oracle") for lvl in ("x4", "x8")]
    ),
    # Particle count: the closed-loop over-confidence is a start-up deprivation effect (the first scans
    # leave nearly all weight on the one particle nearest the truth), so it should shrink as M grows.
    "m4_particles": lambda: [
        (f"{f} N={N} M={M}", make_cfg(f, N, closed_loop=True, M=M), "belief")
        for f in ("360", "front")
        for N in (8, 32)
        for M in (250, 500, 1000, 2000, 5000, 10000)
    ],
    # Guidance ablation: PN + PP blend (lam = 3) vs pure pursuit (lam = 0) against faster targets, steering
    # on the filter's belief and on the true state (where only the guidance law differs).
    "m4_guidance": lambda: (
        [
            (
                f"{f} N={N} {lvl} x{k} lam={lam:g}",
                make_cfg(f, N, noise=lvl, speed=k, closed_loop=True, lam=lam),
                "belief",
            )
            for lvl in ("default", "high")
            for k in (1.0, 1.5, 2.0)
            for f in ("360", "front")
            for N in (8, 32)
            for lam in (0.0, 3.0)
        ]
        + [
            (f"oracle {lvl} x{k} lam={lam:g}", make_cfg(noise=lvl, speed=k, closed_loop=True, lam=lam), "oracle")
            for lvl in ("default", "high")
            for k in (1.0, 1.5, 2.0)
            for lam in (0.0, 3.0)
        ]
    ),
    # Negative information in the closed loop (Milestone 3 tested it with test driving only), target twice as
    # fast, up to the noise where the target starts getting lost.
    "m4_ni": lambda: [
        (f"{f} N={N} {lvl} NI={ni}", make_cfg(f, N, noise=lvl, speed=2.0, closed_loop=True, neg_info=ni), "belief")
        for lvl in ("default", "high", "x4")
        for f in ("360", "front")
        for N in (4, 16)
        for ni in (True, False)
    ],
    # Lost-target behaviour: spin in place vs chase the coasting estimate, in the conditions where the
    # target gets lost (target twice as fast, high to x8 noise).
    "m4_search": lambda: [
        (f"{f} N={N} {lvl} {mode}", make_cfg(f, N, noise=lvl, speed=2.0, closed_loop=True, search=mode), "belief")
        for lvl in ("high", "x4", "x8")
        for mode in ("spin", "chase")
        for f in FORMATIONS
        for N in COUNTS
    ],
}


def one_trial(job):
    name, cfg, drive, seed = job
    t0 = time.perf_counter()
    log = run_trial(cfg, seed, partial(FilterAgent, drive=drive))
    runtime = time.perf_counter() - t0
    closed = cfg.stop_on_collision
    m = episode_metrics(log, cfg.arena.L, mask_unconverged=not closed)
    n = len(log["hunter"])
    burn = 0 if closed else round(BURN_IN_S / cfg.dt)
    tgt = max(burn, m["first_lock"])  # target errors only once it has been seen
    # Pursuit mode: the controller's own test (target seen, position std under the search threshold).
    pos_std = np.sqrt(np.trace(log["cov"][:, 3:5, 3:5], axis1=1, axis2=2) / 2)
    pursuit = log["locked"] & (pos_std <= cfg.control.search_pos_std)
    first_track = np.argmax(pursuit) if pursuit.any() else n

    def mean(x):
        return float(np.nanmean(x)) if np.any(~np.isnan(x)) else np.nan

    row = {
        "config": name,
        "seed": seed,
        "formation": cfg.sensors.formation,
        "N": cfg.sensors.N,
        "noise": cfg.noise.tau,
        "speed_ratio": cfg.target.v_max / cfg.hunter.v_max,
        "drive": drive,
        "search": cfg.control.search,
        "M": cfg.filter.M,
        "lam": cfg.control.lam,
        "neg_info": int(cfg.filter.neg_info),
        "t_converge": m["conv"] * cfg.dt if m["conv"] < n else np.nan,
        "t_first_seen": m["first_lock"] * cfg.dt if m["first_lock"] < n else np.nan,
        "t_track": first_track * cfg.dt if first_track < n else np.nan,
        "search_frac": float(np.mean(~pursuit)),
        "hunter_err_mean_in": FT_TO_IN * float(np.nanmean(np.hypot(*m["filt_err"][:, :2].T))),
        "hunter_rmse_in": rmse_in(m["filt_err"][burn:, :2]),
        "hunter_pred_rmse_in": rmse_in(m["pred_err"][burn:, :2]),
        "target_rmse_in": rmse_in(m["filt_err"][tgt:, 3:5]) if tgt < n else np.nan,
        "target_pred_rmse_in": rmse_in(m["pred_err"][tgt:, 3:5]) if tgt < n else np.nan,
        "target_vel_rmse_in_s": rmse_in(m["filt_err"][tgt:, 5:7]) if tgt < n else np.nan,
        "hunter_nees_mean": mean(m["filt_nees3"][burn:]),
        "joint_nees7_mean": mean(m["filt_nees7"][burn:]),
        "collided": int(log["collided"]),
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
    closed = configs[0][1].stop_on_collision
    burn_s = 0.0 if closed else BURN_IN_S
    names = [c[0] for c in configs]
    np.savez(os.path.join(out, "series.npz"), names=names, dt=configs[0][1].dt, burn_s=burn_s, closed=closed, **arrays)
    print(f"wrote {len(rows)} trials to {out}")


if __name__ == "__main__":
    main()
