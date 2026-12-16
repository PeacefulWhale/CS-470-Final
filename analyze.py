"""Summarize a runner output folder: tables to stdout, ANEES-over-time plots to <folder>/anees.png.

uv run python analyze.py ../data/m3
"""

import argparse
import csv
import os
import warnings
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import BURN_IN_S, anees_bounds

LABELS = {3: "hunter pose", 5: "pose + target position", 7: "pose + target position/velocity"}


def anees_summary(nees, n_x, burn):
    """ANEES(k) over the runs scored at step k, and the share of steps after `burn` inside the
    95% chi^2 interval for that many runs. Returns (anees_t, mean after burn, share inside)."""
    n_runs = np.sum(~np.isnan(nees), axis=0)
    with np.errstate(all="ignore"):
        anees_t = np.nansum(nees, axis=0) / n_runs
    lo, hi = anees_bounds(n_x, np.maximum(n_runs, 1))
    ok = (n_runs > 0)[burn:]
    if not ok.any():
        return anees_t, np.nan, np.nan
    post = anees_t[burn:][ok]
    inside = np.mean((post >= lo[burn:][ok]) & (post <= hi[burn:][ok]))
    return anees_t, float(np.mean(post)), float(inside)


def miss_breakdown(rows, names):
    """Why the filter-driven hunter missed, paired by seed with the perfect-information run at the
    same noise and speed: the oracle missed too (out of reach), the hunter never localized (no
    convergence), never started pursuit (no track), or it tracked but still ran out of time."""
    oracle = {}
    for name in names:
        for r in rows[name]:
            if r["drive"] == "oracle":
                oracle[r["noise"], r["speed_ratio"], r["seed"]] = int(r["collided"])
    lines = []
    for name in names:
        misses = [r for r in rows[name] if r["drive"] != "oracle" and not int(r["collided"])]
        if not misses:
            continue
        mine = [r for r in misses if oracle.get((r["noise"], r["speed_ratio"], r["seed"]), 1)]
        lost = sum(r["t_converge"] == "nan" for r in mine)
        blind = sum(r["t_converge"] != "nan" and r["t_track"] == "nan" for r in mine)
        lines.append((name, len(misses), len(misses) - len(mine), lost, blind, len(mine) - lost - blind))
    if lines:
        print("\nMisses by cause (paired with the oracle on the same seed)")
        print(f"{'config':<24}{'misses':>7}{'oracle too':>11}{'no conv':>9}{'no track':>9}{'tracked':>9}")
        for name, *c in lines:
            print(f"{name:<24}" + "".join(f"{v:>{w}}" for v, w in zip(c, (7, 11, 9, 9, 9))))


def main():
    warnings.filterwarnings("ignore", "Mean of empty slice")  # configs where a NEES is never scored
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    a = ap.parse_args()

    rows = defaultdict(list)
    with open(os.path.join(a.folder, "trials.csv")) as f:
        for r in csv.DictReader(f):
            rows[r["config"]].append(r)

    def col(name, key):
        return np.array([float(x[key]) for x in rows[name]])

    s = np.load(os.path.join(a.folder, "series.npz"))
    names, dt = list(s["names"]), float(s["dt"])
    keys = [k for k in s.files if "nees" in k and np.any(~np.isnan(s[k]))]
    burn_s = float(s["burn_s"]) if "burn_s" in s.files else BURN_IN_S
    burn = round(burn_s / dt)
    S = s[keys[0]].shape[1]
    closed_loop = bool(s["closed"]) if "closed" in s.files else False

    if closed_loop:
        print(f"Interception ({S} paired runs; a miss runs the full 30 s). Times in s, distances in inches.\n")
        print("t_conv: position error under 6 in for good (truth); t_track: controller starts pursuit (belief);")
        print("search: share of the match spent searching.\n")
        print(
            f"{'config':<24}{'hit':>6}{'t_hit':>7}{'median t':>10}{'final dist':>12}{'t_conv':>8}{'t_track':>8}{'search':>8}"
        )
        for name in names:
            hit, t = col(name, "collided") > 0, col(name, "t_end")
            t_hit = f"{t[hit].mean():>7.2f}" if hit.any() else f"{'-':>7}"
            print(
                f"{name:<24}{hit.mean():>6.0%}{t_hit}{np.median(t):>10.2f}{col(name, 'final_dist_in').mean():>12.1f}"
                f"{np.nanmean(col(name, 't_converge')):>8.2f}{np.nanmean(col(name, 't_track')):>8.2f}"
                f"{col(name, 'search_frac').mean():>8.0%}"
            )
        miss_breakdown(rows, names)
        print()

    if closed_loop:
        print(f"{S} paired runs per config; errors from the first step (target errors from its first sighting).")
    else:
        print(f"{S} paired runs per config; errors after {burn_s:.0f} s, NEES on converged runs only.")
    print("RMSE in inches (velocity in in/s); pred = h-step prediction.\n")
    print(f"{'config':<24}{'conv':>6}{'seen':>6}{'hunter':>8}{'pred':>7}{'target':>8}{'pred':>7}{'vel':>7}")
    with np.errstate(all="ignore"):
        for name in names:
            print(
                f"{name:<24}{np.mean(~np.isnan(col(name, 't_converge'))):>6.0%}"
                f"{np.mean(~np.isnan(col(name, 't_first_seen'))):>6.0%}"
                f"{np.nanmean(col(name, 'hunter_rmse_in')):>8.2f}{np.nanmean(col(name, 'hunter_pred_rmse_in')):>7.2f}"
                f"{np.nanmean(col(name, 'target_rmse_in')):>8.2f}{np.nanmean(col(name, 'target_pred_rmse_in')):>7.2f}"
                f"{np.nanmean(col(name, 'target_vel_rmse_in_s')):>7.1f}"
            )

    fig, axes = plt.subplots(len(keys), 1, figsize=(9, 2.6 * len(keys)), squeeze=False)
    for ax, key in zip(axes[:, 0], keys):
        n_x = int(key[-1])
        lo, hi = anees_bounds(n_x, S)
        print(f"\nANEES {key} ({LABELS[n_x]}); 95% bounds for {S} runs [{lo:.2f}, {hi:.2f}]")
        print(f"{'config':<24}{'ANEES':>8}{'in-bounds':>11}{'median run':>12}")
        for i, name in enumerate(names):
            anees_t, mean, inside = anees_summary(s[key][i], n_x, burn)
            with np.errstate(all="ignore"):
                med = np.nanmedian(np.nanmean(s[key][i][:, burn:], axis=1))
            print(f"{name:<24}{mean:>8.2f}{inside:>10.0%}{med:>12.2f}")
            ax.plot(np.arange(len(anees_t)) * dt, anees_t, lw=1, label=name)
        ax.axhspan(lo, hi, color="gray", alpha=0.25)
        ax.axvline(burn_s, color="k", ls=":", lw=1)
        ax.set_yscale("log")
        ax.set_ylabel(key)
    axes[0, 0].legend(fontsize=6, ncol=4)
    axes[-1, 0].set_xlabel("time [s]")
    path = os.path.join(a.folder, "anees.png")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
