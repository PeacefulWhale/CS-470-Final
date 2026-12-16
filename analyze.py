"""Summarize a runner output folder: tables to stdout, ANEES-over-time plot to <folder>/anees.png.

uv run python analyze.py ../data/m2
"""

import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from metrics import BURN_IN_S, anees_bounds


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder")
    a = ap.parse_args()

    rows = defaultdict(list)
    with open(os.path.join(a.folder, "trials.csv")) as f:
        for r in csv.DictReader(f):
            rows[r["config"]].append(r)

    s = np.load(os.path.join(a.folder, "series.npz"))
    names, nees, dt = list(s["names"]), s["hunter_nees"], float(s["dt"])
    S = nees.shape[1]
    lo, hi = anees_bounds(3, S)
    burn = int(BURN_IN_S / dt)

    print(
        f"Hunter pose (n_x=3), {S} runs, scored after {BURN_IN_S:.0f} s on converged runs."
        f"  95% ANEES bounds for {S} runs: [{lo:.2f}, {hi:.2f}]"
    )
    print(
        f"{'config':<18}{'conv':>6}{'t_conv':>8}{'RMSE in':>9}"
        f"{'ANEES':>8}{'in-bounds':>11}{'median run':>12}"
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, name in enumerate(names):
        # ANEES(k): average NEES over the runs that have converged by step k, checked
        # against the chi^2 interval for that many runs.
        n_runs = np.sum(~np.isnan(nees[i]), axis=0)
        with np.errstate(all="ignore"):
            anees_t = np.nansum(nees[i], axis=0) / n_runs
        lo_t, hi_t = anees_bounds(3, np.maximum(n_runs, 1))
        ok = (n_runs > 0)[burn:]
        post = anees_t[burn:][ok]
        inside = np.mean((post >= lo_t[burn:][ok]) & (post <= hi_t[burn:][ok]))
        r = rows[name]
        t_conv = np.array([float(x["t_converge"]) for x in r])
        rmse = np.mean([float(x["hunter_rmse_in"]) for x in r])
        med = np.nanmedian([float(x["hunter_nees_mean"]) for x in r])
        print(
            f"{name:<18}{np.mean(~np.isnan(t_conv)):>6.0%}{np.nanmedian(t_conv):>7.2f}s"
            f"{rmse:>9.2f}{np.mean(post):>8.2f}{inside:>10.0%}{med:>12.2f}"
        )
        ax.plot(np.arange(len(anees_t)) * dt, anees_t, lw=1, label=name)
    ax.axhspan(lo, hi, color="gray", alpha=0.25, label="95% bounds")
    ax.axvline(BURN_IN_S, color="k", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("hunter ANEES")
    ax.legend(fontsize=7, ncol=2)
    path = os.path.join(a.folder, "anees.png")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
