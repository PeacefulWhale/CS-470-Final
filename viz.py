"""Replay a single match for visual debugging.

  uv run python viz.py --seed 3                  # animate in a window
  uv run python viz.py --seed 3 --save run.gif   # write a GIF instead
  uv run python viz.py --seed 3 --png run.png    # static trajectory summary
  uv run python viz.py --seed 3 --empty --filter wander   # Milestone 2: particle filter alone
  uv run python viz.py --seed 3 --filter belief           # Milestone 4: closed loop on the filter's belief
Solid circles are the truth, dashed ones the hunter's belief; lines are the sensor rays.
"""

import argparse
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

from controller import FilterAgent, OracleAgent
from metrics import align_mod90
from rbpf import rotate90
from runner import make_cfg
from sim import run_trial


def draw_arena(ax, L):
    ax.set_xlim(-0.5, L + 0.5)
    ax.set_ylim(-0.5, L + 0.5)
    ax.set_aspect("equal")
    ax.plot([0, L, L, 0, 0], [0, 0, L, L, 0], "k-", lw=2)


def summary(log, cfg, path):
    """Static plot: both paths, the start and end poses, and the outcome."""
    fig, ax = plt.subplots(figsize=(6, 6))
    draw_arena(ax, cfg.arena.L)
    H, T = log["hunter"], log["target"]
    ax.plot(H[:, 0], H[:, 1], "b-", label="hunter")
    ax.plot(T[:, 0], T[:, 1], "r-", label="target")
    for P, c in [(H, "b"), (T, "r")]:
        ax.add_patch(Circle(P[0, :2], cfg.arena.r, fill=False, ec=c, ls=":"))
        ax.add_patch(Circle(P[-1, :2], cfg.arena.r, fill=False, ec=c))
    outcome = f"hit at {log['t_end']:.2f}s" if log["collided"] else f"miss, final dist {log['final_dist'] * 12:.1f} in"
    ax.set_title(outcome)
    ax.legend(loc="upper left")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(f"wrote {path}")


def scene(ax, log, cfg):
    """Draw the arena on ax and return update(k), which moves every artist to step k of the log."""
    L, r = cfg.arena.L, cfg.arena.r
    draw_arena(ax, L)
    hunter, target = (
        Circle((0, 0), r, color="tab:blue", alpha=0.6),
        Circle((0, 0), r, color="tab:red", alpha=0.6),
    )
    est_h = Circle((0, 0), r, fill=False, ec="tab:blue", ls="--")
    est_t = Circle((0, 0), r, fill=False, ec="tab:red", ls="--")
    for p in (hunter, target, est_h, est_t):
        ax.add_patch(p)
    (heading,) = ax.plot([], [], "k-", lw=2)
    rays = [ax.plot([], [], "-", color="tab:orange", lw=0.7, alpha=0.7)[0] for _ in log["angles"]]
    cloud = ax.scatter([], [], s=2, c="tab:green", alpha=0.3)
    title = ax.set_title("")
    # The belief may sit in any of the 4 symmetric copies of the arena; for display, rotate
    # it back into the truth's frame (k_back undoes the k that aligns truth to the belief).
    _, _, k_align = align_mod90(log["est_h"], log["hunter"], L=L)
    k_back = (4 - k_align) % 4

    def back(xy, k):
        return rotate90(np.column_stack([xy[..., 0], xy[..., 1], 0 * xy[..., 0]]), k, L)

    def update(k):
        x, y, th = log["hunter"][k]
        hunter.center, target.center = (x, y), log["target"][k, :2]
        est_h.center = back(log["est_h"][k, None, :2], k_back[k])[0, :2]
        est_t.center = back(log["est_t"][k, None, :2], k_back[k])[0, :2]
        target.set_visible(cfg.target_present)
        est_t.set_visible(bool(log["locked"][k]))
        heading.set_data([x, x + r * np.cos(th)], [y, y + r * np.sin(th)])
        for ray, a, z in zip(rays, log["angles"], log["z"][k]):
            ray.set_data([x, x + z * np.cos(th + a)], [y, y + z * np.sin(th + a)])
        if log["particles"][k] is not None:
            cloud.set_offsets(back(log["particles"][k][:, :2], k_back[k])[:, :2])
        title.set_text(f"t = {log['t'][k]:.2f} s")
        return [hunter, target, est_h, est_t, heading, cloud, title, *rays]

    return update


def animate(log, cfg, save=None, stride=1):
    fig, ax = plt.subplots(figsize=(6, 6))
    update = scene(ax, log, cfg)
    frames = range(0, len(log["t"]), stride)
    anim = FuncAnimation(fig, update, frames=frames, interval=1000 * cfg.dt * stride, blit=False)
    if save:
        anim.save(save, writer=PillowWriter(fps=int(1 / (cfg.dt * stride))))
        print(f"wrote {save}")
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam", type=float, default=None, help="PN constant (0 = pure pursuit)")
    ap.add_argument("--formation", default=None)
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--save", default=None, help="write the animation to this .gif")
    ap.add_argument("--png", default=None, help="write a static summary to this .png")
    ap.add_argument("--stride", type=int, default=1, help="animate every k-th step")
    ap.add_argument(
        "--filter",
        choices=["wander", "oracle", "belief"],
        default=None,
        help="run the particle filter, driving by wander, the oracle controller, or the filter's belief",
    )
    ap.add_argument("--noise", choices=["low", "default", "high"], default="default")
    ap.add_argument("--empty", action="store_true", help="no target (Milestone 2)")
    a = ap.parse_args()

    cfg = make_cfg(noise=a.noise, closed_loop=True)
    if a.lam is not None:
        cfg.control.lam = a.lam
    if a.formation:
        cfg.sensors.formation = a.formation
    if a.N:
        cfg.sensors.N = a.N
    cfg.target_present = not a.empty
    if a.filter:
        agent = partial(FilterAgent, drive=a.filter, log_particles=True)
    else:
        agent = OracleAgent
    log = run_trial(cfg, a.seed, agent)
    print(f"collided={log['collided']}  t_end={log['t_end']:.2f}s  final_dist={log['final_dist'] * 12:.1f} in")
    if a.png:
        summary(log, cfg, a.png)
    if a.save or not a.png:
        animate(log, cfg, a.save, a.stride)


if __name__ == "__main__":
    main()
