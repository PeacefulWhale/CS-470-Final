# CS 470 Final: RBPF Hunter

A hunter robot in a 12×12 ft arena that does not know its own pose has to find and ram a target that moves at random. It uses only range rays, a Rao-Blackwellized particle filter, and PN/PP guidance.

```bash
uv sync
uv run pytest                                  # math sanity tests
uv run python viz.py --seed 3                  # watch one match (--save x.gif, --png x.png, --lam 0 for pure pursuit)
uv run python viz.py --seed 3 --empty --filter wander   # particle filter alone in the empty arena
uv run python viz.py --seed 3 --filter wander  # full RBPF with the target (Milestone 3)
uv run python viz.py --seed 3 --filter belief  # closed loop: steering on the filter's belief (Milestone 4)
uv run python runner.py --grid m4 --seeds 50   # paired Monte Carlo -> ../data/m4/ (grids: m2, m2_tune, m3, m3_wallw, m3_ni, m4, m4_speed, m4_stress, m4_particles, m4_search, m4_guidance, m4_ni)
uv run python analyze.py ../data/m4            # tables (interception, RMSE, ANEES) and anees.png
```

| file            | contents                                                                             |
| --------------- | ------------------------------------------------------------------------------------ |
| `config.py`     | every parameter, the sensor formations, σ_eff²                                       |
| `geometry.py`   | ray–wall and ray–circle distances, `angle_diff` (shared by the world and the filter) |
| `sim.py`        | odometry motion model, target maneuver script, noisy sensors, `run_trial`            |
| `controller.py` | PN/PP blended guidance with a search fallback, and the oracle agent                  |
| `rbpf.py`       | the RBPF: pose particles + per-particle target Kalman filters, beam model, gating, negative information, symmetry folding, h-step prediction |
| `metrics.py`    | mod-90° alignment, RMSE, NEES/ANEES and χ² bounds, convergence                        |
| `runner.py`     | paired Monte Carlo grids, writes CSV + per-step NEES                                  |
| `analyze.py`    | summary tables and ANEES-over-time plot                                              |
| `viz.py`        | replay one match                                                                     |

Units are ft, s and rad internally; metrics are reported in inches. Decisions, fixes and per-milestone results are in `../Changelog.md` (outside the repo).
