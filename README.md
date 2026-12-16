# CS 470 Final: RBPF Hunter

A hunter robot in a 12×12 ft arena that does not know its own pose has to find and ram a target that moves at random. It uses only range rays, a Rao-Blackwellized particle filter, and PN/PP guidance.

```bash
uv sync
uv run pytest                                  # math sanity tests
uv run python viz.py --seed 3                  # watch one match (--save x.gif, --png x.png, --lam 0 for pure pursuit)
```

| file            | contents                                                                             |
| --------------- | ------------------------------------------------------------------------------------ |
| `config.py`     | every parameter, the sensor formations, σ_eff²                                       |
| `geometry.py`   | ray–wall and ray–circle distances, `angle_diff` (shared by the world and the filter) |
| `sim.py`        | odometry motion model, target maneuver script, noisy sensors, `run_trial`            |
| `controller.py` | PN/PP blended guidance with a search fallback, and the oracle agent                  |
| `viz.py`        | replay one match                                                                     |

Units are ft, s and rad internally; metrics are reported in inches.
