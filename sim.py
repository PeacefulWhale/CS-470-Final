"""Ground-truth world: differential-drive motion, the target's maneuver script, noisy range sensors.

Random streams (paired Monte Carlo): each trial seed spawns four independent generators,
  world  - spawn poses and the whole target script (drawn up front, so the target path
           depends only on the seed, never on the hunter, sensor count or formation)
  motion - hunter actuation noise
  sensor - hidden per-sensor (b_i, sigma_i) and per-step range noise
  filter - everything the hunter's estimator samples
"""

import numpy as np
from config import Config, sensor_angles
from geometry import angle_diff, ray_circle, ray_wall


# ---------------------------------------------------------------- motion model
def odom_from_cmd(v, w, dt):
    """Odometry (rot1, trans, rot2) for driving at constant (v, w) for dt.

    The robot moves on an arc; in odometry form it turns half the heading change,
    drives the chord 2 (v/w) sin(w dt / 2), then turns the other half.
    """
    half = w * dt / 2
    trans = v * dt * np.sinc(half / np.pi)  # np.sinc(x) = sin(pi x)/(pi x)
    return half, trans, half


def motion_step(pose, odom, alpha, L=None, r=0.0, rng=None):
    """Sample x_t ~ p(x_t | u_t, x_{t-1}) with the odometry motion model (Thrun, Table 5.6).

    pose: (..., 3) array [x, y, theta]; odom = (rot1, trans, rot2); rng=None means noise-free.
    Each component is perturbed by zero-mean Gaussian noise with
      var(rot1) = a1 rot1^2 + a2 trans^2
      var(trans) = a3 trans^2 + a4 (rot1^2 + rot2^2)
      var(rot2) = a1 rot2^2 + a2 trans^2.
    For a near-zero translation (turn in place) all rotation goes into rot2 so the
    direction of a tiny translation never picks up spurious heading noise.
    The result is clamped to the arena interior [r, L - r] (robots stop at walls); L=None skips the clamp.
    """
    rot1, trans, rot2 = odom
    if trans < 0.03:
        rot1, rot2 = 0.0, rot1 + rot2
    pose = np.array(pose, dtype=float)
    shape = pose.shape[:-1]
    if rng is not None:
        a1, a2, a3, a4 = alpha
        sd_rot1 = np.sqrt(a1 * rot1**2 + a2 * trans**2)
        sd_trans = np.sqrt(a3 * trans**2 + a4 * (rot1**2 + rot2**2))
        sd_rot2 = np.sqrt(a1 * rot2**2 + a2 * trans**2)
        rot1 = rot1 + sd_rot1 * rng.normal(0, 1, shape)
        trans = trans + sd_trans * rng.normal(0, 1, shape)
        rot2 = rot2 + sd_rot2 * rng.normal(0, 1, shape)
    heading = pose[..., 2] + rot1
    pose[..., 0] += trans * np.cos(heading)
    pose[..., 1] += trans * np.sin(heading)
    pose[..., 2] = angle_diff(heading + rot2, 0.0)
    if L is not None:
        pose[..., :2] = np.clip(pose[..., :2], r, L - r)
    return pose


# ---------------------------------------------------------------- the world
def spawn(cfg: Config, rng):
    """Random poses: hunter in the left half, target in the right half, uniform headings."""
    L, r = cfg.arena.L, cfg.arena.r
    hunter = np.array(
        [rng.uniform(r, L / 2 - r), rng.uniform(r, L - r), rng.uniform(-np.pi, np.pi)]
    )
    target = np.array(
        [
            rng.uniform(L / 2 + r, L - r),
            rng.uniform(r, L - r),
            rng.uniform(-np.pi, np.pi),
        ]
    )
    return hunter, target


def random_maneuver(robot, rng):
    """One maneuver (v, w, duration): straight, arc, turn in place, or pause."""
    kind = rng.choice(4, p=[0.35, 0.35, 0.2, 0.1])
    dur = rng.uniform(0.5, 2.0)
    sign = rng.choice([-1, 1])
    if kind == 0:
        return robot.v_max, 0.0, dur
    if kind == 1:
        return (
            robot.v_max * rng.uniform(0.5, 1.0),
            sign * robot.w_max * rng.uniform(0.15, 0.5),
            dur,
        )
    if kind == 2:
        return 0.0, sign * robot.w_max, dur
    return 0.0, 0.0, dur


def target_script(start, cfg: Config, rng, n_steps):
    """The target's whole path, drawn up front: (n_steps+1, 5) rows of [x, y, theta, vx, vy].

    The target chains random maneuvers. If a step would put it against a wall it stays put
    and turns in place toward a random interior point, then carries on.
    """
    L, r, dt, robot = cfg.arena.L, cfg.arena.r, cfg.dt, cfg.target
    pose = start.copy()
    v, w, left = random_maneuver(robot, rng)
    path = np.zeros((n_steps + 1, 5))
    path[0, :3] = pose
    for k in range(1, n_steps + 1):
        if left <= 0:
            v, w, left = random_maneuver(robot, rng)
        nxt = motion_step(
            pose, odom_from_cmd(v, w, dt), None
        )  # unclamped, to detect a wall
        if not (r <= nxt[0] <= L - r and r <= nxt[1] <= L - r):
            goal = rng.uniform(L / 4, 3 * L / 4, 2)
            turn = angle_diff(np.arctan2(goal[1] - pose[1], goal[0] - pose[0]), pose[2])
            v, w, left = 0.0, np.sign(turn) * robot.w_max, abs(turn) / robot.w_max
            nxt = motion_step(pose, odom_from_cmd(v, w, dt), None, L, r)
        path[k, :3] = nxt
        path[k, 3:] = v * np.cos(nxt[2]), v * np.sin(nxt[2])
        pose, left = nxt, left - dt
    path[0, 3:] = path[1, 3:]
    return path


def make_sensors(cfg: Config, rng):
    """Hidden per-sensor calibration: b_i ~ N(mu_b, sigma_b^2), sigma_i ~ HalfNormal(tau) (floored > 0)."""
    n, N = cfg.noise, cfg.sensors.N
    b = rng.normal(n.mu_b, n.sigma_b, N)
    sigma = np.maximum(np.abs(rng.normal(0, n.tau, N)), 1e-3)
    return b, sigma


def true_ranges(hunter, target_xy, angles, L, r):
    """Noise-free range of each beam: the nearest of wall and target surface (target_xy=None: walls only)."""
    phi = hunter[2] + angles
    wall = ray_wall(hunter[0], hunter[1], phi, L)
    if target_xy is None:
        return wall
    tgt = ray_circle(hunter[0], hunter[1], phi, target_xy[0], target_xy[1], r)
    return np.minimum(wall, tgt)


def sense(hunter, target_xy, angles, b, sigma, L, r, rng):
    """Measured ranges z_i = true range + eps_i, eps_i ~ N(b_i, sigma_i^2)."""
    d = true_ranges(hunter, target_xy, angles, L, r)
    return np.maximum(d + b + sigma * rng.normal(0, 1, len(angles)), 0.0)


# ---------------------------------------------------------------- one match
def run_trial(cfg: Config, seed, make_agent):
    """Play one match and return a log of arrays.

    make_agent(cfg, rng_filter) builds the hunter's brain; agent.act(z, truth) returns
    (v, w, belief). Only the oracle agent looks at `truth`; the filter uses z alone.
    The match ends at center distance <= 2r (collision) or after cfg.T seconds.
    final_dist is the surface-to-surface gap max(0, center distance - 2r), so a hit scores 0.
    """
    rng_world, rng_motion, rng_sensor, rng_filter = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    ]
    L, r, dt = cfg.arena.L, cfg.arena.r, cfg.dt
    n_steps = int(round(cfg.T / dt))
    hunter, target0 = spawn(cfg, rng_world)
    target = target_script(target0, cfg, rng_world, n_steps)
    angles = sensor_angles(cfg.sensors)
    b, sigma = make_sensors(cfg, rng_sensor)
    agent = make_agent(cfg, rng_filter)

    keys = ["hunter", "z", "cmd", "est_h", "est_t", "cov", "locked", "particles"]
    log = {k: [] for k in keys}
    collided = False
    for k in range(n_steps + 1):
        target_xy = target[k, :2] if cfg.target_present else None
        z = sense(hunter, target_xy, angles, b, sigma, L, r, rng_sensor)
        v, w, belief = agent.act(z, {"hunter": hunter, "target": target[k]})
        for key, val in [
            ("hunter", hunter),
            ("z", z),
            ("cmd", (v, w)),
            ("est_h", belief["hunter"]),
            ("est_t", belief["target"]),
            ("cov", belief["cov"]),
            ("locked", belief["locked"]),
            ("particles", belief.get("particles")),
        ]:
            log[key].append(val)
        collided = (
            cfg.target_present and np.hypot(*(hunter[:2] - target[k, :2])) <= 2 * r
        )
        if collided or k == n_steps:
            break
        hunter = motion_step(
            hunter, odom_from_cmd(v, w, dt), cfg.hunter.alpha, L, r, rng=rng_motion
        )

    out = {key: np.array(val) for key, val in log.items() if key != "particles"}
    out["particles"] = log["particles"]
    n = len(out["hunter"])
    out.update(
        t=np.arange(n) * dt,
        target=target[:n],
        angles=angles,
        b=b,
        sigma=sigma,
        collided=bool(collided),
        t_end=(n - 1) * dt,
        final_dist=max(
            0.0, float(np.hypot(*(out["hunter"][-1, :2] - target[n - 1, :2]))) - 2 * r
        ),
    )
    return out
