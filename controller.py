"""Guidance: a blend of Proportional Navigation (PN) and Pure Pursuit (PP), driven by the belief.

A belief is a dict with
  hunter: [x, y, theta]  target: [x, y, vx, vy]  cov: 7x7 covariance of (hunter, target)
  locked: whether the target has been detected.

Turn-rate command (Breivik & Fossen 2008; Girard & Kabamba 2015):
  LOS angle  beta     = atan2(dy, dx),              d = p_T - p_H
  LOS rate   beta_dot = (dx dvy - dy dvx) / R^2,     dv = v_T - v_H,  R floored at R_min
  w = K_pp * angle_diff(beta, theta)  +  c * lam * beta_dot
The PP term keeps a differential-drive robot pointed at the target; the PN term adds a lead
proportional to the LOS rate. The PN weight c = 1 / (1 + tr(P_vel) / sigma_v0^2) is near 1
when the target velocity is well known and falls to 0 (pure pursuit) when it is not.
"""

from collections import deque

import numpy as np

from geometry import angle_diff
from rbpf import RBPF
from sim import random_maneuver


def command(belief, v_prev, robot, ctrl):
    """Return (v, w) for the hunter. v_prev is the hunter's last commanded forward speed."""
    x, y, th = belief["hunter"]
    tx, ty, tvx, tvy = belief["target"]
    P_pos = belief["cov"][3:5, 3:5]
    P_vel = belief["cov"][5:7, 5:7]

    # Target-acquisition fallback: spin in place (with a slow creep) until the target is found. With
    # search = "chase", a target that was seen and then lost is chased at its estimate first, and the
    # spin resumes once that estimate is reached (within R_min) without the target turning up.
    dx, dy = tx - x, ty - y
    lost = np.sqrt(np.trace(P_pos) / 2) > ctrl.search_pos_std
    at_estimate = np.hypot(dx, dy) < ctrl.R_min
    if not belief["locked"] or (lost and (ctrl.search == "spin" or at_estimate)):
        return 0.1 * robot.v_max, robot.w_max

    dvx, dvy = tvx - v_prev * np.cos(th), tvy - v_prev * np.sin(th)
    R = max(np.hypot(dx, dy), ctrl.R_min)  # close-range singularity guard
    beta = np.arctan2(dy, dx)
    beta_dot = (dx * dvy - dy * dvx) / R**2
    if abs(beta_dot) < ctrl.beta_dot_deadband:
        beta_dot = 0.0

    c = 1.0 / (1.0 + np.trace(P_vel) / ctrl.sigma_v0**2)
    err = angle_diff(beta, th)
    w = np.clip(ctrl.K_pp * err + c * ctrl.lam * beta_dot, -robot.w_max, robot.w_max)

    # Drive forward only when roughly facing the target; turning and driving share the motor budget:
    # |v|/v_max + |w|/w_max <= 1.
    v = robot.v_max * max(0.0, np.cos(err))
    v = min(v, robot.v_max * (1 - abs(w) / robot.w_max))
    return v, w


def oracle_belief(truth):
    """A belief equal to the ground truth, with (almost) zero covariance (prediction = truth too)."""
    h, t, cov = truth["hunter"].copy(), truth["target"][[0, 1, 3, 4]].copy(), np.eye(7) * 1e-9
    return {"hunter": h, "target": t, "cov": cov, "locked": True, "pred_h": h, "pred_t": t, "pred_cov": cov}


class OracleAgent:
    """Steers with the exact ground truth (Milestone 1 and the oracle baseline)."""

    def __init__(self, cfg, rng=None):
        self.cfg, self.v = cfg, 0.0

    def act(self, z, truth):
        belief = oracle_belief(truth)
        v, w = command(belief, self.v, self.cfg.hunter, self.cfg.control)
        self.v = v
        return v, w, belief


class Wander:
    """Scripted test driving for the empty arena: random maneuvers, turning back from walls.

    It peeks at the true pose only to avoid driving into walls; it is a test harness, not the hunter's brain.
    """

    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.v, self.w, self.left = 0.0, 0.0, 0.0

    def __call__(self, truth):
        L, robot = self.cfg.arena.L, self.cfg.hunter
        x, y, th = truth["hunter"]
        to_center = angle_diff(np.arctan2(L / 2 - y, L / 2 - x), th)
        near_wall = min(x, y, L - x, L - y) < 1.5
        if near_wall and abs(to_center) > np.pi / 4:
            self.left = 0.0
            return 0.0, np.sign(to_center) * robot.w_max
        if self.left <= 0:
            self.v, self.w, self.left = random_maneuver(robot, self.rng)
        self.left -= self.cfg.dt
        return self.v, self.w


class FilterAgent:
    """Runs the RBPF on the sensor readings and drives with drive = "wander" | "oracle" | "belief".

    The logged belief is always the filter's. In Milestones 2-3 the steering comes from a test
    driver (wander, or guidance on the true state) so that filter errors cannot feed back into the
    trajectory. "belief" closes the loop (Milestone 4): guidance runs on the filter's dominant mode.
    The target's range and bearing relative to the hunter are the same in every symmetric mode, so
    steering is correct even when the filter has picked a rotated copy of the arena.

    h-step prediction: the agent keeps the particle sets of the last h steps and the commands
    since; at step t it pushes the set from t-h through those commands without measurements,
    giving p(X_t, alpha_t | z_{1:t-h}, u_{1:t}) to score against the truth at t.
    """

    def __init__(self, cfg, rng, drive="wander", log_particles=False):
        drive_rng, filter_rng = rng.spawn(2)
        self.cfg, self.drive, self.log_particles = cfg, drive, log_particles
        self.pf = RBPF(cfg, filter_rng)
        self.wander = Wander(cfg, drive_rng)
        self.u = None  # last command, needed for the next predict step
        self.h = round(cfg.filter.horizon / cfg.dt)
        self.past_states, self.past_u = deque(maxlen=self.h), deque(maxlen=self.h)

    def act(self, z, truth):
        if self.u is not None:
            self.pf.predict(*self.u)
        self.pf.update(z)
        mean, cov, folded = self.pf.belief()
        belief = {"hunter": mean[:3], "target": mean[3:], "cov": cov, "locked": self.pf.seen}
        if self.h > 0 and len(self.past_states) == self.h:
            pm, pc, _ = self.pf.belief(self.pf.propagate(self.past_states[0], self.past_u))
        else:
            pm, pc = np.full(7, np.nan), np.full((7, 7), np.nan)
        belief.update(pred_h=pm[:3], pred_t=pm[3:], pred_cov=pc)
        if self.h > 0:
            self.past_states.append(self.pf.state())
        if self.log_particles:
            belief["particles"] = folded
        v_prev = self.u[0] if self.u else 0.0
        if self.drive == "wander":
            v, w = self.wander(truth)
        elif self.drive == "oracle":
            v, w = command(oracle_belief(truth), v_prev, self.cfg.hunter, self.cfg.control)
        else:
            v, w = command(belief, v_prev, self.cfg.hunter, self.cfg.control)
        self.u = (v, w)
        self.past_u.append(self.u)
        return v, w, belief
