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

import numpy as np

from geometry import angle_diff


def command(belief, v_prev, robot, ctrl):
    """Return (v, w) for the hunter. v_prev is the hunter's last commanded forward speed."""
    x, y, th = belief["hunter"]
    tx, ty, tvx, tvy = belief["target"]
    P_pos = belief["cov"][3:5, 3:5]
    P_vel = belief["cov"][5:7, 5:7]

    # Target-acquisition fallback: spin in place (with a slow creep) until the target is found.
    if not belief["locked"] or np.sqrt(np.trace(P_pos) / 2) > ctrl.search_pos_std:
        return 0.1 * robot.v_max, robot.w_max

    dx, dy = tx - x, ty - y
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


class OracleAgent:
    """Steers with the exact ground truth (Milestone 1 and the oracle baseline)."""

    def __init__(self, cfg, rng=None):
        self.cfg, self.v = cfg, 0.0

    def act(self, z, truth):
        belief = {
            "hunter": truth["hunter"].copy(),
            "target": truth["target"][[0, 1, 3, 4]].copy(),
            "cov": np.eye(7) * 1e-9,
            "locked": True,
        }
        v, w = command(belief, self.v, self.cfg.hunter, self.cfg.control)
        self.v = v
        return v, w, belief
