"""All simulation and model parameters in one place.

Units: feet, seconds, radians everywhere in the code. Metrics are converted
to inches only when they are reported (see metrics.py).
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Arena:
    L: float = 12.0  # side length of the square arena [ft]
    r: float = 0.5  # robot radius; both robots are 1 ft circles [ft]


@dataclass
class Robot:
    v_max: float = 5.0  # forward speed limit [ft/s]
    w_max: float = 2 * np.pi  # turn-rate limit [rad/s]
    # Odometry motion-model noise (Thrun, Probabilistic Robotics, Table 5.6):
    #   var(rot) = a1*rot^2 + a2*trans^2,  var(trans) = a3*trans^2 + a4*(rot1^2 + rot2^2)
    alpha: tuple = (0.05, 0.01, 0.05, 0.01)


@dataclass
class Sensors:
    formation: str = "360"  # "hemisphere" | "360" | "front" | "front_eyes"
    N: int = 8  # number of range sensors N_sens
    arc_deg: float = 90.0  # X: width of the front arc
    n_eyes: int = 2  # supporting eyes for "front_eyes"


@dataclass
class Noise:
    """Hyperpriors for the hidden per-sensor noise: b_i ~ N(mu_b, sigma_b^2), sigma_i ~ HalfNormal(tau)."""

    mu_b: float = 0.0
    sigma_b: float = 0.05  # [ft]
    tau: float = 0.1  # [ft]


@dataclass
class Control:
    K_pp: float = 4.0  # pure-pursuit gain on heading error [1/s]
    lam: float = 3.0  # PN navigation constant lambda (0 gives pure pursuit)
    sigma_v0: float = 1.0  # velocity std at which PN weight drops to 1/2 [ft/s]
    R_min: float = 1.0  # range floor in the LOS-rate denominator [ft]
    beta_dot_deadband: float = 0.02  # ignore |LOS rate| below this [rad/s]
    search_pos_std: float = 2.0  # search if target position std exceeds this [ft]
    # Once the target has been seen and then lost: "spin" in place as before first contact, or "chase" the
    # filter's (coasting) estimate with the same guidance law (pure pursuit as P_vel grows), spinning on arrival.
    search: str = "chase"


@dataclass
class Filter:
    M: int = 2000  # particles
    # Likelihood tempering: beta = beta0 * min(1, B_eff / N); finite B_eff is the textbook beam-count rule.
    # With the sigma floor below, no tempering (beta = 1) is the most consistent; see the changelog.
    beta0: float = 1.0
    B_eff: float = np.inf
    # Minimum beam std the wall likelihood assumes [ft] (0 = off). A likelihood sharper than this
    # starves M particles (deprivation): over-confident at high N, lost at low noise.
    sigma_floor: float = 0.15
    ess_frac: float = 0.5  # resample when ESS < ess_frac * M
    # Beam-model mixture weights: "short" (blocked by the target) and uniform "random" readings.
    w_short: float = 0.1
    w_rand: float = 0.05
    # Target hit if z < z_wall - gate_k * max(sigma_eff, sigma_floor). The true per-sensor noise is heavier-
    # tailed than N(0, sigma_eff^2): k = 3 let 17% wall readings through as "hits", k = 6 lets 0.5%.
    gate_k: float = 6.0
    q_accel: float = 2.5  # target white-noise acceleration spectral density [ft^2/s^3]
    target_in_weights: bool = True  # add the Kalman innovation likelihood to the particle weights  # target white-noise acceleration spectral density [ft^2/s^3]
    # Negative information: on/off (for the ablation), floor eps on 1 - p_occ, and the std
    # [ft] added to a contradicted target position (scaled by p_occ).
    neg_info: bool = True
    ni_weights: bool = True  # also down-weight particles (False: covariance inflation only)
    ni_eps: float = 0.05
    ni_inflate: float = 0.2
    horizon: float = 0.5  # h-step prediction horizon [s]
    # Filter motion noise = alpha_scale * true alpha.
    alpha_scale: float = 1.0
    # Fraction of particles re-drawn uniformly per update while the filter is lost.
    inject_frac: float = 0.05
    # Tiny jitter floor added after resampling [ft, ft, rad].
    rough: tuple = (1e-3, 1e-3, 1e-3)


@dataclass
class Config:
    arena: Arena = field(default_factory=Arena)
    hunter: Robot = field(default_factory=lambda: Robot(v_max=4.0, w_max=1.5 * np.pi))
    target: Robot = field(default_factory=lambda: Robot(v_max=4.0, w_max=np.pi))
    sensors: Sensors = field(default_factory=Sensors)
    noise: Noise = field(default_factory=Noise)
    control: Control = field(default_factory=Control)
    filter: Filter = field(default_factory=Filter)
    target_present: bool = True  # False: empty arena (Milestone 2), the target is never sensed or hit
    stop_on_collision: bool = True  # False lets filter tests run the full T with wander driving
    dt: float = 0.05  # 20 Hz
    T: float = 30.0  # match length [s]


def sensor_angles(s: Sensors) -> np.ndarray:
    """Sensor bearings relative to the robot heading, spread evenly over each formation's arc."""
    N, X = s.N, np.radians(s.arc_deg)
    if s.formation == "360":
        return 2 * np.pi * np.arange(N) / N
    if s.formation == "hemisphere":
        return np.linspace(-np.pi / 2, np.pi / 2, N)
    if s.formation == "front":
        return np.linspace(-X / 2, X / 2, N) if N > 1 else np.zeros(1)
    if s.formation == "front_eyes":
        n_front = N - s.n_eyes
        front = np.linspace(-X / 2, X / 2, n_front) if n_front > 1 else np.zeros(n_front)
        # Eyes split the back arc (2*pi - X) into n_eyes + 1 equal gaps, keeping them far from the front arc.
        j = np.arange(1, s.n_eyes + 1)
        eyes = X / 2 + (2 * np.pi - X) * j / (s.n_eyes + 1)
        return np.concatenate([front, eyes])
    raise ValueError(f"unknown formation {s.formation!r}")


def sigma_eff2(n: Noise) -> float:
    """Per-beam variance the filter assumes, from the hyperpriors: E[sigma_i^2] + sigma_b^2 = tau^2 + sigma_b^2."""
    return n.tau**2 + n.sigma_b**2
