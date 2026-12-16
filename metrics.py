"""Scoring: symmetry-aware errors, RMSE, NEES/ANEES consistency, and match outcome.

4-fold symmetry: a pose rotated by k*90 deg about the arena center gives the same readings, so
the truth (hunter and target together) is rotated by the k that best matches the estimate before
any error is computed. NEES (Chen et al. 2018): eps_k = e_k^T P_k^-1 e_k; averaged over S Monte Carlo
runs, a consistent filter's ANEES lies in the two-sided chi^2 interval chi2(nS)/S.
"""

import numpy as np
from geometry import angle_diff
from rbpf import rotate90
from scipy.stats import chi2

FT_TO_IN = 12.0


def align_mod90(est_h, true_h, true_t=None, L=12.0):
    """Rotate the truth by the k in {0,1,2,3} (per step) minimizing the hunter pose error.

    est_h, true_h: (n, 3) poses; true_t: optional (n, >=4) target rows [x, y, ..., vx, vy] rotated with
    the same k (position about the center, velocity as a vector). Returns (true_h', true_t', k).
    """
    cand = rotate90(true_h[None], np.arange(4)[:, None], L)  # (4, n, 3)
    d2 = (
        (cand[..., 0] - est_h[:, 0]) ** 2
        + (cand[..., 1] - est_h[:, 1]) ** 2
        + angle_diff(cand[..., 2], est_h[:, 2]) ** 2
    )
    k = np.argmin(d2, axis=0)
    n = np.arange(len(true_h))
    th = cand[k, n]
    if true_t is None:
        return th, None, k
    a = k * np.pi / 2
    c, s = np.cos(a), np.sin(a)
    tt = np.array(true_t, dtype=float)
    pos = rotate90(np.column_stack([tt[:, 0], tt[:, 1], np.zeros(len(tt))]), k, L)
    tt[:, 0], tt[:, 1] = pos[:, 0], pos[:, 1]
    vx, vy = tt[:, -2].copy(), tt[:, -1].copy()
    tt[:, -2], tt[:, -1] = c * vx - s * vy, s * vx + c * vy
    return th, tt, k


def hunter_error(est_h, true_h):
    """Pose error [dx, dy, dtheta] with the heading difference wrapped."""
    return np.column_stack(
        [est_h[:, :2] - true_h[:, :2], angle_diff(est_h[:, 2], true_h[:, 2])]
    )


def nees(e, P):
    """eps_k = e_k^T P_k^-1 e_k for stacked errors e (n, d) and covariances P (n, d, d)."""
    return np.einsum("ni,ni->n", e, np.linalg.solve(P, e[..., None])[..., 0])


def anees_bounds(n_x, S, conf=0.95):
    """Two-sided acceptance interval for the average NEES of S runs of an n_x-dimensional state."""
    lo = chi2.ppf((1 - conf) / 2, n_x * S) / S
    hi = chi2.ppf((1 + conf) / 2, n_x * S) / S
    return lo, hi


def rmse_in(e_xy):
    """Root mean squared position error in inches, from (n, 2) errors in feet."""
    return FT_TO_IN * np.sqrt(np.mean(np.sum(e_xy**2, axis=1)))


# Scoring window: NEES is only meaningful once global localization has settled on a mode.
BURN_IN_S = 5.0
# A run counts as converged from the step after which its aligned position error stays
# under LOCK_FT. NEES before that is masked (NaN): consistency is defined for tracking,
# and failed localizations are reported separately as a convergence rate.
LOCK_FT = 0.5


def converged_step(pos_err):
    """First step k with pos_err[j] < LOCK_FT for every j >= k (len(pos_err) if never)."""
    bad = np.nonzero(pos_err >= LOCK_FT)[0]
    return 0 if len(bad) == 0 else bad[-1] + 1


def hunter_metrics(log, L=12.0):
    """Per-step aligned hunter errors, NEES (NaN before convergence), and convergence step."""
    true_h, _, _ = align_mod90(log["est_h"], log["hunter"], L=L)
    e = hunter_error(log["est_h"], true_h)
    eps = nees(e, log["cov"][:, :3, :3])
    conv = converged_step(np.hypot(e[:, 0], e[:, 1]))
    eps[:conv] = np.nan
    return {"err": e, "nees": eps, "conv": conv}
