"""Scoring: symmetry-aware errors, RMSE, NEES/ANEES consistency, and match outcome.

4-fold symmetry: a pose rotated by k*90 deg about the arena center gives the same readings, so
the truth (hunter and target together) is rotated by the k that best matches the estimate before
any error is computed. NEES (Chen et al. 2018): eps_k = e_k^T P_k^-1 e_k; averaged over S Monte Carlo
runs, a consistent filter's ANEES lies in the two-sided chi^2 interval chi2(nS)/S.
"""

import numpy as np
from scipy.stats import chi2

from geometry import angle_diff
from rbpf import rotate90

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
    return np.column_stack([est_h[:, :2] - true_h[:, :2], angle_diff(est_h[:, 2], true_h[:, 2])])


# Variance floor added to P before inverting [ft^2, rad^2] (the scale of the filter's jitter floor).
# A hunter pinned against a wall has every particle clamped to the same coordinate, so P is exactly
# singular there; any real error in that direction still scores as over-confidence.
P_FLOOR = 1e-6


def nees(e, P):
    """eps_k = e_k^T (P_k + P_FLOOR I)^-1 e_k for stacked errors e (n, d) and covariances P (n, d, d)."""
    P = P + P_FLOOR * np.eye(P.shape[-1])
    return np.einsum("ni,ni->n", e, np.linalg.solve(P, e[..., None])[..., 0])


def anees_bounds(n_x, S, conf=0.95):
    """Two-sided acceptance interval for the average NEES of S runs of an n_x-dimensional state."""
    lo = chi2.ppf((1 - conf) / 2, n_x * S) / S
    hi = chi2.ppf((1 + conf) / 2, n_x * S) / S
    return lo, hi


def rmse_in(e_xy):
    """Root mean squared position error in inches, from (n, 2) errors in feet (NaN if no steps)."""
    return FT_TO_IN * np.sqrt(np.mean(np.sum(e_xy**2, axis=1))) if len(e_xy) else np.nan


# Scoring window for open-loop tracking runs (Milestones 2-3): steady-state consistency, after global
# localization has settled. Closed-loop matches (Milestone 4) are scored from the first step, so
# the cost of becoming confident counts against the filter (and t_converge / t_track report it).
BURN_IN_S = 5.0
# A run counts as converged from the step after which its aligned position error stays
# under LOCK_FT. NEES before that is masked (NaN): consistency is defined for tracking,
# and failed localizations are reported separately as a convergence rate.
LOCK_FT = 0.5


def converged_step(pos_err):
    """First step k with pos_err[j] < LOCK_FT for every j >= k (len(pos_err) if never)."""
    bad = np.nonzero(pos_err >= LOCK_FT)[0]
    return 0 if len(bad) == 0 else bad[-1] + 1


def episode_metrics(log, L=12.0, mask_unconverged=True):
    """Per-step errors and NEES for one match, for the filtered ("filt") and h-step predicted ("pred") belief.

    Errors use the truth rotated by the k that best matches the hunter estimate (hunter and target
    rotated together). NEES on the 3D hunter pose, the 5D pose + target position, and the full 7D
    state. With mask_unconverged every NEES is NaN before the hunter converged (open-loop scoring);
    the target ones are NaN before the first target detection, and the "pred" ones until a
    prediction exists (the first h steps).
    Returns a dict of per-step arrays plus "conv" (convergence step).
    """
    out, n = {}, len(log["hunter"])
    for tag, est_h, est_t, P in [
        ("filt", log["est_h"], log["est_t"], log["cov"]),
        ("pred", log["pred_h"], log["pred_t"], log["pred_cov"]),
    ]:
        valid = ~np.isnan(est_h[:, 0])
        est_h, est_t = np.nan_to_num(est_h), np.nan_to_num(est_t)
        P = np.where(valid[:, None, None], np.nan_to_num(P), np.eye(7))
        true_h, true_t, _ = align_mod90(est_h, log["hunter"], log["target"], L=L)
        e = np.column_stack([hunter_error(est_h, true_h), est_t - true_t[:, [0, 1, 3, 4]]])
        out[f"{tag}_err"] = np.where(valid[:, None], e, np.nan)
        for d in (3, 5, 7):
            eps = nees(e[:, :d], P[:, :d, :d])
            eps[~valid] = np.nan
            out[f"{tag}_nees{d}"] = eps
    conv = converged_step(np.hypot(out["filt_err"][:, 0], out["filt_err"][:, 1]))
    first_lock = np.argmax(log["locked"]) if log["locked"].any() else n
    for key in [k for k in out if "nees" in k]:
        if mask_unconverged:
            out[key][:conv] = np.nan
        if not key.endswith("3"):
            out[key][:first_lock] = np.nan
    out["conv"], out["first_lock"] = conv, first_lock
    return out
