"""Rao-Blackwellized particle filter (Murphy & Russell; FastSLAM-style factorization).

    p(X_{1:t}, alpha_t | z, u) = p(X_{1:t} | z, u) * p(alpha_t | X_{1:t}, z, u)

Particles carry the hunter pose X = [x, y, theta]; each particle will also carry a Gaussian
over the target state alpha = [x, y, vx, vy] (Milestone 3). Weights live in log space.

Observation model for a wall return (beam model, Thrun ch. 6):
    p(z | X) = w_hit * N(z; z_wall(X) + mu_b, sigma_eff^2) + w_rand / z_max
The scan log-likelihood is tempered by beta = beta0 * min(1, B_eff / N) (Pfaff et al. 2007).
Treating beams and time steps as independent makes the filter overconfident: each sensor's
bias is fixed for a whole match, so its error does not average out over time.
"""

import numpy as np
from config import Config, sensor_angles, sigma_eff2
from geometry import angle_diff, ray_wall
from sim import motion_step, odom_from_cmd


class RBPF:
    def __init__(self, cfg: Config, rng):
        self.cfg, self.rng = cfg, rng
        f, L, r = cfg.filter, cfg.arena.L, cfg.arena.r
        self.M = f.M
        self.angles = sensor_angles(cfg.sensors)
        self.sig2 = sigma_eff2(cfg.noise)
        self.beta = f.beta0 * min(1.0, f.B_eff / len(self.angles))
        self.alpha = tuple(f.alpha_scale * a for a in cfg.hunter.alpha)
        # Global localization: no idea where we are, so poses are uniform over the free space.
        self.poses = self.uniform_poses(self.M)
        self.log_w = np.full(self.M, -np.log(self.M))
        self.moved = True  # the first scan is always used
        self.lost = False  # set when even the best particle cannot explain the scan

    def uniform_poses(self, n):
        L, r = self.cfg.arena.L, self.cfg.arena.r
        return np.column_stack([
            self.rng.uniform(r, L - r, n),
            self.rng.uniform(r, L - r, n),
            self.rng.uniform(-np.pi, np.pi, n),
        ])

    # ------------------------------------------------------------ predict
    def predict(self, v, w):
        """Push every particle through the odometry motion model for the command just executed."""
        self.moved = v != 0 or w != 0
        odom = odom_from_cmd(v, w, self.cfg.dt)
        self.poses = motion_step(
            self.poses,
            odom,
            self.alpha,
            self.cfg.arena.L,
            self.cfg.arena.r,
            rng=self.rng,
        )

    # ------------------------------------------------------------ update
    def wall_loglik(self, z):
        """Per-particle, per-beam log p(z_b | X_m) under the wall beam model, and the residuals
        z - z_wall - mu_b; both of shape (M, N)."""
        L = self.cfg.arena.L
        x, y, th = self.poses[:, :1], self.poses[:, 1:2], self.poses[:, 2:]
        z_wall = ray_wall(x, y, th + self.angles, L)
        resid = z - z_wall - self.cfg.noise.mu_b
        g = np.exp(-0.5 * resid**2 / self.sig2) / np.sqrt(2 * np.pi * self.sig2)
        w_rand = self.cfg.filter.w_rand
        return np.log((1 - w_rand) * g + w_rand / (L * np.sqrt(2))), resid

    def update(self, z):
        """Weight particles by the tempered scan likelihood, then resample if the weights degenerate.

        The pose is only re-weighted after the hunter has moved. A stationary robot sees the
        same walls through the same fixed sensor biases every step; counting those scans as
        new evidence would collapse the particles onto a biased pose (AMCL does the same).

        Recovery from a wrong lock (particle deprivation): if the best particle explains
        fewer than half of the beams (|z - z_wall| > 3 sigma_eff), no particle is near the
        truth, so a small fraction is re-drawn uniformly at every update until one is
        (a simple form of sensor-resetting / augmented MCL, Thrun ch. 8.3).
        """
        if not self.moved:
            return
        if self.lost:
            self.inject(self.cfg.filter.inject_frac)
        ll, resid = self.wall_loglik(z)
        self.log_w += self.beta * ll.sum(axis=1)
        self.log_w -= np.logaddexp.reduce(self.log_w)  # normalize (log-sum-exp)
        best = np.argmax(self.log_w)
        explained = np.mean(np.abs(resid[best]) < 3 * np.sqrt(self.sig2))
        self.lost = explained < 0.5
        if self.ess() < self.cfg.filter.ess_frac * self.M:
            self.resample()

    def inject(self, frac):
        """Replace a random fraction of the particles with uniform random poses."""
        n = self.rng.binomial(self.M, frac)
        idx = self.rng.choice(self.M, n, replace=False)
        self.poses[idx] = self.uniform_poses(n)
        self.log_w[idx] = -np.log(self.M)
        self.log_w -= np.logaddexp.reduce(self.log_w)

    def ess(self):
        """Effective sample size 1 / sum(w^2)."""
        return 1.0 / np.exp(np.logaddexp.reduce(2 * self.log_w))

    def resample(self):
        """Systematic (low-variance) resampling, then regularization.

        Systematic: one uniform offset u, pointers (u + i)/M into the weight CDF.
        Regularization (Musso et al. 2001): resampling duplicates particles, so each copy is
        jittered by a Gaussian kernel N(0, h^2 Sigma), Sigma the dominant-mode covariance and
        h = (4 / (M (d + 2)))^(1/(d+4)) the optimal bandwidth for d = 3. The jitter shrinks as the
        filter converges, so it cannot put a floor under the filter's confidence.
        """
        # Sigma is measured on the folded cloud; a 90-degree copy of the mode would see x and y
        # swapped, which is harmless because the position spread is close to isotropic.
        _, Sigma, _ = self.fold_to_mode()
        idx = systematic_resample(np.exp(self.log_w), self.rng)
        h = (4 / (self.M * 5)) ** (1 / 7)
        chol = np.linalg.cholesky(h**2 * Sigma + np.diag(self.cfg.filter.rough) ** 2)
        self.poses = self.poses[idx] + self.rng.normal(0, 1, (self.M, 3)) @ chol.T
        L, r = self.cfg.arena.L, self.cfg.arena.r
        self.poses[:, :2] = np.clip(self.poses[:, :2], r, L - r)
        self.poses[:, 2] = angle_diff(self.poses[:, 2], 0.0)
        self.log_w = np.full(self.M, -np.log(self.M))

    # ------------------------------------------------------------ belief
    def fold_to_mode(self):
        """Point estimate and covariance of the dominant mode, respecting the arena's 4-fold symmetry.

        Rotating a pose by k*90 deg about the arena center gives identical readings, so the posterior
        has up to four mirror-image modes. Averaging across them would pull the estimate to the center.
        Instead every particle is rotated by the k that brings it closest to the best particle, which
        stacks all symmetric modes onto one, and the weighted mean and covariance are taken there.
        Returns (mean (3,), cov (3, 3), folded poses (M, 3)).
        """
        w = np.exp(self.log_w)
        folded = fold(self.poses, self.poses[np.argmax(w)], self.cfg.arena.L)
        ref_th = folded[np.argmax(w), 2]
        dth = angle_diff(
            folded[:, 2], ref_th
        )  # headings measured relative to the reference
        mean = np.array([w @ folded[:, 0], w @ folded[:, 1], ref_th + w @ dth])
        e = np.column_stack(
            [
                folded[:, 0] - mean[0],
                folded[:, 1] - mean[1],
                angle_diff(folded[:, 2], mean[2]),
            ]
        )
        cov = (e * w[:, None]).T @ e
        mean[2] = angle_diff(mean[2], 0.0)
        return mean, cov, folded


def systematic_resample(w, rng):
    """Indices drawn by systematic resampling: pointers (u + i) / M, u ~ U[0, 1), into the CDF of w."""
    M = len(w)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    return np.searchsorted(cdf, (rng.uniform() + np.arange(M)) / M)


def rotate90(poses, k, L):
    """Rotate poses (..., 3) by k * 90 deg about the arena center (L/2, L/2)."""
    c = L / 2
    a = k * np.pi / 2
    dx, dy = poses[..., 0] - c, poses[..., 1] - c
    out = np.empty(np.broadcast_shapes(poses.shape, np.shape(k) + (3,)))
    out[..., 0] = c + np.cos(a) * dx - np.sin(a) * dy
    out[..., 1] = c + np.sin(a) * dx + np.cos(a) * dy
    out[..., 2] = angle_diff(poses[..., 2] + a, 0.0)
    return out


def fold(poses, ref, L):
    """Rotate each pose by whichever k*90 deg brings it closest to `ref` (position + heading, 1 ft ~ 1 rad)."""
    cand = rotate90(poses[None], np.arange(4)[:, None], L)  # (4, M, 3)
    d2 = (
        (cand[..., 0] - ref[0]) ** 2
        + (cand[..., 1] - ref[1]) ** 2
        + angle_diff(cand[..., 2], ref[2]) ** 2
    )
    k = np.argmin(d2, axis=0)
    return cand[k, np.arange(len(poses))]
