"""Rao-Blackwellized particle filter (Murphy & Russell; FastSLAM-style factorization).

    p(X_{1:t}, alpha_t | z, u) = p(X_{1:t} | z, u) * p(alpha_t | X_{1:t}, z, u)

Each particle m carries a hunter pose X = [x, y, theta] and, conditioned on it, a Gaussian
N(mu_m, P_m) over the target state alpha = [x, y, vx, vy] tracked by a Kalman filter.
Weights live in log space.

Per beam b and particle m (expected wall range z_wall from the shared ray geometry):
  * Pose likelihood, Thrun's beam model (ch. 6):
        p(z | X) = w_hit N(z; z_wall + mu_b, sigma_eff^2) + w_short U[0, z_wall](z) + w_rand / z_max
    The "short" term explains beams blocked by the target.
  * Gate: z < z_wall - k sigma_eff marks a target hit. Its hit point, moved pi r / 4 further along
    the ray (the mean surface-to-center distance), is a measurement of the target center for the Kalman update; the
    innovation likelihood N(nu; 0, S) multiplies the weight (the Rao-Blackwellized marginal).
  * Negative information: a beam that reads past the particle's predicted target says the
    target is not in its path. With p_occ the probability (under N(mu_m, P_m)) that the target
    center lies within r of the ray before z, the weight is multiplied by 1 - p_occ and P_m is
    inflated (Wyffels & Campbell 2015). A vague belief gives p_occ ~ 0, so no lock flag is needed.
The scan log-likelihood is tempered by beta = beta0 * min(1, B_eff / N) (Pfaff et al. 2007).
"""

import numpy as np
from scipy.special import ndtr  # standard normal CDF, vectorized

from config import Config, sensor_angles, sigma_eff2
from geometry import angle_diff, ray_wall
from sim import motion_step, odom_from_cmd


class RBPF:
    def __init__(self, cfg: Config, rng):
        self.cfg, self.rng = cfg, rng
        f, L = cfg.filter, cfg.arena.L
        self.M = f.M
        self.angles = sensor_angles(cfg.sensors)
        self.sig2 = sigma_eff2(cfg.noise)
        # Variance used by the wall likelihood, floored: a very sharp likelihood starves a fixed
        # number of particles (deprivation), so the filter may assume more noise than the hyperpriors give.
        self.sig2_wall = max(self.sig2, f.sigma_floor**2)
        self.beta = f.beta0 * min(1.0, f.B_eff / len(self.angles))
        self.alpha = tuple(f.alpha_scale * a for a in cfg.hunter.alpha)
        # Global localization: no idea where we are, so poses are uniform over the free space.
        self.poses = self.uniform_poses(self.M)
        self.log_w = np.full(self.M, -np.log(self.M))
        # Target prior: anywhere in the arena (std L/sqrt(12), as for a uniform), any velocity.
        self.mu0 = np.array([L / 2, L / 2, 0.0, 0.0])
        self.P0 = np.diag([L**2 / 12, L**2 / 12, cfg.target.v_max**2 / 2, cfg.target.v_max**2 / 2])
        self.mu = np.tile(self.mu0, (self.M, 1))
        self.P = np.tile(self.P0, (self.M, 1, 1))
        self.seen = False  # the target has been detected at least once
        self.moved = True  # the first scan is always used
        self.lost = False  # set when even the best particle cannot explain the scan
        dt, q = cfg.dt, f.q_accel
        I2 = np.eye(2)
        self.F = np.block([[I2, dt * I2], [0 * I2, I2]])  # constant-velocity model
        # White-noise acceleration with spectral density q.
        self.Q = q * np.block([[dt**3 / 3 * I2, dt**2 / 2 * I2], [dt**2 / 2 * I2, dt * I2]])

    def uniform_poses(self, n):
        L, r = self.cfg.arena.L, self.cfg.arena.r
        return np.column_stack(
            [self.rng.uniform(r, L - r, n), self.rng.uniform(r, L - r, n), self.rng.uniform(-np.pi, np.pi, n)]
        )

    # ------------------------------------------------------------ predict
    def predict(self, v, w):
        """Odometry motion model for the poses, constant-velocity Kalman predict for the targets."""
        self.moved = v != 0 or w != 0
        L, r = self.cfg.arena.L, self.cfg.arena.r
        self.poses = motion_step(self.poses, odom_from_cmd(v, w, self.cfg.dt), self.alpha, L, r, rng=self.rng)
        self.mu, self.P = self.target_predict(self.mu, self.P)

    def target_predict(self, mu, P):
        """Constant-velocity Kalman predict mu' = F mu, P' = F P F^T + Q, then two physical constraints
        on the mean: the target cannot leave the arena (a mean that crosses a wall is put back on the
        boundary [r, L - r] with its velocity into that wall zeroed), and it cannot exceed its top
        speed v_max (the velocity is scaled back onto that circle)."""
        L, r = self.cfg.arena.L, self.cfg.arena.r
        mu = mu @ self.F.T
        P = self.F @ P @ self.F.T + self.Q
        speed = np.hypot(mu[:, 2], mu[:, 3])
        mu[:, 2:] *= np.minimum(1.0, self.cfg.target.v_max / np.maximum(speed, 1e-9))[:, None]
        for i in (0, 1):  # x then y
            low, high = mu[:, i] < r, mu[:, i] > L - r
            mu[:, i] = np.clip(mu[:, i], r, L - r)
            mu[low, i + 2] = np.maximum(mu[low, i + 2], 0.0)
            mu[high, i + 2] = np.minimum(mu[high, i + 2], 0.0)
        return mu, P

    # ------------------------------------------------------------ update
    def update(self, z):
        """Fold one scan into the target Kalman filters and the particle weights.

        The pose weights only change after the hunter has moved: a stationary robot sees the
        same walls through the same fixed sensor biases every step, and counting those scans as
        new evidence would collapse the particles onto a biased pose (AMCL does the same).
        The target filters update every step, because the target keeps moving.

        Recovery from a wrong lock (particle deprivation): if more than a quarter of the beams
        read beyond the best particle's walls, which no hypothesis near the truth can explain,
        a small fraction of the particles is re-drawn uniformly at every update.
        """
        f, L = self.cfg.filter, self.cfg.arena.L
        if self.moved and self.lost:
            self.inject(f.inject_frac)
        x, y, th = self.poses[:, :1], self.poses[:, 1:2], self.poses[:, 2:]
        phi = th + self.angles  # (M, N) world bearing of every beam
        z_wall = ray_wall(x, y, phi, L)
        resid = z - z_wall - self.cfg.noise.mu_b
        sd = np.sqrt(self.sig2)

        # Pose likelihood: hit / short / random beam mixture.
        w_hit = 1 - f.w_short - f.w_rand
        g = np.exp(-0.5 * resid**2 / self.sig2_wall) / np.sqrt(2 * np.pi * self.sig2_wall)
        short = np.where(z < z_wall, 1 / z_wall, 0.0)
        loglik = np.log(w_hit * g + f.w_short * short + f.w_rand / (L * np.sqrt(2))).sum(axis=1)

        hits = resid < -f.gate_k * sd  # (M, N) target hits under each particle's pose
        if f.neg_info:
            loglik += self.negative_information(x, y, phi, z, hits)
        innov = self.target_update(x, y, phi, z, hits)
        if f.target_in_weights:
            loglik += innov

        if self.moved:
            self.log_w += self.beta * loglik
            self.log_w -= np.logaddexp.reduce(self.log_w)  # normalize (log-sum-exp)
        # Detected once most of the (updated) probability mass sees a hit; early on, some
        # wrong-pose particle always "sees" one.
        self.seen = self.seen or np.exp(self.log_w) @ hits.any(axis=1) > 0.5
        if self.moved:
            self.lost = np.mean(resid[np.argmax(self.log_w)] > f.gate_k * sd) > 0.25
            if self.ess() < f.ess_frac * self.M:
                self.resample()

    def target_update(self, x, y, phi, z, hits):
        """Kalman update of each particle's target from its gated hits; returns log N(nu; 0, S) per particle.

        A hit at range z on bearing phi becomes a center measurement p = hunter + (z - mu_b + c) u,
        u = (cos phi, sin phi). A beam passing the center at offset d ~ U(-r, r) meets the surface
        sqrt(r^2 - d^2) in front of it, which averages c = pi r / 4 (variance ~ (0.22 r)^2). So the
        noise is sigma_eff^2 + (0.22 r)^2 along the ray and Var(d) = r^2 / 3 across it. A particle's hits are averaged into one
        measurement with the average noise (conservative: hits on one target are not independent).
        """
        n = hits.sum(axis=1)
        has = n > 0
        out = np.zeros(self.M)
        if not has.any():
            return out
        r, mu_b = self.cfg.arena.r, self.cfg.noise.mu_b
        c, s = np.cos(phi), np.sin(phi)
        rng_c = z - mu_b + np.pi * r / 4
        k = np.maximum(n, 1)[:, None]
        p = (
            np.column_stack([x[:, 0], y[:, 0]])
            + np.stack([(hits * rng_c * c).sum(1), (hits * rng_c * s).sum(1)], 1) / k
        )
        # R = sigma_along^2 u u^T + sigma_perp^2 n n^T, averaged over the hits.
        sa, sp = self.sig2 + (0.22 * r) ** 2, r**2 / 3
        Rxx = (hits * (sa * c**2 + sp * s**2)).sum(1) / k[:, 0]
        Ryy = (hits * (sa * s**2 + sp * c**2)).sum(1) / k[:, 0]
        Rxy = (hits * ((sa - sp) * c * s)).sum(1) / k[:, 0]
        R = np.stack([np.stack([Rxx, Rxy], -1), np.stack([Rxy, Ryy], -1)], -2)

        mu, P = self.mu[has], self.P[has]
        nu = p[has] - mu[:, :2]
        S = P[:, :2, :2] + R[has]
        S_inv = np.linalg.inv(S)
        K = P[:, :, :2] @ S_inv  # (m, 4, 2)
        self.mu[has] = mu + (K @ nu[..., None])[..., 0]
        P = P - K @ S @ K.transpose(0, 2, 1)
        self.P[has] = 0.5 * (P + P.transpose(0, 2, 1))
        maha = np.einsum("mi,mij,mj->m", nu, S_inv, nu)
        out[has] = -0.5 * maha - 0.5 * np.log(np.linalg.det(2 * np.pi * S))
        return out

    def negative_information(self, x, y, phi, z, hits):
        """Down-weight particles whose predicted target sits in the path of a beam that read past it.

        For a non-hit beam: a = distance of mu along the ray, d = perpendicular offset, with
        variances sigma_par^2 = u^T P u, sigma_perp^2 = n^T P n. Then
            p_occ = P(|d| < r) * P(0 < a < z)   (Gaussian, axes treated as independent)
        and the beam contributes log(1 - (1 - eps) p_occ). P_pos is inflated by p_occ * sigma_inf^2
        so a contradicted belief widens until it is re-acquired.
        """
        f, r = self.cfg.filter, self.cfg.arena.r
        c, s = np.cos(phi), np.sin(phi)
        gx, gy = self.mu[:, :1] - x, self.mu[:, 1:2] - y
        a = gx * c + gy * s  # along the ray
        d = c * gy - s * gx  # signed perpendicular offset
        Pxx, Pyy, Pxy = self.P[:, :1, 0], self.P[:, 1:2, 1], self.P[:, :1, 1]
        s_par = np.sqrt(c * c * Pxx + 2 * c * s * Pxy + s * s * Pyy)
        s_perp = np.sqrt(s * s * Pxx - 2 * c * s * Pxy + c * c * Pyy)
        p_perp = ndtr((r - d) / s_perp) - ndtr((-r - d) / s_perp)
        p_along = ndtr((z - a) / s_par) - ndtr(-a / s_par)
        p_occ = np.where(hits, 0.0, p_perp * p_along)
        inflate = p_occ.sum(axis=1) * f.ni_inflate**2
        self.P[:, 0, 0] += inflate
        self.P[:, 1, 1] += inflate
        if not f.ni_weights:
            return np.zeros(self.M)
        return np.log(1 - (1 - f.ni_eps) * p_occ).sum(axis=1)

    def inject(self, frac):
        """Replace a random fraction of the particles with uniform poses and a fresh target prior."""
        n = self.rng.binomial(self.M, frac)
        idx = self.rng.choice(self.M, n, replace=False)
        self.poses[idx] = self.uniform_poses(n)
        self.mu[idx], self.P[idx] = self.mu0, self.P0
        self.log_w[idx] = -np.log(self.M)
        self.log_w -= np.logaddexp.reduce(self.log_w)

    def ess(self):
        """Effective sample size 1 / sum(w^2)."""
        return 1.0 / np.exp(np.logaddexp.reduce(2 * self.log_w))

    def resample(self):
        """Systematic (low-variance) resampling, then regularization of the poses.

        Systematic: one uniform offset u, pointers (u + i)/M into the weight CDF; each copy keeps
        its target Gaussian. Regularization (Musso et al. 2001): resampling duplicates particles, so
        each pose copy is jittered by N(0, h^2 Sigma), Sigma the dominant-mode pose covariance and
        h = (4 / (M (d + 2)))^(1/(d+4)) the optimal bandwidth for d = 3. The jitter shrinks as the
        filter converges, so it cannot put a floor under the filter's confidence.
        """
        # Sigma is measured on the folded cloud; a 90-degree copy of the mode would see x and y
        # swapped, which is harmless because the position spread is close to isotropic.
        Sigma = self.belief()[1][:3, :3]
        idx = systematic_resample(np.exp(self.log_w), self.rng)
        h = (4 / (self.M * 5)) ** (1 / 7)
        chol = np.linalg.cholesky(h**2 * Sigma + np.diag(self.cfg.filter.rough) ** 2)
        self.poses = self.poses[idx] + self.rng.normal(0, 1, (self.M, 3)) @ chol.T
        self.mu, self.P = self.mu[idx], self.P[idx]
        L, r = self.cfg.arena.L, self.cfg.arena.r
        self.poses[:, :2] = np.clip(self.poses[:, :2], r, L - r)
        self.poses[:, 2] = angle_diff(self.poses[:, 2], 0.0)
        self.log_w = np.full(self.M, -np.log(self.M))

    # ------------------------------------------------------------ belief and prediction
    def state(self):
        """A copy of the particle set (for the lagged h-step predictor)."""
        return [a.copy() for a in (self.poses, self.mu, self.P, self.log_w)]

    def belief(self, state=None):
        """Dominant-mode 7D mean and covariance of (hunter pose, target state); see fold_belief."""
        poses, mu, P, log_w = state if state is not None else (self.poses, self.mu, self.P, self.log_w)
        return fold_belief(poses, mu, P, np.exp(log_w), self.cfg.arena.L)

    def propagate(self, state, controls):
        """Push a particle set through known controls with no measurements: the h-step prediction
        p(X_t, alpha_t | z_{1:t-h}, u_{1:t})."""
        poses, mu, P, log_w = state
        L, r = self.cfg.arena.L, self.cfg.arena.r
        for v, w in controls:
            poses = motion_step(poses, odom_from_cmd(v, w, self.cfg.dt), self.alpha, L, r, rng=self.rng)
            mu, P = self.target_predict(mu, P)
        return [poses, mu, P, log_w]


def fold_belief(poses, mu, P, w, L):
    """Point estimate and covariance of the dominant mode, respecting the arena's 4-fold symmetry.

    Rotating the whole scene by k*90 deg about the arena center gives identical readings, so the
    posterior has up to four mirror-image modes. Averaging across them would pull the estimate to
    the center. Instead every particle (pose and target Gaussian together) is rotated by the k that
    brings its pose closest to the best particle, stacking the symmetric modes onto one; then
        mean = sum_m w_m s_m,   cov = sum_m w_m (s_m - mean)(s_m - mean)^T + sum_m w_m blockdiag(0, P_m)
    with s_m = [pose_m, mu_m] the folded 7D particle state (headings taken relative to the best).
    Returns (mean (7,), cov (7, 7), folded poses (M, 3)).
    """
    best = np.argmax(w)
    folded, k = fold(poses, poses[best], L)
    a = k * np.pi / 2
    c, s = np.cos(a), np.sin(a)
    Rk = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)  # (M, 2, 2)
    T = np.zeros((len(w), 4, 4))
    T[:, :2, :2] = T[:, 2:, 2:] = Rk
    center = np.array([L / 2, L / 2])
    mu_f = np.concatenate(
        [
            center + ((mu[:, :2] - center)[:, None] @ Rk.transpose(0, 2, 1))[:, 0],
            (mu[:, None, 2:] @ Rk.transpose(0, 2, 1))[:, 0],
        ],
        axis=1,
    )
    P_f = T @ P @ T.transpose(0, 2, 1)

    ref_th = folded[best, 2]
    st = np.column_stack([folded[:, :2], angle_diff(folded[:, 2], ref_th), mu_f])  # heading relative to best
    mean = w @ st
    e = st - mean
    cov = (e * w[:, None]).T @ e
    cov[3:, 3:] += np.einsum("m,mij->ij", w, P_f)
    mean[2] = angle_diff(mean[2] + ref_th, 0.0)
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
    """Rotate each pose by whichever k*90 deg brings it closest to `ref` (position + heading, 1 ft ~ 1 rad).

    Returns (rotated poses, k per pose)."""
    cand = rotate90(poses[None], np.arange(4)[:, None], L)  # (4, M, 3)
    d2 = (cand[..., 0] - ref[0]) ** 2 + (cand[..., 1] - ref[1]) ** 2 + angle_diff(cand[..., 2], ref[2]) ** 2
    k = np.argmin(d2, axis=0)
    return cand[k, np.arange(len(poses))], k
