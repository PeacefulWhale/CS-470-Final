"""Ray geometry shared by the simulator and the filter (one engine, so no model mismatch).

A ray starts at (x, y) and points along phi: p(t) = (x, y) + t*(cos phi, sin phi), t >= 0.
Every function broadcasts over its arguments, so the same call handles one robot
or M particles x N beams.
"""

import numpy as np


def angle_diff(a, b):
    """Wrap a - b into [-pi, pi)."""
    return (np.asarray(a) - b + np.pi) % (2 * np.pi) - np.pi


def ray_wall(x, y, phi, L, cs=None):
    """Distance from a point inside the box [0, L]^2 to the wall along phi.

    For each axis the ray leaves through the far wall (L if moving +, 0 if moving -):
    t_x = (L - x)/|cos phi| or x/|cos phi|, likewise t_y (a zero cosine gives inf). The hit is
    min(t_x, t_y). cs = (cos phi, sin phi) may be passed in if already computed.
    """
    c, s = cs if cs is not None else (np.cos(phi), np.sin(phi))
    with np.errstate(divide="ignore"):
        tx = np.where(c > 0, L - x, x) / np.abs(c)
        ty = np.where(s > 0, L - y, y) / np.abs(s)
    return np.minimum(tx, ty)


def ray_circle(x, y, phi, cx, cy, r):
    """Distance along the ray to the surface of a circle (center (cx, cy), radius r); inf on a miss.

    With f = origin - center and unit direction d, |f + t d|^2 = r^2 gives
    t^2 + 2 (f.d) t + (|f|^2 - r^2) = 0, so t = -(f.d) - sqrt((f.d)^2 - |f|^2 + r^2).
    """
    fx, fy = x - cx, y - cy
    b = fx * np.cos(phi) + fy * np.sin(phi)
    disc = b * b - (fx * fx + fy * fy - r * r)
    t = -b - np.sqrt(np.maximum(disc, 0.0))
    return np.where((disc >= 0) & (t >= 0), t, np.inf)


def ray_point_offset(x, y, phi, cx, cy):
    """Position of a point relative to a ray: (distance along the ray, perpendicular distance)."""
    gx, gy = cx - x, cy - y
    c, s = np.cos(phi), np.sin(phi)
    return gx * c + gy * s, np.abs(c * gy - s * gx)
