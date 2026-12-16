import numpy as np
import pytest

from config import Config, Sensors, sensor_angles
from geometry import angle_diff, ray_circle, ray_point_offset, ray_wall
from sim import motion_step, odom_from_cmd, true_ranges

L = 12.0


def test_angle_diff_wraps():
    assert angle_diff(np.radians(350), np.radians(10)) == pytest.approx(np.radians(-20))
    assert angle_diff(np.radians(10), np.radians(350)) == pytest.approx(np.radians(20))
    assert -np.pi <= angle_diff(3 * np.pi, 0) < np.pi


def test_ray_wall_axis_and_diagonal():
    assert ray_wall(3.0, 4.0, 0.0, L) == pytest.approx(9.0)
    assert ray_wall(3.0, 4.0, np.pi, L) == pytest.approx(3.0)
    assert ray_wall(3.0, 4.0, np.pi / 2, L) == pytest.approx(8.0)
    assert ray_wall(3.0, 4.0, -np.pi / 2, L) == pytest.approx(4.0)
    assert ray_wall(6.0, 6.0, np.pi / 4, L) == pytest.approx(6 * np.sqrt(2))  # into the corner


def test_ray_wall_broadcasts():
    x = np.array([[1.0], [2.0]])  # 2 "particles"
    phi = np.array([0.0, np.pi])  # 2 beams
    assert ray_wall(x, 5.0, phi, L).shape == (2, 2)
    np.testing.assert_allclose(ray_wall(x, 5.0, phi, L), [[11, 1], [10, 2]])


def test_ray_circle_hit_tangent_miss_behind():
    assert ray_circle(0.0, 0.0, 0.0, 5.0, 0.0, 0.5) == pytest.approx(4.5)  # head-on hits the surface
    assert ray_circle(0.0, 0.0, 0.0, 5.0, 0.5, 0.5) == pytest.approx(5.0)  # tangent
    assert np.isinf(ray_circle(0.0, 0.0, 0.0, 5.0, 0.6, 0.5))  # miss
    assert np.isinf(ray_circle(0.0, 0.0, np.pi, 5.0, 0.0, 0.5))  # behind the ray


def test_ray_point_offset():
    along, perp = ray_point_offset(0.0, 0.0, 0.0, 3.0, -2.0)
    assert (along, perp) == pytest.approx((3.0, 2.0))


def test_true_ranges_target_occludes_wall():
    d = true_ranges(np.array([2.0, 6.0, 0.0]), np.array([6.0, 6.0]), np.array([0.0, np.pi]), L, 0.5)
    np.testing.assert_allclose(d, [3.5, 2.0])


def test_noise_free_motion_arc_and_wall_stop():
    # Quarter turn at constant (v, w) ends on the circle of radius v/w.
    pose = np.array([6.0, 6.0, 0.0])
    v, w, dt = 1.0, np.pi / 2, 0.05  # dt keeps trans above the 0.03 ft turn-in-place guard
    for _ in range(20):
        pose = motion_step(pose, odom_from_cmd(v, w, dt), None, L, 0.5)
    np.testing.assert_allclose(pose, [6 + 2 / np.pi, 6 + 2 / np.pi, np.pi / 2], atol=1e-9)
    # Driving into a wall stops at x = L - r.
    pose = motion_step(np.array([11.0, 6.0, 0.0]), (0.0, 5.0, 0.0), None, L, 0.5)
    assert pose[0] == pytest.approx(L - 0.5)


def test_sensor_formations():
    eyes = sensor_angles(Sensors(formation="front_eyes", N=6, arc_deg=90, n_eyes=2))
    np.testing.assert_allclose(np.degrees(eyes), [-45, -15, 15, 45, 135, 225])
    full = sensor_angles(Sensors(formation="360", N=4))
    np.testing.assert_allclose(np.degrees(full), [0, 90, 180, 270])
    assert len(sensor_angles(Config().sensors)) == Config().sensors.N
