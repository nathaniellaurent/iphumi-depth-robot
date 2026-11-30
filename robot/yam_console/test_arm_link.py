"""The Send trajectory: starts and ends where it should, and never outruns the requested speed."""

import numpy as np

from yam_console.arm_link import MIN_MOVE_S, min_jerk, move_duration


def test_min_jerk_endpoints_and_monotone():
    q0, q1 = np.array([0.0, 1.0, -0.5]), np.array([1.0, 1.0, 0.5])
    traj = min_jerk(q0, q1, 51)
    assert np.allclose(traj[0], q0) and np.allclose(traj[-1], q1)
    assert np.all(np.diff(traj[:, 0]) >= 0) and np.all(np.diff(traj[:, 2]) >= 0)
    assert np.allclose(traj[:, 1], 1.0)  # a joint that does not move stays put


def test_peak_speed_matches_request():
    hz, speed = 50.0, 0.25
    q0, q1 = np.zeros(2), np.array([1.2, -0.3])
    T = move_duration(q1 - q0, np.full(2, speed))
    traj = min_jerk(q0, q1, int(np.ceil(T * hz)) + 1)
    peak = np.abs(np.diff(traj, axis=0)).max() * hz
    assert peak <= speed * 1.01


def test_tiny_moves_take_the_minimum_time():
    assert move_duration(np.array([1e-4, 0.0]), np.full(2, 0.5)) == MIN_MOVE_S
