"""Scaling the one-step velocity in observation.state (scripts/07_eval_state_speed.py)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from iphumi_vla.geometry import pos_rotvec_to_mat, pose9_to_mat, pose10

_spec = importlib.util.spec_from_file_location(
    "eval_state_speed", Path(__file__).resolve().parents[1] / "scripts" / "07_eval_state_speed.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
scale_state_speed = _mod.scale_state_speed

IDENTITY9 = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float64)


def random_states(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(n, 10) float32 states with known translation and rotation vector."""
    rng = np.random.default_rng(seed)
    p = rng.normal(0, 0.01, (n, 3))
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    rotvec = axis * rng.uniform(0.01, 0.5, (n, 1))
    width = rng.uniform(0.0, 0.1, n)
    return pose10(pos_rotvec_to_mat(p, rotvec), width), p, rotvec


def test_factor_one_leaves_state_unchanged():
    state, _, _ = random_states(50)
    out = scale_state_speed(state, 1.0)
    assert out.dtype == state.dtype
    np.testing.assert_array_equal(out, state)


def test_factor_zero_gives_identity_pose_and_keeps_width():
    state, _, _ = random_states(50)
    out = scale_state_speed(state, 0.0)
    np.testing.assert_allclose(out[:, :9], np.broadcast_to(IDENTITY9, (50, 9)), atol=1e-7)
    np.testing.assert_array_equal(out[:, 9], state[:, 9])


def test_translation_and_angle_scale_about_the_same_axis():
    state, p, rotvec = random_states(50)
    for s in (0.7, 0.4, 0.2):
        out = scale_state_speed(state, s)
        T = pose9_to_mat(out[:, :9])
        np.testing.assert_allclose(T[:, :3, 3], s * p, atol=1e-7)
        got = Rotation.from_matrix(T[:, :3, :3]).as_rotvec()
        np.testing.assert_allclose(got, s * rotvec, atol=1e-6)  # same axis, angle times s
        np.testing.assert_array_equal(out[:, 9], state[:, 9])


def test_works_on_extra_leading_dims():
    state, _, _ = random_states(12)
    out = scale_state_speed(state.reshape(3, 4, 10), 0.4)
    np.testing.assert_array_equal(out.reshape(12, 10), scale_state_speed(state, 0.4))
