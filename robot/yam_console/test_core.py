"""Checks that the readable math in kinematics_core.py matches MuJoCo and i2rt.

Run:  .venv-i2rt/bin/python -m pytest yam_console/test_core.py -q
"""

import numpy as np
import pytest

from i2rt.robots.kinematics import Kinematics
from yam_console import kinematics_core as kc


@pytest.fixture(scope="module")
def arm() -> kc.Arm:
    return kc.load_arm()


@pytest.fixture(scope="module")
def poses(arm: kc.Arm) -> list:
    rng = np.random.default_rng(0)
    return [kc.home_q(arm)] + [kc.random_q(arm, rng) for _ in range(20)]


def test_home_is_inside_limits(arm: kc.Arm) -> None:
    q = kc.home_q(arm)
    assert np.all(q > arm.lower) and np.all(q < arm.upper)


def test_fk_chain_matches_mujoco(arm: kc.Arm, poses: list) -> None:
    for q in poses:
        np.testing.assert_allclose(kc.fk(arm, q), kc.fk_mujoco(arm, q), atol=1e-9)


def test_jacobian_matches_cross_product_formula(arm: kc.Arm, poses: list) -> None:
    for q in poses:
        np.testing.assert_allclose(kc.jacobian(arm, q), kc.jacobian_by_hand(arm, q), atol=1e-9)


def test_jacobian_matches_finite_differences(arm: kc.Arm, poses: list) -> None:
    h = 1e-6
    for q in poses[:5]:
        J = kc.jacobian(arm, q)
        for i in range(arm.n):
            dq = np.zeros(arm.n)
            dq[i] = h
            dp = (kc.fk(arm, q + dq)[:3, 3] - kc.fk(arm, q - dq)[:3, 3]) / (2 * h)
            np.testing.assert_allclose(J[:3, i], dp, atol=1e-6)


def test_ik_trace_matches_i2rt(arm: kc.Arm, poses: list) -> None:
    """Same target, same start -> the same answer as the solver the robot code calls."""
    kin = Kinematics(arm.xml_path, arm.site_name)
    q0 = kc.home_q(arm)
    for q_goal in poses[1:8]:
        target = kc.fk(arm, q_goal)
        trace = kc.solve_ik_trace(arm, target, q0)
        ok, q_ref = kin.ik(target, arm.site_name, init_q=arm.full_q(q0))
        assert trace.converged == ok
        np.testing.assert_allclose(trace.q_final, q_ref[arm.qpos_adr], atol=1e-9)
        if trace.converged:
            T = kc.fk(arm, trace.q_final)
            assert np.linalg.norm(T[:3, 3] - target[:3, 3]) < 2e-4


def test_ik_step_matches_closed_form_when_limits_inactive(arm: kc.Arm) -> None:
    q0 = kc.home_q(arm)
    target = kc.fk(arm, q0)
    target[2, 3] += 0.03
    trace = kc.solve_ik_trace(arm, target, q0)
    assert trace.converged
    for step in trace.steps:
        if not step.limits_active:
            np.testing.assert_allclose(step.dq, step.dq_free, atol=1e-6)
    assert not trace.steps[0].limits_active


def test_gravity_torques_match_sum_over_links(arm: kc.Arm, poses: list) -> None:
    for q in poses:
        np.testing.assert_allclose(kc.gravity_torques(arm, q), kc.gravity_torques_by_hand(arm, q), atol=1e-9)


def test_payload_torque_is_gradient_of_its_potential_energy(arm: kc.Arm, poses: list) -> None:
    m, h = 0.5, 1e-6
    for q in poses[:5]:
        extra = kc.gravity_torques(arm, q, payload_kg=m) - kc.gravity_torques(arm, q)
        for i in range(arm.n):
            dq = np.zeros(arm.n)
            dq[i] = h
            dz = (kc.fk(arm, q + dq)[2, 3] - kc.fk(arm, q - dq)[2, 3]) / (2 * h)
            assert extra[i] == pytest.approx(m * kc.GRAVITY * dz, abs=1e-5)


def test_mass_matrix_is_symmetric_positive_definite(arm: kc.Arm, poses: list) -> None:
    for q in poses:
        M = kc.mass_matrix(arm, q)
        np.testing.assert_allclose(M, M.T, atol=1e-12)
        assert np.all(np.linalg.eigvalsh(M) > 0)


def test_smaller_step_size_reaches_the_same_pose_in_more_iterations(arm: kc.Arm) -> None:
    q0 = kc.home_q(arm)
    target = kc.fk(arm, q0)
    target[:3, 3] += [0.08, 0.12, -0.15]
    full = kc.solve_ik_trace(arm, target, q0)
    small = kc.solve_ik_trace(arm, target, q0, gain=0.2, max_iters=1000)
    assert full.converged and small.converged
    assert small.gain == 0.2 and full.gain == 1.0
    assert small.iterations > 3 * full.iterations
    # Same gripper pose, to within the solver's own stopping tolerance.
    T_full, T_small = kc.fk(arm, full.q_final), kc.fk(arm, small.q_final)
    assert np.linalg.norm(T_small[:3, 3] - T_full[:3, 3]) < 2e-4
    assert np.abs(T_small[:3, :3] - T_full[:3, :3]).max() < 2e-4
    # ...taken in smaller steps.
    biggest = lambda trace: max(np.abs(s.dq).max() for s in trace.steps)  # noqa: E731
    assert biggest(small) < 0.5 * biggest(full)


def test_ik_step_matches_closed_form_at_any_step_size(arm: kc.Arm) -> None:
    q0 = kc.home_q(arm)
    target = kc.fk(arm, q0)
    target[:3, 3] += [0.08, 0.12, -0.15]
    for gain in (1.0, 0.5, 0.2):
        trace = kc.solve_ik_trace(arm, target, q0, gain=gain, max_iters=1000)
        assert trace.converged
        free = [s for s in trace.steps if not s.limits_active]
        assert len(free) > trace.iterations // 2
        for step in free:
            np.testing.assert_allclose(step.dq, step.dq_free, atol=1e-6)
            # mu is the Levenberg-Marquardt term mink actually used: lm_damping * |gain * e|^2.
            assert step.mu == pytest.approx(gain**2 * float(step.error @ step.error))


def test_default_step_size_is_unchanged_by_the_gain_argument(arm: kc.Arm) -> None:
    q0 = kc.home_q(arm)
    target = kc.fk(arm, kc.random_q(arm, np.random.default_rng(3)))
    a = kc.solve_ik_trace(arm, target, q0)
    b = kc.solve_ik_trace(arm, target, q0, gain=1.0)
    assert a.iterations == b.iterations
    np.testing.assert_array_equal(a.q_final, b.q_final)
