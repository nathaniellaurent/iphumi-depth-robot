"""decode.py: UMI action encoding, and relative grip poses -> joints with a cut-and-hold at the first failure."""

import numpy as np
import pytest

from yam_console import decode as dc
from yam_console import kinematics_core as kc
from yam_console.handheld import arm_site_pose

EE = "umi_phone_plate_20deg"


@pytest.fixture(scope="module")
def arm():
    return kc.load_arm(end_effector=EE)


def _grip_poses(arm, qs):
    out = []
    for q in qs:
        arm.set_q(q)
        out.append(arm_site_pose(arm, dc.GRIP_SITE))
    return np.array(out)


def _path(arm, H=30):
    """A smooth joint path from home: what a feasible demo looks like to the arm."""
    q0 = kc.home_q(arm)
    t = np.linspace(0, 1, H)[:, None]
    return q0 + t * np.array([0.3, -0.2, 0.25, 0.3, -0.25, 0.4])


def test_actions_round_trip():
    rng = np.random.default_rng(0)
    T = np.tile(np.eye(4), (5, 1, 1))
    for i in range(5):
        T[i, :3, :3] = kc.axis_angle_R(rng.normal(size=3), rng.uniform(0, 3))
        T[i, :3, 3] = rng.normal(size=3) * 0.1
    a = dc.encode_actions(T, np.full(5, 0.05))
    assert a.shape == (5, 10)
    T2, w = dc.decode_actions(a)
    assert np.allclose(T2, T, atol=1e-9) and np.allclose(w, 0.05)
    assert dc.decode_actions(dc.encode_actions(T))[1] is None  # no widths in, none out


def test_rot6d_cleans_up_a_noisy_output():
    R = kc.axis_angle_R(np.array([1.0, 2.0, 3.0]), 0.7)
    noisy = dc.rot6d_from_R(R) + 0.01 * np.array([1, -1, 1, 1, 1, -1])
    R2 = dc.R_from_rot6d(noisy)
    assert np.allclose(R2 @ R2.T, np.eye(3), atol=1e-9) and np.linalg.det(R2) > 0


def test_relative_to_first_starts_at_identity(arm):
    rel = dc.relative_to_first(_grip_poses(arm, _path(arm, 5)))
    assert np.allclose(rel[0], np.eye(4), atol=1e-12)


def test_round_trip_recovers_the_joint_path(arm):
    """Joints -> grip poses -> relative -> decode from the first joints gives the joints back."""
    qs = _path(arm)
    rel = dc.relative_to_first(_grip_poses(arm, qs))
    d = dc.decode(arm, np.append(qs[0], 0.7), rel)
    assert d.first_fail is None and d.ik_ok.all() and set(d.status) == {"ok"}
    assert np.abs(d.joints[:, :6] - qs).max() < 2e-3
    assert np.allclose(d.joints[:, 6], 0.7)  # no widths: the gripper holds
    assert d.pos_err.max() < dc.POS_TOL_M and d.rot_err.max() < dc.ROT_TOL_RAD
    # The requested poses are FK of the original path at the IK site.
    assert np.allclose(d.poses[:, :3, 3], [kc.fk(arm, q)[:3, 3] for q in qs], atol=1e-6)


def test_cut_and_hold_at_the_first_unreachable_step(arm):
    qs = _path(arm)
    rel = dc.relative_to_first(_grip_poses(arm, qs))
    rel[12:, :3, 3] += [0.0, 2.0, 0.0]  # two metres along the fingers: out of reach from step 12
    d = dc.decode(arm, qs[0], rel)
    assert d.first_fail == 12 and d.status[12] == "unreachable" and set(d.status[13:]) == {"held"}
    assert d.ik_ok[:12].all() and not d.ik_ok[12:].any()
    assert np.allclose(d.joints[12:], d.joints[11])  # holds the last good step
    assert d.pos_err[12] > 1.0


def test_failure_at_step_zero_holds_the_observation(arm):
    q0 = kc.home_q(arm)
    rel = np.tile(np.eye(4), (4, 1, 1))
    rel[:, :3, 3] = [0.0, 3.0, 0.0]
    d = dc.decode(arm, np.append(q0, 0.4), rel)
    assert d.first_fail == 0 and np.allclose(d.joints[:, :6], q0) and np.allclose(d.joints[:, 6], 0.4)


def test_widths_map_to_gripper_opening(arm):
    qs = _path(arm, 4)
    rel = dc.relative_to_first(_grip_poses(arm, qs))
    d = dc.decode(arm, qs[0], rel, widths=np.array([0.0, 0.048, 0.096, 0.2]), gap_range=(0.0, 0.096))
    assert np.allclose(d.joints[:, 6], [0.0, 0.5, 1.0, 1.0])
    assert np.allclose(d.actions[:, 9], [0.0, 0.048, 0.096, 0.2])


def test_gap_range_matches_the_model(arm):
    closed, opened = dc.arm_gap_range(arm)
    assert np.allclose((closed, opened), dc.ARM_GAP_RANGE, atol=1e-3)
    assert np.allclose(dc.opening_for_width([closed, opened]), [0.0, 1.0], atol=0.02)
