"""Checks on the handheld FastUMI model and on how its tool points line up with the arm's.

Run:  .venv-i2rt/bin/python -m pytest yam_console -q
"""

import numpy as np
import pytest

from yam_console import handheld as hh
from yam_console import kinematics_core as kc


@pytest.fixture(scope="module", params=sorted(hh.HANDHELD_FOR))
def pair(request: pytest.FixtureRequest) -> tuple:
    return kc.load_arm(end_effector=request.param), hh.load(hh.HANDHELD_FOR[request.param])


def test_handheld_fingers_open_and_close() -> None:
    model = hh.load("fastumi_iphone_fixed_20deg.urdf")
    opened = hh.handheld_tool_points(model, 0.0)
    closed = hh.handheld_tool_points(model, hh.MAX_CLOSING)
    assert opened.finger_gap == pytest.approx(0.080, abs=1e-5)  # the CAD state: faces 80 mm apart
    assert closed.finger_gap == pytest.approx(0.0, abs=1e-5)  # faces touching
    np.testing.assert_allclose(opened.fingertip, closed.fingertip, atol=1e-9)  # the tool point does not move
    assert opened.camera_pitch_down_deg == pytest.approx(20.0, abs=1e-6)


def test_handheld_mechanism_follows_the_fingers() -> None:
    model = hh.load("fastumi_iphone_fixed_20deg.urdf")
    opened, closed = model.link_poses(0.0), model.link_poses(hh.MAX_CLOSING)
    # Fingers move 40 mm each, in opposite directions.
    left = closed["finger_holder_left"][:3, 3] - opened["finger_holder_left"][:3, 3]
    right = closed["finger_holder_right"][:3, 3] - opened["finger_holder_right"][:3, 3]
    np.testing.assert_allclose(left, [0.040, 0, 0], atol=1e-9)
    np.testing.assert_allclose(right, [-0.040, 0, 0], atol=1e-9)
    # The trigger is pulled back, and nothing that should stay put moves.
    assert closed["trigger"][1, 3] - opened["trigger"][1, 3] < -0.02
    for fixed in ("top_cover", "iphone", "grip_frame", "iphone_main_camera"):
        np.testing.assert_allclose(closed[fixed], opened[fixed], atol=1e-12)


def test_closing_for_gap_inverts_the_gap() -> None:
    model = hh.load("fastumi_iphone_fixed_20deg.urdf")
    for gap in (0.0, 0.025, 0.05, 0.08):
        assert hh.handheld_tool_points(model, hh.closing_for_gap(model, gap)).finger_gap == pytest.approx(gap, abs=1e-6)
    assert hh.closing_for_gap(model, 0.094) == 0.0  # wider than the handheld opens: stay fully open


def test_camera_sits_in_the_same_place_on_the_arm_and_the_handheld(pair: tuple) -> None:
    """The check that matters for transfer: camera pose relative to the fingers' grip frame."""
    arm, model = pair
    rng = np.random.default_rng(0)
    for _ in range(3):  # the comparison is in the grip frame, so the arm pose must not matter
        on_arm = hh.arm_tool_points(arm, kc.random_q(arm, rng))
        on_hand = hh.handheld_tool_points(model, 0.0)
        np.testing.assert_allclose(on_arm.camera, on_hand.camera, atol=1e-7)
        np.testing.assert_allclose(on_arm.camera_R, on_hand.camera_R, atol=1e-7)


def test_fingertips_differ_only_by_i2rts_known_offset(pair: tuple) -> None:
    """Centred to within microns; short along the fingers by the gap between i2rt's MJCF and URDF."""
    arm, model = pair
    diff = hh.arm_tool_points(arm, kc.home_q(arm)).fingertip - hh.handheld_tool_points(model, 0.0).fingertip
    assert abs(diff[0]) < 1e-5 and abs(diff[2]) < 1e-5
    assert diff[1] == pytest.approx(-0.00212, abs=5e-5)


def test_arm_without_a_phone_has_nothing_to_compare() -> None:
    for key in ("stock", "umi"):
        arm = kc.load_arm(end_effector=key)
        assert hh.arm_tool_points(arm, kc.home_q(arm)) is None


def test_overlay_puts_the_handheld_camera_on_the_arm_camera(pair: tuple) -> None:
    arm, model = pair
    q = kc.home_q(arm)
    arm.set_q(q)
    T_grip = hh.arm_site_pose(arm, "grip_frame")
    poses = model.link_poses(0.0)
    T_world_base = T_grip @ np.linalg.inv(poses["grip_frame"])
    np.testing.assert_allclose(
        T_world_base @ poses["iphone_main_camera"], hh.arm_site_pose(arm, "iphone_main_camera"), atol=1e-7
    )
    # And the phone body itself lands on the arm's phone, vertex for vertex.
    import mujoco

    part = next(p for p in model.parts if p.name == "iphone_body")
    T = hh.part_poses(model, 0.0, T_grip)[model.parts.index(part)]
    world = np.einsum("ij,kj->ki", T[:3, :3], part.vertices) + T[:3, 3]
    g = mujoco.mj_name2id(arm.model, mujoco.mjtObj.mjOBJ_GEOM, "iphone_body")
    mesh = arm.model.geom_dataid[g]
    verts = arm.model.mesh_vert[arm.model.mesh_vertadr[mesh] : arm.model.mesh_vertadr[mesh] + arm.model.mesh_vertnum[mesh]]
    on_arm = np.einsum("ij,kj->ki", arm.data.geom_xmat[g].reshape(3, 3), verts.astype(float)) + arm.data.geom_xpos[g]
    np.testing.assert_allclose(world.min(axis=0), on_arm.min(axis=0), atol=1e-5)
    np.testing.assert_allclose(world.max(axis=0), on_arm.max(axis=0), atol=1e-5)
