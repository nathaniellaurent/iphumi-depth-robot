"""The bridge's gravity model: the export matches our full UMI model, and the payload switch is exact.

    .venv-i2rt/bin/python -m pytest -q bridge/test_gravity_model.py
"""

import os
import sys
import threading
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gravity_model as gm  # noqa: E402
import yam_bridge_server as ys  # noqa: E402
from yam_console import kinematics_core as kc  # noqa: E402

OFF = int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
POSES = np.radians([[0, 57.3, 68.8, 0, 0, 0], [0, 30, 30, 0, 0, 0], [20, 90, 90, -30, 10, 40], [0, 0, 0, 0, 0, 0]])


@pytest.fixture(scope="module")
def lite():
    m = mujoco.MjModel.from_xml_path(str(gm.model_path(gm.DEFAULT_VARIANT)))
    m.opt.disableflags |= OFF
    return m


@pytest.fixture(scope="module")
def umi():
    arm = kc.load_arm(end_effector=gm.DEFAULT_VARIANT)
    arm.set_opening(0.0)
    return arm


def test_export_matches_the_console_model(lite, umi):
    for q in POSES:
        np.testing.assert_allclose(gm.gravity(lite, q), kc.gravity_torques(umi, q), atol=1e-6)


def test_export_is_heavier_than_i2rt_by_the_umi_parts(lite):
    from i2rt.utils.mujoco_utils import MuJoCoKDL
    from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml

    stock = MuJoCoKDL(combine_arm_and_gripper_xml(ArmType.YAM, GripperType.LINEAR_4310)).model
    extra = lite.body_mass.sum() - stock.body_mass.sum()
    assert 0.30 < extra < 0.35, extra  # fingers swapped, mount and 204 g phone added


def test_phone_off_equals_a_model_without_the_phone(lite):
    pl = gm.Payload(lite)
    pl.set(phone_on=False)
    root = ET.parse(gm.model_path(gm.DEFAULT_VARIANT)).getroot()
    phone = next(b for b in root.iter("body") if b.get("name") == gm.PHONE_BODY)
    phone.find("inertial").set("mass", "1e-12")
    ref = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    ref.opt.disableflags |= OFF
    try:
        for q in POSES:
            np.testing.assert_allclose(gm.gravity(lite, q), gm.gravity(ref, q), atol=1e-6)
    finally:
        pl.set(phone_on=True)


def test_phone_mass_scales_its_torque(lite):
    pl = gm.Payload(lite)
    q = POSES[0]
    g_on = gm.gravity(lite, q)
    pl.set(phone_on=False)
    g_off = gm.gravity(lite, q)
    pl.set(phone_on=True, phone_kg=pl.state.phone_nominal_kg * 1.5)
    g_heavy = gm.gravity(lite, q)
    pl.set(phone_kg=0)  # back to nominal
    np.testing.assert_allclose(g_heavy - g_off, 1.5 * (g_on - g_off), atol=1e-9)
    assert abs((g_on - g_off)[2]) > 0.3  # the phone is a real share of the elbow's load
    np.testing.assert_allclose(gm.gravity(lite, q), g_on, atol=1e-12)


def test_held_object_is_a_point_mass_at_the_grasp_point(lite, umi):
    pl = gm.Payload(lite)
    pl.set(object_kg=0.2)
    try:
        for q in POSES:
            np.testing.assert_allclose(gm.gravity(lite, q), kc.gravity_torques(umi, q, payload_kg=0.2), atol=1e-6)
    finally:
        pl.set(object_kg=0.0)


def test_bad_masses_are_refused(lite):
    pl = gm.Payload(lite)
    with pytest.raises(ValueError):
        pl.set(object_kg=5.0)
    with pytest.raises(ValueError):
        pl.set(phone_kg=2.0)
    pl.set(phone_kg=0)


class _FakeRobot:
    """What GravitySwitch touches on i2rt's MotorChainRobot: kdl, _state_lock, get_joint_pos."""

    def __init__(self):
        from i2rt.utils.mujoco_utils import MuJoCoKDL
        from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml

        self.kdl = MuJoCoKDL(combine_arm_and_gripper_xml(ArmType.YAM, GripperType.LINEAR_4310))
        self._state_lock = threading.Lock()

    def get_joint_pos(self):
        return np.r_[POSES[0], 0.5]


def test_gravity_switch_replaces_i2rts_model(umi):
    robot = _FakeRobot()
    stock_g = robot.kdl.compute_inverse_dynamics(POSES[0], np.zeros(6), np.zeros(6)).copy()  # a view: copy
    sw = ys.GravitySwitch(robot, gm.DEFAULT_VARIANT)
    g = robot.kdl.compute_inverse_dynamics(POSES[0], np.zeros(6), np.zeros(6)).copy()  # what i2rt's update() calls
    np.testing.assert_allclose(g, kc.gravity_torques(umi, POSES[0]), atol=1e-6)
    assert g[2] - stock_g[2] > 0.5  # the elbow now carries the UMI parts
    off = sw.set(phone_on=False)
    assert off["phone_on"] is False and isinstance(off["phone_kg"], float)
    g_off = robot.kdl.compute_inverse_dynamics(POSES[0], np.zeros(6), np.zeros(6))
    assert stock_g[2] < g_off[2] < g[2]  # mount and fingers still there, phone gone
    assert sw.describe()["variant"] == gm.DEFAULT_VARIANT


def test_executor_set_payload_never_raises():
    ex = ys.ChunkExecutor.__new__(ys.ChunkExecutor)
    ex.gravity = None
    assert "refused" in ex.set_payload(False)
    ex.gravity = ys.GravitySwitch(_FakeRobot(), gm.DEFAULT_VARIANT)
    assert "refused" in ex.set_payload(None, None, 99.0)
    assert ex.set_payload(np.array(False), None, 0.1)["payload"] == {
        **ex.gravity.payload.state.as_dict(), "phone_on": False, "object_kg": 0.1}
