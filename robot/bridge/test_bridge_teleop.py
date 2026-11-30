"""Teleop in the bridge: the follower under a leader arm, on the MuJoCo sim with a leader we control.

    .venv-i2rt/bin/python -m pytest bridge/test_bridge_teleop.py -q
"""

import os
import sys
import time
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import leader as ld  # noqa: E402
import yam_bridge_server as ys  # noqa: E402


class FakeLeader(ld.SimLeader):
    """A sim leader that can also go quiet (stale readings) and press its buttons."""

    def __init__(self, q0):
        super().__init__(q0)
        self.frozen_at = None
        self.buttons = [0.0, 0.0]

    def latest(self):
        r = super().latest()
        r.buttons = np.array(self.buttons, dtype=float)
        if self.frozen_at is not None:
            r.t = self.frozen_at
        return r


@pytest.fixture
def ex():
    robot = ys.make_robot(types.SimpleNamespace(can_channel="can0", arm="yam", gripper="linear_4310", sim=True))
    e = ys.ChunkExecutor(robot, 20, 1.0, 2.0, 0.3, 0.05, 1.0, 1.0, 100)
    e.sim = True
    e.leader = FakeLeader(e.target)
    e.teleop_servo_limit = np.full(e.n, 3.0 * e.servo_dt)
    e.teleop_servo_limit[e.gripper_index] = e.servo_limit[e.gripper_index]
    e.start()
    yield e
    e.stop()


def wait(seconds):
    time.sleep(seconds)


def test_refused_without_arming_or_leader(ex):
    assert "arm first" in ex.teleop(True)["refused"]
    ex.arm()
    saved, ex.leader = ex.leader, None
    assert "no leader" in ex.teleop(True)["refused"]
    ex.leader = saved


def test_engage_ramps_then_follows(ex):
    ex.arm()
    q = ex.target.copy()
    q[0] += 0.4
    ex.leader.set(q)
    res = ex.teleop(True, ramp_s=0.6)
    assert res["teleop"] and res["ramp_s"] >= 0.6
    first = ex.target.copy()
    wait(res["ramp_s"] + 0.3)
    st = ex.state()
    assert st["teleop"] and not st["engaging"]
    assert st["target"][0] == pytest.approx(q[0], abs=1e-3)
    assert abs(first[0] - (q[0] - 0.4)) < 0.05  # it started where the follower was, not at the leader
    q[1] += 0.2  # the follower now tracks the leader directly
    ex.leader.set(q)
    wait(0.3)
    assert ex.state()["target"][1] == pytest.approx(q[1], abs=1e-3)
    log = ex.get_log()
    assert log["teleop"].any()
    steps = np.diff(log["target"][:, 0])
    assert np.abs(steps).max() <= 3.0 / 20 + 1e-6  # never faster than the teleop limit per action step


def test_chunks_refused_while_teleop_and_off_holds(ex):
    ex.arm()
    ex.teleop(True, ramp_s=0.1)
    r = ex.submit_chunk(ex.state()["step"], np.tile(ex.target, (10, 1)))
    assert not r["accepted"] and r["reason"] == "teleop"
    wait(0.3)
    held = ex.target.copy()
    ex.teleop(False)
    q = held.copy()
    q[0] += 0.3
    ex.leader.set(q)
    wait(0.3)
    st = ex.state()
    assert not st["teleop"] and st["armed"] and np.allclose(st["target"], held, atol=1e-6)


def test_a_quiet_leader_stops_teleop(ex):
    ex.arm()
    ex.teleop(True, ramp_s=0.1)
    wait(0.2)
    ex.leader.frozen_at = time.monotonic()
    wait(0.3)
    st = ex.state()
    assert not st["teleop"] and st["armed"] and "stopped answering" in st["teleop_reason"]


def test_trailing_too_far_stops_teleop(ex):
    ex.arm()
    ex.teleop(True, ramp_s=0.1)
    wait(0.3)
    q = ex.target.copy()
    q[0] += 1.5  # 0.5 s away at 3 rad/s: more than 0.3 rad behind for longer than 0.2 s
    ex.leader.set(q)
    wait(0.6)
    st = ex.state()
    assert not st["teleop"] and "trailed" in st["teleop_reason"]


def test_teleop_outlives_a_silent_console(ex):
    ex.arm()
    ex.teleop(True, ramp_s=0.1)
    ex.last_contact = time.monotonic() - 10  # the console went quiet long ago
    wait(0.3)
    assert ex.state()["teleop"] and ex.armed


def press(ex, i, seconds=0.1):
    b = [0.0, 0.0]
    b[i] = 1.0
    ex.leader.buttons = b
    wait(seconds)
    ex.leader.buttons = [0.0, 0.0]
    wait(0.1)


def test_handle_buttons(ex):
    ex.arm()
    press(ex, 0)  # short press of the top button: engage, as in i2rt
    st = ex.state()
    assert st["teleop"] and st["button_presses"] == [1, 0]
    press(ex, 1)
    press(ex, 0)  # with teleop on, short presses are only counted (the console's recording controls)
    st = ex.state()
    assert st["teleop"] and st["button_presses"] == [2, 1]
    assert st["teleop_presses"] == [1, 1]  # the engaging press is not one of them
    press(ex, 1, seconds=1.0)  # holding either button disengages
    st = ex.state()
    assert not st["teleop"] and "held" in st["teleop_reason"] and st["button_holds"] == [0, 1]
    assert st["button_presses"] == [2, 1]  # a hold is not also a press


def test_log_carries_the_leader(ex):
    ex.arm()
    wait(0.2)
    log = ex.get_log()
    assert "leader" in log and log["leader"].shape == (len(log["step"]), ex.n)


def test_sim_leader_rpc(ex):
    q = ex.target.copy()
    q[2] += 0.1
    assert ex.set_sim_leader(q)["ok"]
    assert ex.state()["leader_pos"][2] == pytest.approx(q[2])
    assert ex.info()["leader"]["sim"]
