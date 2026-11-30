"""The bridge's RPC methods over a real portal connection, on the MuJoCo sim (portal rejects some payloads,
such as empty strings, that a direct call would accept).

    .venv-i2rt/bin/python -m pytest bridge/test_bridge_rpc.py -q
"""

import os
import sys
import time
import types

import numpy as np
import pytest
import portal

sys.path.insert(0, os.path.dirname(__file__))
import yam_bridge_server as ys  # noqa: E402
from yam_bridge_client import YamBridge  # noqa: E402

PORT = 11487


def test_rpc_round_trip_and_fault():
    robot = ys.make_robot(types.SimpleNamespace(can_channel="can0", arm="yam", gripper="linear_4310", sim=True))
    ex = ys.ChunkExecutor(robot, 50, 1.0, 2.0, 0.3, 0.05, 1.0)
    ex.sim, ex.channel = True, None
    ex.start()
    server = portal.Server(PORT, name="TestBridge")
    for name in ("info", "state", "arm", "disarm", "submit_chunk", "stats", "log"):
        server.bind(name, getattr(ex, {"stats": "get_stats", "log": "get_log"}.get(name, name)))
    server.start(block=False)
    try:
        b = YamBridge("127.0.0.1", PORT, timeout=3.0)
        info = b.info()
        assert bool(info["sim"]) and "gains" in info  # portal sends bools as numpy arrays
        st = b.state()
        assert bool(st["robot_ok"]) and not st["fault"]
        assert len(st["gravity_ff"]) == 7 and len(st["effort"]) >= 6  # the sim reports the gripper separately
        b.arm()
        res = b.submit_chunk(b.state()["step"], np.tile(st["target"], (20, 1)))
        assert res["accepted"], res
        # The motor loop dies the way i2rt's does: state reports it, arm refuses, chunks are rejected.
        robot.motor_chain = types.SimpleNamespace(running=False)
        ys._note_fault("2th motor at DMChainCanInterface failed with info [3, 'DM4340']")
        time.sleep(0.2)
        st = b.state()
        assert not bool(st["robot_ok"]) and "[3, 'DM4340']" in st["fault"]
        assert b.submit_chunk(st["step"], np.zeros((5, 7)))["reason"] == "robot_stopped"
        assert "robot stopped" in b.arm()["refused"]  # a refusal: an exception would kill the server
        b.close()
    finally:
        ex.stop()
        server.close()
        ys.FAULT.update(msg="", time=None)


def test_unreachable_host_is_a_connection_error_not_a_crash(monkeypatch):
    """No route to the VM must fail the connect (ConnectionError), not kill this process from portal's thread."""
    import errno
    import socket

    def unreachable(self, addr):
        raise OSError(errno.EHOSTUNREACH, "No route to host")

    monkeypatch.setattr(socket.socket, "connect", unreachable)
    t0 = time.monotonic()
    with pytest.raises(ConnectionError):
        YamBridge("192.0.2.2", 11499, timeout=0.5)
    assert time.monotonic() - t0 < 3


class _RecordingRobot:
    """Just enough of i2rt's robot for ChunkExecutor: it records every command and 'is' where it was sent."""

    def __init__(self):
        self.q = np.zeros(7)
        self.sent = []  # (time, pos, vel)

    def num_dofs(self):
        return 7

    def get_robot_info(self):
        return {"gripper_index": 6, "joint_limits": np.tile([-3.0, 3.0], (6, 1))}

    def get_joint_pos(self):
        return self.q.copy()

    def command_joint_state(self, cmd):
        self.sent.append((time.monotonic(), np.asarray(cmd["pos"], float).copy(), np.asarray(cmd["vel"], float).copy()))
        self.q = np.asarray(cmd["pos"], float).copy()


def test_20hz_actions_play_as_a_smooth_100hz_path():
    robot = _RecordingRobot()
    ex = ys.ChunkExecutor(robot, 20, 1.0, 2.0, 0.3, 0.05, 1.0, velocity_ff=1.0, servo_hz=100)
    assert ex.sub == 5 and ex.servo_hz == 100 and ex.info()["servo_hz"] == 100
    ex.start()
    try:
        k0 = ex.arm()["step"]
        ramp = np.zeros((12, 7))
        ramp[:, 0] = np.minimum(np.arange(12), 10) * 0.03  # 0.03 rad per 50 ms step = 0.6 rad/s, then hold
        assert ex.submit_chunk(k0, ramp)["accepted"]
        while ex.step < k0 + 13:
            time.sleep(0.01)
    finally:
        ex.stop()
    t = np.array([s[0] for s in robot.sent])
    pos = np.array([s[1][0] for s in robot.sent])
    vel = np.array([s[2][0] for s in robot.sent])
    moving = (pos > 0.005) & (pos < 0.295)
    assert moving.sum() >= 30  # ~8 steps x 5 servo ticks while it ramps
    assert np.median(np.diff(t[moving])) == pytest.approx(0.01, abs=0.003)  # commanded at 100 Hz
    # Small even increments (0.03 / 5 per tick), never a 50 ms staircase.
    assert np.diff(pos[moving]).max() < 0.03 / 5 * 2.5
    assert np.median(vel[moving]) == pytest.approx(0.6, abs=0.05)  # the segment's slope as feedforward
    assert pos[-1] == pytest.approx(0.3, abs=1e-9) and vel[-1] == 0.0  # holds the last action, still
    log = ex.get_log()
    assert len(np.unique(log["step"])) == len(log["step"])  # one log row per action step
