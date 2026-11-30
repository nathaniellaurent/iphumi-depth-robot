"""The session's link to the real arm: a fake link for the logic, then the real bridge in --sim end to end."""

import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from yam_console import kinematics_core as kc
from yam_console.arm_link import ArmLink, LinkState
from yam_console.session import Session

REPO = Path(__file__).resolve().parents[1]


class FakeLink:
    """Enough of ArmLink for the session: a connected sim arm at a fixed measured pose."""

    def __init__(self, measured):
        self.state = LinkState(connected=True, host="fake:1", info={"sim": True, "num_dofs": 7, "gripper_index": 6, "hz": 20.0},
                               joint_pos=np.asarray(measured, float), target=np.asarray(measured, float))
        self.calls = []

    def snapshot(self):
        return self.state

    def touch(self):
        pass

    def plan(self, q_goal, speed, include_gripper, gripper_speed=0.5):
        delta = np.asarray(q_goal, float) - self.state.target
        return np.vstack([self.state.target, q_goal]), 1.0, delta

    def _say(self, text, level="dim"):
        self.state.message, self.state.message_level = text, level

    def __getattr__(self, name):  # arm, disarm, hold, send, connect, set_payload...
        return lambda *a, **k: self.calls.append((name, a, k)) or True


@pytest.fixture
def fake():
    arm = kc.load_arm("yam", "linear_4310", "grasp_site", "stock")
    measured = np.r_[kc.home_q(arm) + 0.1, 0.4]
    link = FakeLink(measured)
    s = Session(end_effector="stock", link=link)
    s.tick()
    return s, link, measured


def test_connected_solid_is_measured_and_ghost_is_edited(fake):
    s, link, measured = fake
    view = s.view()
    assert view["scene"]["ghost"] is not None
    assert view["arm"]["connected"] and view["arm"]["sim"]
    rows = view["arm"]["joints"]
    assert len(rows) == 7 and rows[6]["gripper"] and rows[6]["arm"] == pytest.approx(40.0)
    assert rows[0]["arm"] == pytest.approx(np.degrees(measured[0]))
    # The edited pose differs from the measured one, so the joint error shows and is amber above 2°.
    assert rows[0]["error_big"]


def test_sync_copies_the_measured_pose(fake):
    s, link, measured = fake
    s.intent({"type": "sync"})
    s.tick()
    np.testing.assert_allclose(s.q, measured[:6], atol=1e-12)
    assert s.opening == 40
    assert not s.view()["arm"]["joints"][0]["error_big"]


def test_send_goes_through_the_link_with_speed_and_gripper(fake):
    s, link, _ = fake
    s.intent({"type": "set", "key": "speed", "value": 0.4})
    s.intent({"type": "set", "key": "send_gripper", "value": True})
    s.intent({"type": "send"})
    s.tick()
    name, args, _ = link.calls[-1]
    assert name == "send" and args[1] == pytest.approx(0.4) and args[2] is True
    np.testing.assert_allclose(args[0], s._ghost7())


def test_send_refuses_during_ik_playback(fake):
    s, link, _ = fake
    s.intent({"type": "solve"})
    s.tick()
    assert s.playing
    s.intent({"type": "send"})
    s.tick()
    assert not any(c[0] == "send" for c in link.calls)
    assert "playback" in s.view()["arm"]["message"]["text"]


def test_stop_is_immediate(fake):
    s, link, _ = fake
    s.stop()  # not queued: no tick needed
    assert link.calls[-1][0] == "disarm"


# ------------------------------------------------------------------ real bridge, --sim


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def sim_bridge():
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, str(REPO / "bridge" / "yam_bridge_server.py"), "--sim", "--port", str(port), "--log-dir", ""],
        cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 60
    link = ArmLink("127.0.0.1", port, timeout=2.0)
    while time.monotonic() < deadline:
        if link.connect().connected:
            break
        time.sleep(0.5)
    else:
        proc.kill()
        pytest.skip("the sim bridge did not come up")
    link.disconnect()
    yield port
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def _run_ticks(s: Session, stop: threading.Event):
    while not stop.is_set():
        s.tick()
        time.sleep(1 / 30)


def test_sends_settle_on_the_sim_bridge_and_stop_disarms(sim_bridge):
    """W3 acceptance: ten Sends each settle within 0.01 rad with nothing rejected; Stop disarms while the tick runs."""
    s = Session(end_effector="stock", bridge=f"127.0.0.1:{sim_bridge}")
    stop = threading.Event()
    ticker = threading.Thread(target=_run_ticks, args=(s, stop), daemon=True)
    ticker.start()
    try:
        s.intent({"type": "connect"})
        s.intent({"type": "set", "key": "speed", "value": 0.6})
        time.sleep(1.0)
        assert s.view()["arm"]["connected"], s.view()["arm"]
        s.intent({"type": "sync"})
        s.intent({"type": "arm"})
        time.sleep(0.5)
        assert s.view()["arm"]["armed"]
        rng = np.random.default_rng(3)
        home = kc.home_q(s.arm)
        for k in range(10):
            target = np.clip(home + rng.uniform(-0.3, 0.3, s.arm.n), s.arm.lower + 0.1, s.arm.upper - 0.1)
            s.intent({"type": "set_q", "deg": np.degrees(target).tolist()})
            s.intent({"type": "send"})
            time.sleep(0.3)
            msg = s.view()["arm"]["message"]
            assert msg and msg["level"] != "fault", msg
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                st = s.link.snapshot()
                if not st.moving and np.abs(st.joint_pos[:6] - target).max() < 0.01:
                    break
                time.sleep(0.1)
            else:
                pytest.fail(f"send {k} did not settle: {np.abs(s.link.snapshot().joint_pos[:6] - target).max():.4f} rad off")
        t0 = time.perf_counter()
        assert s.stop()
        stop_ms = (time.perf_counter() - t0) * 1e3
        assert not s.link.snapshot().armed and stop_ms < 250, stop_ms
    finally:
        stop.set()
        ticker.join(timeout=2)
        s.link.disconnect()


def test_stop_over_the_socket_skips_the_queue(fake):
    """{"type": "stop"} goes straight to the link from the socket handler; no tick is involved."""
    from fastapi.testclient import TestClient

    from yam_console.server import create_app

    s, link, _ = fake
    with TestClient(create_app(s)) as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()  # the first view
        ws.send_json({"type": "stop"})
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not any(c[0] == "disarm" for c in link.calls):
            time.sleep(0.01)
        assert any(c[0] == "disarm" for c in link.calls)


def test_send_includes_the_gripper_by_default():
    """Send moves the gripper with the joints unless "Send the gripper too" is turned off."""
    arm = kc.load_arm("yam", "linear_4310", "grasp_site", "stock")
    link = FakeLink(np.r_[kc.home_q(arm), 1.0])
    s = Session(end_effector="stock", link=link)
    s.intent({"type": "set_opening", "pct": 30})
    s.intent({"type": "send"})
    s.tick()
    name, args, _ = link.calls[-1]
    assert name == "send" and args[2] is True and args[0][6] == pytest.approx(0.3)
