"""Bridge tab (bridge_panel.py): two-click confirms, Start's progress and outcome, and the status line (macctl faked)."""

import time

from yam_console import bridge_panel
from yam_console.bridge_panel import BridgePanel, macctl


def _status(running=False, adapters=("follower", "leader"), robot_ok=True):
    if running:
        return {"port": 11400, "adapters": None, "problems": [],
                "bridge": {"running": True, "pid": 7, "listening": True, "leader": True, "robot_ok": robot_ok,
                           "fault": "" if robot_ok else "motor 3", "health": {"can": "ERROR-ACTIVE bus_err=0"}}}
    return {"port": 11400, "problems": ["bridge is not running: start"], "bridge": {"running": False},
            "adapters": [{"role": r, "serial": r, "bus": 0, "address": 1, "name": r} for r in adapters]}


def _panel(monkeypatch, st):
    monkeypatch.setattr(macctl, "status", lambda port=11400: st[0])
    started = []
    p = BridgePanel(started.append, port=11400, start_thread=False)
    p.step()
    return p, started


def test_start_needs_a_confirming_click_then_connects_the_arm_tab(monkeypatch):
    st = [_status()]
    p, started = _panel(monkeypatch, st)

    def fake_start(sim=False, progress=None, port=11400, **kw):
        progress(0, "looking")
        progress(1, "python bridge/yam_bridge_server.py --can-channel mac_can:follower")
        progress(2, "waiting")
        st[0] = _status(running=True)
        return "bridge started: YAM bridge listening"

    monkeypatch.setattr(macctl, "start", fake_start)
    p.click("Start bridge")
    assert p.state()["confirm"]["label"] == "Start bridge" and not p._queue  # first click only asks
    assert "--leader-channel mac_can:leader" in p.state()["preview_cmd"]
    p.click("Start bridge")
    p.step()
    s = p.state()
    assert started == ["127.0.0.1:11400"]
    assert s["start"]["outcome"] == "ok" and [x["state"] for x in s["start"]["steps"]] == ["done"] * 4
    assert s["status"]["bridge"]["running"] and s["confirm"] is None


def test_stop_needs_two_clicks_within_the_window(monkeypatch):
    st = [_status(running=True)]
    p, _ = _panel(monkeypatch, st)
    stopped = []
    monkeypatch.setattr(macctl, "stop", lambda port=11400: stopped.append(port) or "bridge stopped")
    p.actions = bridge_panel.actions(11400)  # rebind to the faked stop
    monkeypatch.setattr(bridge_panel, "CONFIRM_S", 0.05)
    p.click("Stop bridge")
    time.sleep(0.1)  # the window passes: the second click asks again
    p.click("Stop bridge")
    p.step()
    assert stopped == [] and p.state()["confirm"]["label"] == "Stop bridge"
    p.click("Stop bridge")
    p.step()
    assert stopped == [11400] and p.state()["output"] == "bridge stopped"


def test_a_failed_start_is_reported_and_nothing_connects(monkeypatch):
    st = [_status(adapters=("leader",))]
    p, started = _panel(monkeypatch, st)

    def fail(**kw):
        kw["progress"](0, "looking")
        raise macctl.BridgeError("the follower's CAN adapter is not plugged into this Mac")

    monkeypatch.setattr(macctl, "start", lambda **kw: fail(**kw))
    p.click("Start sim bridge")  # no confirm for the sim
    p.step()
    s = p.state()
    assert started == [] and s["start"]["outcome"] == "fail" and s["start"]["steps"][0]["state"] == "failed"
    assert "not plugged" in s["output"]


def test_status_summary():
    assert bridge_panel.status_summary(_status()) == "bridge stopped | adapters follower, leader"
    assert bridge_panel.status_summary(_status(adapters=())) == "bridge stopped | adapters NONE"
    line = bridge_panel.status_summary(_status(running=True, robot_ok=False))
    assert "follower + leader" in line and "ROBOT STOPPED (motor 3)" in line and "can ERROR-ACTIVE" in line


def test_connect_arm_tab_points_it_at_the_bridge_on_this_mac(monkeypatch):
    p, started = _panel(monkeypatch, [_status(running=True)])
    p.click("Connect Arm tab")
    p.step()
    assert started == ["127.0.0.1:11400"] and "connecting to 127.0.0.1:11400" in p.state()["output"]


def test_an_action_that_exits_is_reported_and_the_tab_stays_usable(monkeypatch):
    """A SystemExit from an action (as mac_can.find raised when an adapter was unplugged) once killed the worker
    thread: the tab sat on "Check motors..." with every button disabled and its status frozen."""
    st = [_status(adapters=())]
    p, _ = _panel(monkeypatch, st)

    def gone():
        raise SystemExit("no gs_usb adapter with serial X (follower) on this Mac")

    monkeypatch.setitem(p.actions, "Check motors", (gone, None))
    p.click("Check motors")
    p.step()
    st[0] = _status()
    p.step()
    s = p.state()
    assert s["busy"] == "" and "Check motors failed" in s["output"]
    assert {a["role"] for a in s["status"]["adapters"]} == {"follower", "leader"}


def test_motors_reports_a_missing_adapter_as_a_bridge_error(monkeypatch):
    import pytest

    monkeypatch.setattr(macctl, "_bridge_processes", lambda port: [])
    monkeypatch.setattr(macctl.mac_can, "scan", lambda: [])
    with pytest.raises(macctl.BridgeError, match="no gs_usb adapter"):
        macctl.motors("follower")
