"""macctl.py: finding the bridge process, reading its health, and a real start / status / stop of a sim bridge on a
spare port (no USB, no arm).

    .venv-i2rt/bin/python -m pytest bridge/test_macctl.py -q
"""

import os
import socket
import subprocess
import sys
import time
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import macctl  # noqa: E402

PS = """  101 /Applications/Claude.app/Contents/Helpers/disclaimer -- .venv-i2rt/bin/python bridge/yam_bridge_server.py --sim --port 11401
  102 .venv-i2rt/bin/python bridge/yam_bridge_server.py --sim --sim-leader --port 11401 --log-dir
  103 .venv-i2rt/bin/python bridge/yam_bridge_server.py --can-channel mac_can:follower --leader-channel mac_can:leader
  104 /bin/sh -c cd x; exec .venv-i2rt/bin/python bridge/yam_bridge_server.py --sim
  105 vim bridge/yam_bridge_server.py
  106 /Users/me/robot/.venv-i2rt/bin/python -u bridge/yam_bridge_server.py --sim --port=11402
"""


def test_finds_the_bridge_on_each_port_and_nothing_else(monkeypatch):
    monkeypatch.setattr(macctl.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=PS))
    assert [p["pid"] for p in macctl._bridge_processes(11400)] == [103]  # no --port: 11400
    assert [p["pid"] for p in macctl._bridge_processes(11401)] == [102]  # not the launcher wrapping it
    assert [p["pid"] for p in macctl._bridge_processes(11402)] == [106]


def test_health_line_is_read(tmp_path):
    log = tmp_path / "bridge-x.log"
    log.write_text("start\n2026-11-18 17:42:43,626 INFO health: idle step 179 robot ok | stalls 0 (max gap 0 ms) | "
                   "track err max 0.000 rad | motor loop 274 Hz | cpu 51% | can ERROR-ACTIVE bus_err=0 rx_err=0 "
                   "tx_err=0 drop=0/0 | missed replies none\n")
    h = macctl._last_health(log)
    assert h["loop_hz"] == 274 and h["cpu"] == 51 and h["missed"] == "none"
    assert h["can"].startswith("ERROR-ACTIVE bus_err=0") and h["line"].startswith("health: idle")


def test_stopped_bridge_lists_the_adapters_and_needs_the_follower(monkeypatch):
    monkeypatch.setattr(macctl, "_bridge_processes", lambda port=0: [])
    st = macctl.status(scan=lambda: [{"serial": "L", "role": "leader", "bus": 1, "address": 2, "name": "x"}])
    assert not st["bridge"]["running"] and st["adapters"][0]["role"] == "leader"
    assert any("follower's CAN adapter is not plugged" in p for p in st["problems"])
    assert macctl.preview(st) == ""  # Start bridge can't run without the follower
    both = [{"role": "follower"}, {"role": "leader"}]
    assert "--leader-channel mac_can:leader" in macctl.preview({"adapters": both})
    assert "--leader-channel" not in macctl.preview({"adapters": [{"role": "follower"}]})
    with pytest.raises(macctl.BridgeError, match="follower's CAN adapter"):
        macctl.start(scan=lambda: [], port=_free_port())


def test_motor_check_refuses_while_a_bridge_holds_the_adapter(monkeypatch):
    monkeypatch.setattr(macctl, "_bridge_processes", lambda port=0: [{"pid": 1, "args": "x"}])
    with pytest.raises(macctl.BridgeError, match="stop the bridge first"):
        macctl.motors()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_start_status_stop_a_sim_bridge(tmp_path, monkeypatch):
    """The real thing on a spare port: its own process, a run log, listening, robot ok, then Ctrl+C's stop."""
    monkeypatch.setattr(macctl, "LOG_DIR", tmp_path)
    monkeypatch.setattr(macctl, "LATEST_LOG", tmp_path / "bridge.log")
    port = _free_port()
    steps = []
    try:
        text = macctl.start(sim=True, port=port, progress=lambda i, d: steps.append(i))
        assert "listening" in text and steps[:3] == [0, 1, 2]
        st = macctl.status(port)
        b = st["bridge"]
        assert b["running"] and b["listening"] and b["sim"] and b["ours"] and b["robot_ok"] is True
        assert (tmp_path / "bridge.log").resolve().name.startswith("sim-")
        pgid = os.getpgid(b["pid"])
        assert pgid == b["pid"] and pgid != os.getpgid(0)  # its own session: survives the console restarting
        with pytest.raises(macctl.BridgeError, match="already running"):
            macctl.start(sim=True, port=port)
        assert "YAM bridge listening" in macctl.logs(port=port)
        # Status probes are not a client's heartbeat: armed, then left silent, it disarms however often it is probed.
        from yam_bridge_client import YamBridge

        c = YamBridge("127.0.0.1", port)
        assert "refused" not in c.arm()
        c.close()
        assert macctl.status(port)["bridge"]["armed"] is True
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.5:
            armed = macctl.status(port)["bridge"]["armed"]
            time.sleep(0.2)
        assert armed is False
    finally:
        out = macctl.stop(port)
    assert out == "bridge stopped" and not macctl._bridge_processes(port)
    assert "Robot closed" in (tmp_path / "bridge.log").read_text() or "disarmed" in (tmp_path / "bridge.log").read_text()
