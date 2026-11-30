"""bridge_health.py and its guards in the bridge: link parsing, missed replies, black boxes, safety stops."""

import json
import logging
import os
import sys
import time
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import bridge_health as bh  # noqa: E402
import yam_bridge_server as ys  # noqa: E402
from test_bridge_rpc import _RecordingRobot  # noqa: E402

# `ip -details -statistics -json link show can0` from the VM, trimmed.
IP_JSON = json.loads("""[{"ifname":"can0","flags":["NOARP","UP","LOWER_UP","ECHO"],"operstate":"UP",
 "linkinfo":{"info_kind":"can","info_data":{"state":"ERROR-ACTIVE","restart_ms":0},
 "info_xstats":{"restarts":0,"bus_error":3,"arbitration_lost":0,"error_warning":0,"error_passive":0,"bus_off":0}},
 "stats64":{"rx":{"bytes":7526704,"packets":940838,"errors":1,"dropped":2},
 "tx":{"bytes":7526840,"packets":940855,"errors":4,"dropped":5}}}]""")


def _link(state="ERROR-ACTIVE", up=True, exists=True):
    d = bh.parse_ip_link(IP_JSON[0])
    d.update(state=state, up=up, exists=exists)
    return d


def test_parse_ip_link_and_problems():
    d = bh.parse_ip_link(IP_JSON[0])
    assert d["up"] and d["state"] == "ERROR-ACTIVE" and d["bus_error"] == 3
    assert (d["rx_errors"], d["tx_errors"], d["rx_dropped"], d["tx_dropped"]) == (1, 4, 2, 5)
    assert bh.link_problem(d, "can0") is None
    assert "gone" in bh.link_problem({"exists": False}, "can0")
    assert "down" in bh.link_problem(_link(up=False), "can0")
    assert "ERROR-PASSIVE" in bh.link_problem(_link("ERROR-PASSIVE"), "can0")
    assert "BUS-OFF" in bh.link_problem(_link("BUS-OFF"), "can0")
    assert bh.link_problem(_link("ERROR-WARNING"), "can0") is None  # a warning, not a stop
    assert bh.link_problem({"exists": None, "error": "no ip"}, "can0") is None  # unknown is not a problem


def test_missed_replies_are_counted_from_i2rts_warnings():
    missed = bh.MissedReplies()
    log = logging.getLogger("test-missed")
    log.addHandler(missed)
    try:
        for m in (6, 6, 3):  # i2rt's exact wording, colour codes and all
            log.warning(f"\033[91mFailed to receive message, yam_real motor id {m} motor timeout. "
                        "Check if the motor is powered on or if the motor ID exists.\033[0m")
        log.warning("something else entirely")
    finally:
        log.removeHandler(missed)
    assert missed.total == {6: 2, 3: 1}
    assert missed.in_last(1.0) == {6: 2, 3: 1}
    assert missed.in_last(1.0, now=time.monotonic() + 5) == {}
    assert bh.format_counts(missed.take()) == "m3x1 m6x2" and not missed.take()


@pytest.fixture
def ex(tmp_path):
    e = ys.ChunkExecutor(_RecordingRobot(), 20, 1.0, 2.0, 0.3, 0.05, 1.0, servo_hz=100)
    e.log_dir, e.run = tmp_path, "bridge-test"
    e.start()
    yield e
    e.stop()


def test_bad_link_refuses_arm_and_disarms_an_armed_bridge(ex, tmp_path):
    links = iter([_link(), _link("ERROR-PASSIVE")])
    mon = bh.HealthMonitor(ex, "can0", bh.MissedReplies(), read_link=lambda ch: next(links))
    mon.check()
    assert "step" in ex.arm() and ex.armed
    time.sleep(0.2)  # some servo ticks for the black box
    mon.check()  # the link goes ERROR-PASSIVE while armed
    assert not ex.armed and "ERROR-PASSIVE" in ex.trips[-1][1]
    assert "CAN link not usable" in ex.arm()["refused"] and not ex.armed
    (box,) = tmp_path.glob("bridge-test-blackbox-01-can-link-*.npz")
    data = np.load(box)
    assert data["commanded"].shape[1] == 7 and len(data["t"]) >= 10 and data["armed"].any()
    assert "ERROR-PASSIVE" in json.loads(str(data["meta"]))["reason"]


def test_a_burst_of_missed_replies_disarms(ex):
    missed = bh.MissedReplies()
    mon = bh.HealthMonitor(ex, None, missed, miss_trip=5)
    ex.arm()
    for _ in range(4):
        missed.note(6)
    mon.check()
    assert ex.armed  # 4 in a second: not yet
    missed.note(3)
    mon.check()
    assert not ex.armed and "m3x1 m6x4" in ex.trips[-1][1]


def test_motor_loop_death_saves_the_black_box(ex, tmp_path):
    ex.arm()
    time.sleep(0.2)
    ex.robot.motor_chain = types.SimpleNamespace(running=False)
    time.sleep(0.2)
    try:
        assert not ex.armed
        (box,) = tmp_path.glob("bridge-test-blackbox-*-motor-loop-died.npz")
        assert len(np.load(box)["t"]) >= 10
    finally:
        ys.FAULT.update(msg="", time=None)


def test_stalls_are_counted_and_the_health_line_reports_them(ex, caplog):
    ex.stop()  # drive _note_gap by hand
    ex._last_tick_t = None
    for t in (100.0, 100.01, 100.2, 100.21):  # one 190 ms gap
        ex._note_gap(t)
    assert ex.stats["stalls"] == 1 and ex.stats["max_gap_ms"] == pytest.approx(190, abs=1)
    missed = bh.MissedReplies()
    missed.note(2)
    mon = bh.HealthMonitor(ex, None, missed, report_every=0.0)
    with caplog.at_level(logging.INFO):
        mon.check()
    line = [r for r in caplog.records if r.getMessage().startswith("health:")][-1]
    assert "stalls 1 (max gap 190 ms)" in line.getMessage() and "m2x1" in line.getMessage()
    assert line.levelno == logging.WARNING  # missed replies make it a warning


def test_motor_summary_reads_i2rt_feedback():
    states = [types.SimpleNamespace(id=i + 1, voltage=24.0 - 0.1 * i, temp_mos=30 + i, temp_rotor=28,
                                    error_code="0x1") for i in range(7)]
    states[5].error_code = "0xd"
    robot = types.SimpleNamespace(motor_chain=types.SimpleNamespace(state=states))
    s = bh.motor_summary(robot)
    assert "V 23.4-24.0" in s and "T max 36C (m7)" in s and "m6=0xd" in s
