"""The Arm tab's gravity calibration (gravity_calibration.py) against bridge/test_gravity_check.py's stand-in arm, through
a real ArmLink; saving, applying and marking calibrations; the Bridge tab's start arguments. No bridge process runs."""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

from yam_console import arm_link
from yam_console import gravity_calibration as gcal
from yam_console import kinematics_core as kc
from yam_console.arm_link import ArmLink

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bridge"))
import gravity_calibrations as store  # noqa: E402
import gravity_check as gc  # noqa: E402
import macctl  # noqa: E402
import test_gravity_check as tgc  # noqa: E402
import yam_bridge_client  # noqa: E402

_ARMS = {}


def _loader(variant):
    if variant not in _ARMS:
        _ARMS[variant] = kc.load_arm(end_effector=variant)
    return _ARMS[variant]


class Fake(tgc.FakeArm):
    """The stand-in arm with what ArmLink reads too: plan bounds, teleop, and arm() returning its target."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.teleop, self.submits = False, []

    def info(self):
        return {**super().info(), "num_dofs": 7, "gripper_index": 6}

    def state(self):
        st = super().state()
        end = None if self.plan is None else self.plan_start + len(self.plan)
        return {**st, "plan_start": self.plan_start, "plan_end": end, "teleop": self.teleop}

    def arm(self):
        super().arm()
        return {"step": self._step(), "target": self.tgt.copy()}

    def disarm(self):
        self.armed, self.plan = False, None
        return {"step": self._step()}

    def submit_chunk(self, start, rows):
        if not self.armed:
            return {"accepted": False, "reason": "not_armed"}
        self.submits.append(int(start))
        return super().submit_chunk(start, rows)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """(job, link, fake): a connected ArmLink on a fake bridge, the job at the test speeds, prefs filled in."""
    monkeypatch.setattr(gcal, "SPEED", 3.0)
    monkeypatch.setattr(gcal, "SETTLE_S", 0.12)
    orig = gc.rest_error
    monkeypatch.setattr(gc, "rest_error", lambda bridge, settle, window=0.05: orig(bridge, settle, window))
    fakes = []

    def make(**kw):
        fake = Fake(**kw)
        fakes.append(fake)
        monkeypatch.setattr(yam_bridge_client, "YamBridge", lambda host, port, timeout=1.0: fake)
        link = ArmLink("fake", 1)
        assert link.connect().connected
        job = gcal.GravityCalibration(link, end_effector=lambda: tgc.VARIANT, loader=_loader, folder=tmp_path)
        store.set_pref("table_z", -0.022, tmp_path)
        store.set_pref("label", "test phone", tmp_path)
        links.append(link)
        return job, link, fake

    links = []
    yield make
    for link in links:
        link.disconnect()


def _wait(job, timeout=120.0):
    t0 = time.monotonic()
    while job.busy and time.monotonic() - t0 < timeout:
        time.sleep(0.05)
    assert not job.busy, "the job did not finish"


def _wait_for(cond, timeout=30.0):
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < timeout:
        time.sleep(0.01)
    assert cond()


def test_a_mass_error_is_adapted_and_ends_calibrated(rig, tmp_path):
    job, link, fake = rig(extra_kg=0.25)
    assert link.arm()
    assert job.start("calibrate")
    _wait(job)
    assert job.status == "done" and job.result["verdict"] == "calibrated", job.message
    assert abs(fake.payload["phone_kg"] - 0.454) < 0.02
    assert np.all(np.abs(np.diff([0.204] + fake.set_calls)) <= 0.0501)
    assert fake.armed  # it never disarms an arm you armed
    assert "Result: calibrated." in job.log
    assert any(line.startswith("  Friction, joints 2, 3, 4:") for line in job.log)
    assert len(job.passes) >= 2 and job.passes[0]["next_kg"] is not None and len(job.passes[0]["shortfall"]) == 4
    saved = store.all_saved(tmp_path)
    assert len(saved) == 1 and saved[0]["label"] == "test phone" and saved[0]["verdict"] == "calibrated"
    rec = saved[0]
    assert abs(rec["phone_kg"] - fake.payload["phone_kg"]) < 1e-3 and rec["table_z"] == -0.022
    assert rec["gravity_factor"] == list(tgc.FACTOR) and rec["end_effector"] == tgc.VARIANT
    assert len(rec["sag_rad"]) == 3 and abs(rec["friction_nm"][1] - 2.0) < 0.1 and rec["date"]


def test_measure_only_never_calls_set_payload(rig, tmp_path):
    job, link, fake = rig(extra_kg=0.25)
    link.arm()
    assert job.start("measure")
    _wait(job)
    assert job.result["verdict"] == "measured only" and fake.set_calls == [] and fake.payload["phone_kg"] == 0.204
    assert store.all_saved(tmp_path)[0]["kind"] == "measure"


def test_stop_mid_pass_leaves_the_arm_holding_and_changes_nothing_more(rig, tmp_path):
    job, link, fake = rig(extra_kg=0.25)
    link.arm()
    job.start("calibrate")
    _wait_for(lambda: job.pose is not None and job.pose["pose"] == "raised")
    job.stop()
    assert not fake.armed and fake.plan is None  # disarmed at once: the bridge holds its target where it is
    _wait(job)
    held, submits, sets = fake.tgt.copy(), list(fake.submits), list(fake.set_calls)
    time.sleep(1.0)
    assert fake.submits == submits and fake.set_calls == sets == [] and np.allclose(fake.tgt, held)
    assert job.status == "stopped" and "you pressed Stop" in job.message
    assert store.all_saved(tmp_path) == []


def test_a_disarm_by_something_else_ends_it_with_a_clear_message(rig):
    job, link, fake = rig(extra_kg=0.25)
    link.arm()
    job.start("calibrate")
    _wait_for(lambda: job.pose is not None)
    fake.disarm()  # the bridge's own guard, the idle guard or the status bar's Stop
    _wait(job)
    assert job.status == "stopped" and job.level == "fault"
    assert "disarmed by something else" in job.message


@pytest.mark.parametrize("case", ["disarmed", "teleop", "moving", "rerun", "no table", "no label"])
def test_it_refuses_to_start(rig, tmp_path, case):
    job, link, fake = rig()
    if case != "disarmed":
        link.arm()
    if case == "teleop":
        fake.teleop = True
    if case == "moving":  # a Send still playing
        assert link.send(np.r_[tgc.FakeArm().q[:6] + [0, 0.4, 0, 0, 0, 0], 0.75], speed=0.05)
    if case == "rerun":
        job.rerun = type("R", (), {"status": "playing"})()
    if case == "no table":
        store.set_pref("table_z", None, tmp_path)
    if case == "no label":
        store.set_pref("label", "", tmp_path)
    time.sleep(0.2)  # a poll or two
    n = len(fake.submits)
    assert not job.start("calibrate")
    expected = {"disarmed": "not armed", "teleop": "teleop", "moving": "still moving", "rerun": "re-run",
                "no table": "table height", "no label": "label"}[case]
    assert expected in job.message and job.level == "warn"
    assert len(fake.submits) == n and not job.busy


def test_the_session_refuses_other_motions_while_it_runs(rig, tmp_path, monkeypatch):
    from yam_console.session import Session

    job, link, fake = rig(extra_kg=0.25)
    monkeypatch.setattr(store, "DIR", tmp_path)
    s = Session(end_effector="stock", link=link)
    s.gravcal = job
    link.arm()
    job.start("measure")
    _wait_for(lambda: job.pose is not None)
    n = len(fake.submits)
    for intent in ({"type": "send"}, {"type": "hold"}, {"type": "teleop", "on": True},
                   {"type": "set", "key": "phone_on", "value": False}):
        s.intent(intent)
        s.tick()
        assert "Stop it first" in link.snapshot().message
    assert s.view()["gravcal"]["busy"] and fake.payload["phone_on"]
    job.stop()
    _wait(job)
    assert len(fake.submits) <= n + 1  # only the job's own next move, if it was already on its way


def test_the_idle_guard_spares_a_running_calibration_and_disarms_after(rig, monkeypatch):
    """The guard's clock restarts at each of the calibration's moves, as at each Send, and runs again once it ends."""
    monkeypatch.setattr(arm_link, "IDLE_DISARM_S", 1.0)
    job, link, fake = rig(extra_kg=0.25)
    link.arm()
    t0 = time.monotonic()
    job.start("calibrate")
    _wait(job)
    assert time.monotonic() - t0 > 3.0  # much longer than the guard's time
    assert job.status == "done" and fake.armed
    _wait_for(lambda: not fake.armed, timeout=5.0)
    assert "idle" in link.snapshot().message


def test_apply_steps_by_at_most_50_g_and_tells_about_other_factors(rig, tmp_path):
    job, link, fake = rig()
    name = store.save({"label": "heavy case", "end_effector": tgc.VARIANT, "phone_on": True, "phone_kg": 0.409,
                       "gravity_factor": [1.0, 1.1, 1.1, 1.03, 1.0, 1.0], "table_z": -0.022}, tmp_path)
    assert job.apply(name)
    _wait(job)
    assert fake.payload["phone_kg"] == pytest.approx(0.409)
    assert np.all(np.abs(np.diff([0.204] + fake.set_calls)) <= 0.0501) and len(fake.set_calls) == 5
    assert job.status == "done" and job.level == "warn" and "differ" in job.message
    view = job.view(link.snapshot())
    assert view["saved"][0]["factors_differ"] and view["wrist_default"]  # FakeArm's wrist factor is i2rt's 1.2


def test_apply_works_only_while_connected(rig, tmp_path):
    job, link, fake = rig()
    name = store.save({"label": "x", "phone_on": True, "phone_kg": 0.3, "gravity_factor": list(tgc.FACTOR)}, tmp_path)
    link.disconnect()
    assert not job.apply(name) and "not connected" in job.message and fake.set_calls == []


# ------------------------------------------------------------------ the store and the Bridge tab's Start


def test_saving_listing_and_marking_current(tmp_path):
    assert store.start_plan(tmp_path)["args"] == []  # none saved: the bridge starts as it does today
    a = store.save({"label": "iPhone 13 Pro", "phone_on": True, "phone_kg": 0.409, "gravity_factor": [1.0, 1.1, 1.1, 1.03, 1.0, 1.0],
                    "suggested_gravity_factor": [1.0, 1.12, 1.1, 1.0, 1.0, 1.0]}, tmp_path)
    time.sleep(1.1)  # file names carry the second
    b = store.save({"label": "no phone", "phone_on": False, "phone_kg": 0.204, "gravity_factor": [1.0] * 6}, tmp_path)
    assert [c["file"] for c in store.all_saved(tmp_path)] == [b, a]
    assert store.start_plan(tmp_path)["args"] == []  # saved, but none marked
    store.mark_current(a, tmp_path)
    plan = store.start_plan(tmp_path)
    assert plan["args"] == ["--phone-kg", "0.409", "--gravity-factor", "1,1.1,1.1,1.03,1,1"] and plan["label"] == "iPhone 13 Pro"
    store.save_start_factors([1.0, 1.12, 1.1, 1.0, 1.0, 1.0], a, tmp_path)
    assert store.start_plan(tmp_path)["args"][-1] == "1,1.12,1.1,1,1,1"
    store.mark_current(a, tmp_path)  # marking again goes back to the calibration's own factors
    assert store.start_plan(tmp_path)["args"][-1] == "1,1.1,1.1,1.03,1,1"
    (tmp_path / a).unlink()
    assert store.start_plan(tmp_path)["problem"] and store.start_plan(tmp_path)["args"] == []


def test_the_bridge_tabs_start_passes_the_current_calibration(tmp_path, monkeypatch):
    """macctl.start on the arm (faked: no process, no USB, nothing on any port) and its preview."""
    monkeypatch.setattr(store, "DIR", tmp_path / "calibration")
    monkeypatch.setattr(macctl, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(macctl, "LATEST_LOG", tmp_path / "logs" / "bridge.log")
    monkeypatch.setattr(macctl, "_bridge_processes", lambda port=0: [])
    monkeypatch.setattr(macctl, "_listening", lambda port=0: False)
    launched = []

    class Proc:
        pid, returncode = 1, None

        def __init__(self, cmd, stdout=None, **kw):
            launched.append(cmd)
            stdout.write(b"YAM bridge listening on 0\n")
            stdout.flush()

        def poll(self):
            return None

    monkeypatch.setattr(macctl.subprocess, "Popen", Proc)
    scan = lambda: [{"role": "follower"}]  # noqa: E731

    macctl.start(port=1, scan=scan)
    assert "--phone-kg" not in launched[-1] and "--gravity-factor" not in launched[-1]  # none saved: as today
    name = store.save({"label": "iPhone 13 Pro", "phone_on": True, "phone_kg": 0.409,
                       "gravity_factor": [1.0, 1.1, 1.1, 1.03, 1.0, 1.0]})
    store.mark_current(name)
    macctl.start(port=1, scan=scan)
    cmd = launched[-1]
    assert cmd[cmd.index("--phone-kg") + 1] == "0.409"
    assert cmd[cmd.index("--gravity-factor") + 1] == "1,1.1,1.1,1.03,1,1"
    assert "--phone-kg 0.409 --gravity-factor 1,1.1,1.1,1.03,1,1" in macctl.preview({"adapters": [{"role": "follower"}]})
    macctl.start(sim=True, port=1)
    assert "--phone-kg" not in launched[-1]  # the sim bridge is not given the arm's calibration
