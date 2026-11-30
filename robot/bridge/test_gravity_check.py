"""gravity_check.py against a stand-in arm whose true gravity load and friction are known."""

import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import gravity_check as gc  # noqa: E402
import gravity_model as gm  # noqa: E402

VARIANT = "umi_phone_plate_20deg"
KP = np.array([80.0, 80.0, 80.0, 10.0, 10.0, 10.0])
FACTOR = np.array([1.0, 1.1, 1.1, 1.2, 1.0, 1.0])


class FakeArm:
    """A bridge whose joints rest where  kp * (target - measured) + factor * g_model = g_true  within +-friction.

    extra_kg: mass on the phone's body that the real arm has and the model does not. true_factor: the multiplier on
    the model's gravity that the real arm follows per joint (1.1 = the arm is 10% heavier than the model there).
    Runs 10 times faster than the real bridge (200 steps a second)."""

    def __init__(self, extra_kg=0.0, true_factor=None, friction=(0.0, 0.6, 2.0, 0.05, 0.0, 0.0)):
        self.hz, self.t0 = 200.0, time.monotonic()
        self.payload = {"phone_on": True, "phone_kg": 0.204, "phone_nominal_kg": 0.204, "object_kg": 0.0}
        self.extra, self.fr = extra_kg, np.array(friction)
        self.true_factor = FACTOR.copy() if true_factor is None else np.array(true_factor, float)
        self.q = np.array([0.0, 0.3, 0.3, -0.2, 0.0, 0.0, 0.75])
        self.tgt = self.q.copy()
        self.plan, self.plan_start, self.armed, self.set_calls = None, 0, False, []

    def _model(self, phone_kg):
        m = mujoco.MjModel.from_xml_path(str(gm.model_path(VARIANT)))
        m.body_mass[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, gm.PHONE_BODY)] = phone_kg
        return m

    def _step(self):
        return int((time.monotonic() - self.t0) * self.hz)

    def _update(self):
        k = self._step()
        if self.plan is not None:
            self.tgt = self.plan[int(np.clip(k - self.plan_start, 0, len(self.plan) - 1))].copy()
        g_true = self.true_factor * gc.gravity_at(self._model(0.204 + self.extra), self.tgt)
        ff = FACTOR * gc.gravity_at(self._model(self.payload["phone_kg"]), self.tgt)
        short = g_true - ff
        lo, hi = self.tgt[:6] - (short + self.fr) / KP, self.tgt[:6] - (short - self.fr) / KP
        self.q[:6] = np.clip(self.q[:6], np.minimum(lo, hi), np.maximum(lo, hi))
        self.q[6] = self.tgt[6]
        return k

    def info(self):
        return {"hz": self.hz, "sim": False, "gains": {"kp": list(KP) + [20.0], "kd": [0] * 7,
                                                       "gravity_comp_factor": list(FACTOR) + [1.0]}}

    def state(self):
        k = self._update()
        return {"step": k, "armed": self.armed, "joint_pos": self.q.copy(), "target": self.tgt.copy(),
                "payload": dict(self.payload), "robot_ok": True, "teleop": False}

    def arm(self):
        self.armed = True
        return {"step": self._step()}

    def disarm(self):
        self.armed = False
        return {}

    def submit_chunk(self, start, rows):
        self.plan, self.plan_start = np.asarray(rows, float).copy(), int(start)
        return {"accepted": True, "delay": 0}

    def set_payload(self, phone_on=None, phone_kg=None, object_kg=None):
        self.set_calls.append(phone_kg)
        self.payload["phone_kg"] = float(phone_kg)
        return {"payload": dict(self.payload)}

    def close(self):
        pass


def _run(monkeypatch, capsys, fake, *flags):
    monkeypatch.setattr(gc, "YamBridge", lambda host, port: fake)
    monkeypatch.setattr(sys, "argv", ["gravity_check.py", "--settle", "0.12", "--speed", "3", "--table-z=-0.022",
                                      "--out", str(Path(__file__).with_name("_gravity_check_test.npz")), *flags])
    orig = gc.rest_error
    monkeypatch.setattr(gc, "rest_error", lambda bridge, settle, window=0.05: orig(bridge, settle, window))
    gc.main()
    Path(__file__).with_name("_gravity_check_test.npz").unlink(missing_ok=True)
    return capsys.readouterr().out


def test_a_heavier_gripper_is_found_and_tuned_out(monkeypatch, capsys):
    """250 g more at the gripper than the model has, and friction on top: the script finds the mass, sets it in
    steps of at most 50 g, measures again until the shortfall is gone, and reports the friction it cannot remove."""
    fake = FakeArm(extra_kg=0.25)
    out = _run(monkeypatch, capsys, fake)
    assert "Result: calibrated." in out
    assert abs(fake.payload["phone_kg"] - 0.454) < 0.02
    steps = np.diff([0.204] + fake.set_calls)
    assert np.all(np.abs(steps) <= 0.0501)
    assert not fake.armed  # left disarmed
    assert "--phone-kg 0.4" in out
    fr = [float(x) for x in out.split("Friction, joints 2, 3, 4: [")[1].split("]")[0].split(",")]
    assert abs(fr[0] - 0.6) < 0.1 and abs(fr[1] - 2.0) < 0.1  # the friction that was put in comes back out


def test_measure_only_changes_nothing(monkeypatch, capsys):
    fake = FakeArm(extra_kg=0.25)
    out = _run(monkeypatch, capsys, fake, "--no-adapt")
    assert "Result: measured only." in out and fake.set_calls == [] and fake.payload["phone_kg"] == 0.204
    short3 = float(out.split("worst pose, joints 2, 3, 4: [")[1].split("]")[0].split(",")[1])
    assert 0.9 < short3 < 1.4  # 250 g at the phone is about 1.1 N m at the elbow


def test_an_arm_that_is_already_right_is_left_alone(monkeypatch, capsys):
    fake = FakeArm(extra_kg=0.0)
    out = _run(monkeypatch, capsys, fake)
    assert "Result: calibrated." in out and fake.set_calls == []


def test_a_scaling_error_on_one_joint_gives_that_joints_factor(monkeypatch, capsys):
    """The elbow alone 15% heavier than its feedforward: no single mass explains that across the joints, so the
    script reports the factor for the elbow and leaves the rest alone."""
    tf = FACTOR.copy()
    tf[2] += 0.15
    fake = FakeArm(true_factor=tf)
    out = _run(monkeypatch, capsys, fake, "--no-adapt")
    line = out.split("--gravity-factor ")[1].split()[0]
    f = [float(x) for x in line.split(",")]
    assert abs(f[2] - 1.25) < 0.02 and abs(f[1] - 1.1) < 0.03 and abs(f[3] - 1.2) < 0.03


def test_a_move_that_would_hit_the_table_is_refused(monkeypatch, capsys):
    """A table set above the fingers: the first move down is not sent, the script stops and leaves the arm disarmed."""
    fake = FakeArm()
    monkeypatch.setattr(gc, "YamBridge", lambda host, port: fake)
    monkeypatch.setattr(sys, "argv", ["gravity_check.py", "--table-z", "0.2",
                                      "--out", str(Path(__file__).with_name("_gravity_check_test.npz"))])
    gc.main()
    out = capsys.readouterr().out
    assert "Stopped:" in out and "not sent" in out and "table" in out
    assert not fake.armed and fake.set_calls == []
    assert fake.plan is None or np.allclose(fake.plan[:, 1:4], [0.3, 0.3, -0.2], atol=1e-6)  # nothing moved the arm
