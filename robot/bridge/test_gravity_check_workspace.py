"""gravity_check_workspace.py: its safety checks on poses and moves, and its fit on a stand-in arm with known errors."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import gravity_check as gc  # noqa: E402
import gravity_check_workspace as gw  # noqa: E402
from test_gravity_check import FACTOR, KP, FakeArm  # noqa: E402
from yam_console import kinematics_core as kc  # noqa: E402

TABLE_Z = -0.008


@pytest.fixture(scope="module")
def arm():
    return kc.load_arm(end_effector="umi_phone_plate_20deg")


@pytest.fixture(scope="module")
def clear(arm):
    return gw.Clearances(arm, TABLE_Z, 0.02, 0.0, 1.0, 0.01)


class OffsetArm(FakeArm):
    """FakeArm whose joints also carry a constant torque the model does not have (a cable, a spring)."""

    def __init__(self, offset, **kw):
        super().__init__(**kw)
        self.offset = np.asarray(offset, float)

    def _update(self):
        k = self._step()
        if self.plan is not None:
            self.tgt = self.plan[int(np.clip(k - self.plan_start, 0, len(self.plan) - 1))].copy()
        g_true = self.true_factor * gc.gravity_at(self._model(0.204 + self.extra), self.tgt) + self.offset
        short = g_true - FACTOR * gc.gravity_at(self._model(self.payload["phone_kg"]), self.tgt)
        lo, hi = self.tgt[:6] - (short + self.fr) / KP, self.tgt[:6] - (short - self.fr) / KP
        self.q[:6] = np.clip(self.q[:6], np.minimum(lo, hi), np.maximum(lo, hi))
        self.q[6] = self.tgt[6]
        return k


def _run(monkeypatch, tmp_path, fake, *flags):
    monkeypatch.setattr(gw, "YamBridge", lambda host, port: fake)
    orig = gc.rest_error
    monkeypatch.setattr(gc, "rest_error", lambda bridge, settle, window=0.05: orig(bridge, settle, window))
    return gw.main(["--settle", "0.12", "--speed", "3", "--nx", "2", "--ny", "2", "--heights", "0.05,0.25",
                    "--no-carry", "--out", str(tmp_path / "ws.npz"), *flags])


def _poses_file(tmp_path, poses):
    f = tmp_path / "poses.json"
    f.write_text(json.dumps(poses))
    return str(f)


# ------------------------------------------------------------------ safety


def test_the_default_plan_covers_the_work_area_and_every_move_in_it_passes(arm, clear):
    args = gw.parse_args(["--no-bridge"])
    pl = gw.plan(arm, clear, args, gw.START, 20.0)
    assert len(pl["poses"]) >= 40
    t = np.array([p["tool"] for p in pl["poses"]])
    assert t[:, 0].min() <= 0.31 and t[:, 0].max() >= 0.53 and t[:, 1].min() <= -0.23 and t[:, 1].max() >= 0.23
    assert t[:, 2].min() <= 0.051 and np.sum(t[:, 2] < 0.06) >= 10  # the layer near the table is there
    q = gw.START
    for p, vias in zip(pl["poses"], pl["legs"]):
        for v in vias + [p["q"] - p["approach"], p["q"], p["q"] + p["approach"], p["q"]]:
            assert clear.move_problem(q, v) is None
            q = v
        assert np.abs(p["approach"][1:6]).min() >= args.min_approach_rad - 1e-9
        near = np.minimum(p["q"] - arm.lower, arm.upper - p["q"])
        assert near.min() >= args.limit_margin
    for v in pl["back"] + [gw.START]:
        assert clear.move_problem(q, v) is None
        q = v


def test_poses_behind_the_base_or_under_the_table_are_refused(arm, clear, tmp_path):
    behind = [0.0, 1.0, 1.2, -0.5, 0.0, 0.0]
    behind[0] = 2.6  # the whole arm turned round: the gripper behind the base
    args = gw.parse_args(["--no-bridge", "--poses-file", _poses_file(tmp_path, [
        {"name": "behind", "tool": [-0.20, 0.0, 0.10]},
        {"name": "beside, a little behind", "tool": [0.05, 0.35, 0.10]},
        {"name": "turned round", "q": behind},
        {"name": "under the table", "tool": [0.42, 0.0, -0.01]},
        {"name": "on the table", "tool": [0.42, 0.0, 0.005]},
        {"name": "fine", "tool": [0.42, 0.0, 0.12], "orient": [51, 35, 86]},
    ])])
    pl = gw.plan(arm, clear, args, gw.START, 20.0)
    why = {r["name"]: r["why"] for r in pl["refused"]}
    assert [p["name"] for p in pl["poses"]] == ["fine"]
    assert "in front of the base" in why["behind"] and "in front of the base" in why["beside, a little behind"]
    assert "in front of the base" in why["turned round"]  # the fingertips 36 cm behind it
    assert "table" in why["under the table"] and "table" in why["on the table"]


def test_a_move_that_sweeps_the_gripper_behind_the_base_is_refused(clear):
    a = np.array([-0.96, 1.93, 2.88, 0.8, -1.15, 0.82])  # both ends in front of the base, the middle not
    b = np.array([-0.17, 1.83, 2.86, 0.55, 0.45, -1.36])
    assert clear.pose_problem(a) is None and clear.pose_problem(b) is None
    why = clear.move_problem(a, b)
    assert why is not None and "behind the base" in why and "on the way" in why


def test_a_move_that_dips_into_the_table_on_the_way_is_refused(clear):
    a = np.array([-0.255, 1.355, 0.802, -0.691, -1.378, -1.124])
    b = np.array([-0.497, 2.091, 1.65, -0.49, 0.39, 0.684])
    assert clear.pose_problem(a) is None and clear.pose_problem(b) is None
    why = clear.move_problem(a, b)
    assert why is not None and "table" in why and "on the way" in why


def test_the_arm_may_leave_the_folded_rest_but_never_go_further_back(clear):
    rest = np.zeros(6)  # the elbow further back than in the folded start
    assert clear.pose_problem(rest) is not None
    assert clear.move_problem(rest, gw.START) is None
    assert clear.move_problem(gw.START, rest) is not None


def test_dry_run_moves_nothing(monkeypatch, tmp_path):
    fake = FakeArm()
    out = _run(monkeypatch, tmp_path, fake, "--dry-run")
    assert out["poses"] and fake.plan is None and not fake.armed


# ------------------------------------------------------------------ the fit


def test_a_heavier_phone_is_found(monkeypatch, tmp_path):
    fake = FakeArm(extra_kg=0.10, friction=(0.0, 0.6, 1.5, 0.1, 0.05, 0.05))
    out = _run(monkeypatch, tmp_path, fake)
    assert out["meas"]["verdict"] == "done" and not fake.armed
    assert fake.plan is not None and np.allclose(fake.plan[-1, :6], gw.START, atol=1e-6)  # ended at the folded start
    assert abs(out["fit"]["fits"]["mass"]["kg"] - 0.10) < 0.01
    assert out["summary"]["worst_before_mm"] > 1.0 and out["summary"]["worst_after_mm"] < 0.3
    assert fake.set_calls == []  # nothing changed on the bridge
    fr = np.median(out["fit"]["friction"][:, 1:3], axis=0)
    assert np.allclose(fr, [0.6, 1.5], atol=0.05)  # friction comes back out, and is not mistaken for gravity
    saved = json.loads((tmp_path / "ws.json").read_text())
    assert len(saved["poses"]) == len(out["meas"]["names"]) and "--phone-kg" in saved["result"]["flags"]
    again = gw.main(["--refit", str(tmp_path / "ws.npz")])  # the saved run fits to the same answer, offline
    assert abs(again["fit"]["fits"]["mass"]["kg"] - out["fit"]["fits"]["mass"]["kg"]) < 1e-9
    assert again["summary"]["flags"] == out["summary"]["flags"]


def test_a_scaling_error_on_one_joint_gives_that_joints_factor(monkeypatch, tmp_path):
    tf = FACTOR.copy()
    tf[2] += 0.12
    out = _run(monkeypatch, tmp_path, FakeArm(true_factor=tf))
    f = out["summary"]["gravity_factor"]
    assert abs(f[2] - 1.22) < 0.01 and abs(f[1] - 1.1) < 0.01 and abs(f[3] - 1.2) < 0.02
    assert out["summary"]["verdict"] == "removed"


def test_a_constant_torque_is_reported_as_the_extra_term_it_needs(monkeypatch, tmp_path, capsys):
    """A constant 0.2 N m on joint 4 (2 mm-scale sag that no mass or factor can follow): the script says the sag is
    position-dependent and that a constant torque per joint removes it."""
    fake = OffsetArm([0.0, 0.0, 0.0, 0.2, 0.0, 0.0])
    out = _run(monkeypatch, tmp_path, fake, "--tolerance-mm", "0.5")
    text = capsys.readouterr().out
    extra = out["fit"]["fits"]["both + constant torque"]["extra"]
    assert abs(extra[2] - 0.2) < 0.02  # joint 4 (joints 2-6 in order)
    assert out["summary"]["verdict"] == "position-dependent sag left"
    assert "constant torque per joint" in text


def test_a_pose_where_something_pushed_the_arm_is_left_out(monkeypatch, tmp_path, capsys):
    """One pose of a clean run is spoiled as on the real arm's pose 34: on its second approach joint 1 (which the
    routine never moves) ends 59 mrad off and the wrist is twisted. The refit leaves it out by itself and finds the
    same phone mass as the clean run; --keep-outliers fits it anyway and is pulled off; --exclude leaves out by hand."""
    out = _run(monkeypatch, tmp_path, FakeArm(extra_kg=0.10))
    clean_kg = out["fit"]["fits"]["mass"]["kg"]
    z = dict(np.load(tmp_path / "ws.npz"))
    z["falling"] = z["falling"].copy()
    z["falling"][2] += [-0.059, 0.034, -0.006, -0.016, 0.134, 0.100]
    np.savez(tmp_path / "spoilt.npz", **z)
    (tmp_path / "spoilt.json").write_text((tmp_path / "ws.json").read_text())
    capsys.readouterr()

    auto = gw.main(["--refit", str(tmp_path / "spoilt.npz")])
    assert list(auto["left_out"]) == [2] and "joint 1" in auto["left_out"][2]
    assert "Left out of the fit (1 of" in capsys.readouterr().out
    assert abs(auto["fit"]["fits"]["mass"]["kg"] - clean_kg) < 0.005

    kept = gw.main(["--refit", str(tmp_path / "spoilt.npz"), "--keep-outliers"])
    assert kept["left_out"] == {} and abs(kept["fit"]["fits"]["mass"]["kg"] - clean_kg) > 0.005

    by_hand = gw.main(["--refit", str(tmp_path / "ws.npz"), "--exclude", "1"])
    assert list(by_hand["left_out"]) == [0] and "by hand" in by_hand["left_out"][0]
    assert len(by_hand["kept"]) == len(out["meas"]["names"]) - 1


def test_the_outlier_check_leaves_clean_poses_alone(monkeypatch, tmp_path):
    out = _run(monkeypatch, tmp_path, FakeArm(extra_kg=0.10, friction=(0.0, 0.6, 1.5, 0.1, 0.05, 0.05)))
    assert out["summary"]["left_out"] == {}
