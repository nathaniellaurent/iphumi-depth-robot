"""The console session without a browser: intents in, view patches out."""

import numpy as np
import pytest

from yam_console import kinematics_core as kc
from yam_console.session import Session


@pytest.fixture(scope="module")
def session():
    s = Session(end_effector="umi_phone_plate_20deg")
    s.tick()
    return s


def test_first_tick_sends_every_key():
    s = Session()
    patch = s.tick()
    assert set(patch) == {"meta", "settings", "pose", "fk", "ik", "jac", "dyn", "handheld", "code", "scene", "arm", "control", "rerun", "camera", "teleop", "policy", "server", "activity", "recording", "bridgectl", "gravcal"}
    assert s.tick() == {}  # nothing changed, nothing sent


def test_set_joint_moves_fk_and_scene(session):
    before = session.view()
    session.intent({"type": "set_joint", "i": 1, "deg": 40.0})
    patch = session.tick()
    assert patch["pose"]["deg"][1] == pytest.approx(40.0)
    assert {"fk", "scene"} <= set(patch)
    assert "meta" not in patch  # unchanged keys are not resent
    T = np.array(patch["fk"]["T"])
    np.testing.assert_allclose(T, kc.fk(session.arm, session.q), atol=1e-9)
    assert patch["scene"]["solid"] != before["scene"]["solid"]


def test_joint_limits_clip(session):
    hi = float(np.degrees(session.arm.upper[0]))
    session.intent({"type": "set_joint", "i": 0, "deg": hi + 90})
    patch = session.tick()
    assert patch["pose"]["deg"][0] == pytest.approx(hi)


def test_scene_poses_match_mujoco(session):
    session.intent({"type": "pose", "name": "random"})
    view_scene = session.tick()["scene"]
    d = session.arm.data
    for geom, p in zip(view_scene["geoms"], view_scene["solid"]):
        np.testing.assert_allclose(p[:3], d.geom_xpos[geom["g"]], atol=1e-9)


def test_end_effector_switch_changes_meshes(session):
    session.intent({"type": "set_end_effector", "key": "stock"})
    patch = session.tick()
    assert patch["scene"]["variant"] == "stock"
    assert patch["meta"]["end_effector"] == "stock"
    assert not any(g["phone"] for g in patch["scene"]["geoms"])
    session.intent({"type": "set_end_effector", "key": "umi_phone_plate_20deg"})
    patch = session.tick()
    assert any(g["phone"] for g in patch["scene"]["geoms"])


def test_link_selection_and_unknown_intents(session):
    session.intent({"type": "set", "key": "link", "value": "joint3"})
    session.intent({"type": "nonsense"})
    session.intent({"type": "set", "key": "not_a_setting", "value": 1})
    patch = session.tick()
    assert patch["fk"]["link"]["name"] == "joint3"
    assert patch["fk"]["link"]["T_joint"] is not None
    assert "not_a_setting" not in session.settings


def test_phone_toggle_reaches_the_model(session):
    session.intent({"type": "set", "key": "phone_on", "value": False})
    assert session.tick()["settings"]["phone_on"] is False
    session.intent({"type": "set", "key": "phone_on", "value": True})
    assert session.tick()["settings"]["phone_on"] is True


def _settle(s: Session, max_ticks: int = 2000) -> dict:
    """Tick until IK playback stops; return the last view."""
    for _ in range(max_ticks):
        s.tick()
        if not s.playing:
            break
    return s.view()


def test_solve_replays_and_converges():
    s = Session(end_effector="umi_phone_plate_20deg")
    s.tick()
    s.intent({"type": "solve"})
    s.tick()
    assert s.playing and s.view()["ik"]["idx"] == 0
    view = _settle(s)
    ik = view["ik"]
    assert ik["converged"] and ik["idx"] == ik["iterations"] and not ik["playing"]
    assert ik["stale"] is None
    np.testing.assert_allclose(kc.fk(s.arm, s.q)[:3, 3], s.goal[:3, 3], atol=1e-4)
    assert len(view["scene"]["ik_path"]) == ik["iterations"] + 1


def test_playback_controls_and_scrub():
    s = Session()
    s.intent({"type": "solve"})
    _settle(s)
    n = s.view()["ik"]["iterations"]
    s.intent({"type": "play", "action": "restart"})
    s.tick()
    assert s.view()["ik"]["idx"] == 0
    s.intent({"type": "play", "action": "next"})
    s.tick()
    assert s.view()["ik"]["idx"] == 1
    s.intent({"type": "set_iteration", "i": n + 50})
    s.tick()
    assert s.view()["ik"]["idx"] == n  # clamped
    assert s.view()["ik"]["step"]["dq_deg"] is None  # the last entry takes no step


def test_moving_the_goal_marks_the_solve_stale_and_live_solve_follows():
    s = Session()
    s.intent({"type": "solve"})
    _settle(s)
    goal = list(s.view()["scene"]["goal"])
    goal[0] += 0.03
    s.intent({"type": "set_goal", "pose": goal})
    s.tick()
    assert s.view()["ik"]["stale"] == "goal"
    s.intent({"type": "set", "key": "live_solve", "value": True})
    goal[1] += 0.02
    s.intent({"type": "set_goal", "pose": goal})
    s.tick()
    ik = s.view()["ik"]
    assert ik["stale"] is None and ik["idx"] == ik["iterations"] and ik["converged"]


def test_smaller_step_size_takes_more_iterations():
    s = Session()
    s.intent({"type": "solve"})
    full = _settle(s)["ik"]["iterations"]
    s.intent({"type": "set", "key": "gain", "value": 0.2})
    view = _settle(s)
    assert view["settings"]["gain"] == pytest.approx(0.2)
    assert view["ik"]["iterations"] > full


def test_jacobian_dynamics_and_code(session):
    session.intent({"type": "set", "key": "payload_kg", "value": 1.0})
    session.tick()
    view = session.view()
    np.testing.assert_allclose(view["jac"]["J"], kc.jacobian(session.arm, session.q), atol=1e-9)
    dyn = view["dyn"]
    assert dyn["payload_kg"] == 1.0 and dyn["tau_payload"] is not None
    assert len(dyn["M"]) == session.arm.n and dyn["total_kg"] > 0
    session.intent({"type": "set", "key": "code", "value": "Mass matrix: mass_matrix"})
    session.tick()
    assert "def mass_matrix" in session.view()["code"]["source"]
    assert "kin.ik(goal" in session.view()["code"]["live"]


def test_handheld_overlay(session):
    assert session.view()["handheld"]["available"]  # the phone end effectors have a handheld
    session.intent({"type": "set", "key": "handheld", "value": "beside"})
    session.tick()
    hand = session.view()["scene"]["handheld"]
    assert hand is not None and hand["urdf"].endswith(".urdf") and len(hand["parts"]) > 5
    session.intent({"type": "set", "key": "handheld", "value": "hidden"})
    session.tick()
    assert session.view()["scene"]["handheld"] is None
    s = Session(end_effector="stock")
    s.tick()
    assert s.view()["handheld"] == {"available": False}


def test_policy_limit_is_shown_logged_once_and_expires(monkeypatch):
    """A limit a policy runner reports with its chunks (the table, say) reaches the view for the banner, is logged
    once when it starts, and goes again LIMIT_SHOW_S after the last chunk that reported it."""
    from types import SimpleNamespace

    from yam_console import eventlog
    from yam_console import session as sm

    limit = {"kind": "table", "row": 12, "text": "Table limit: row 12 of the chunk", "held_mm": 6.0, "source": "t", "chunk": 3}
    snap = SimpleNamespace(limit=None, limit_t=0.0, limit_count=0, chunks=[])
    s = Session()
    s.telemetry = SimpleNamespace(snapshot=lambda: snap)
    assert s._policy() == {"limit": None, "limit_count": 0}
    seq0 = eventlog.recent()[0]

    snap.limit, snap.limit_t, snap.limit_count, snap.chunks = limit, sm.time.monotonic(), 1, [SimpleNamespace(limit=limit)]
    assert s._policy() == {"limit": limit, "limit_count": 1}
    assert s._policy()["limit"] == limit  # still there on the next tick ...
    seq, entries = eventlog.recent()
    assert seq == seq0 + 1 and entries[-1]["level"] == "error" and entries[-1]["text"].startswith("Table limit")  # ... logged once

    snap.limit_t -= sm.LIMIT_SHOW_S + 0.1  # no chunk has reported it for a while, and none said it cleared
    assert s._policy()["limit"] is None
    assert "stopped while at the table limit" in eventlog.recent()[1][-1]["text"]
