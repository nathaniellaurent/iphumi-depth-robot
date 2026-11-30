"""bridge/eval_assist.py: the detector, the placements, the records, and whole sessions against a fake bridge.

    python -m pytest bridge/test_eval_assist.py -q        (needs mujoco, mink and i2rt; no policy, no arm)

The sessions run the real rollout script (--policy scripted, with eval_assist_testkit's pick-and-place path) against
test_iphumi_rollout_live's FakeBridge on a virtual clock, with the operator's keys played by a script.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_assist as ea  # noqa: E402
import eval_assist_testkit as kit  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs"


@pytest.fixture(scope="module")
def arm():
    from yam_console import kinematics_core as kc

    return kc.load_arm(end_effector="umi_phone_plate_20deg")


@pytest.fixture(scope="module")
def table():
    return ea.Table.load()


START = np.array([float(v) for v in ea.START_Q.split(",")])


# ------------------------------------------------------------------ the detector


def site_q(arm, xyz, q_seed):
    """Joints that put the grasp site at xyz (base frame), orientation as at q_seed."""
    from yam_console import kinematics_core as kc

    T = kc.fk(arm, q_seed[:6]).copy()
    T[:3, 3] = xyz
    return kc.solve_ik_trace(arm, T, q_seed[:6], max_iters=300).q_final


def feed(det, arm, table, legs, hz=20.0):
    """legs: [(xy, height above table, gripper command, seconds)]: straight moves at hz, returns detections."""
    out, t, q = [], 0.0, START.copy()
    from yam_console import kinematics_core as kc

    p = kc.fk(arm, q)[:3, 3]
    for xy, h, g, dur in legs:
        goal = np.array([xy[0], xy[1], float(table.z(*xy)) + h])
        n = max(1, int(dur * hz))
        start = p.copy()
        for i in range(1, n + 1):
            p = start + (goal - start) * i / n
            q = site_q(arm, p, q)
            d = det.update(t, int(t * hz), np.r_[q, g], g)
            if d is not None:
                out.append(d)
            t += 1 / hz
    return out


TAPE, BOWL = np.array([0.45, 0.10]), np.array([0.46, -0.10])


def test_detector_fires_on_carry_to_the_bowl(arm, table):
    det = ea.Detector(arm, table, BOWL, TAPE)
    legs = [(TAPE, 0.10, 0.9, 1.0), (TAPE, 0.04, 0.9, 1.0), (TAPE, 0.04, 0.1, 1.0), (TAPE, 0.16, 0.1, 1.0),
            (BOWL, 0.16, 0.1, 1.5), (BOWL, 0.12, 0.1, 0.5), (BOWL, 0.12, 0.9, 0.2), (BOWL, 0.15, 0.9, 1.0)]
    d = feed(det, arm, table, legs)
    assert len(d) == 1
    assert d[0].bowl_mm < 15 and d[0].lift_mm > 100 and d[0].closed_s > 3
    assert det.closes == 1


def test_detector_ignores_close_and_rise_at_the_tape(arm, table):
    det = ea.Detector(arm, table, BOWL, TAPE)
    legs = [(TAPE, 0.04, 0.9, 1.0), (TAPE, 0.04, 0.1, 1.0), (TAPE, 0.20, 0.1, 1.5), (TAPE, 0.20, 0.9, 0.3)]
    assert feed(det, arm, table, legs) == []


def test_detector_ignores_release_beside_the_bowl_and_twitches(arm, table):
    det = ea.Detector(arm, table, BOWL, TAPE)
    beside = BOWL + np.array([0.0, -0.16])
    legs = [(TAPE, 0.04, 0.1, 1.0), (TAPE, 0.16, 0.1, 1.0), (beside, 0.16, 0.1, 1.5), (beside, 0.16, 0.9, 0.3),
            (BOWL, 0.16, 0.9, 1.0), (BOWL, 0.16, 0.1, 0.3), (BOWL, 0.16, 0.9, 0.3)]  # a 0.3 s twitch over the bowl
    assert feed(det, arm, table, legs) == []
    assert det.closes == 2


def test_detector_on_a_real_success():
    """27 Nov 15:08:59: the tape was let go into the bowl at the 5th close (video label); the detector fires there
    and nowhere else."""
    f = RUNS / "iphumi_rollout-20261127-150859.npz"
    if not f.is_file():
        pytest.skip("real run log not here")
    import eval_detector_check as chk
    from yam_console import kinematics_core as kc

    z = np.load(f)
    cmd = z["target"][:, 6]
    rel = chk.releases(cmd)
    arm = kc.load_arm(end_effector="umi_phone_plate_20deg")
    # this run's bowl was not fitted from its frames; it is where the release labelled "into the bowl" let go
    i_open = rel[4][2]
    bowl = kc.fk(arm, z["measured"][i_open][:6])[:3, 3][:2] + np.array([0.03, 0.0])
    det = ea.Detector(arm, ea.Table.load(), bowl)
    fired = [i for i in range(len(cmd)) if det.update(i / 20, int(z["step"][i]), z["measured"][i], cmd[i])]
    assert fired == [i_open]


# ------------------------------------------------------------------ placements, records


def test_placements_are_repeatable_and_keep_their_rules(arm, table):
    lay = ea.real_layouts()
    if not lay:
        pytest.skip("no recorded layouts here")
    a, why = ea.sample_placements(6, 3, arm, START, table, lay)
    b, _ = ea.sample_placements(6, 3, arm, START, table, lay)
    assert [p["tape_xy"] for p in a] == [p["tape_xy"] for p in b] and len(a) == 6
    (x0, x1), (y0, y1) = ea.demo_box()
    for i, p in enumerate(a):
        t, bw = np.array(p["tape_xy"]), np.array(p["bowl_xy"])
        assert np.linalg.norm(t - bw) >= 0.18
        assert x0 <= t[0] <= x1 and y0 <= t[1] <= y1 and x0 <= bw[0] <= x1 and y0 <= bw[1] <= y1
        assert ea.in_view(arm, START, table, t, 0.018) and ea.in_view(arm, START, table, bw, 0.03)
        assert (t[1] > bw[1]) == (i % 2 == 0)  # tape left of the bowl, then right, ...
    assert ea.parse_range("2-4", 20) == [1, 2, 3] and ea.parse_range("19-", 20) == [18, 19]
    assert ea.parse_range("1,5", 20) == [0, 4] and ea.parse_range("", 3) == [0, 1, 2]
    with pytest.raises(ValueError):
        ea.parse_range("21", 20)


def test_the_saved_placement_list():
    d = ea.load_placements(ea.DEFAULT_PLACEMENTS)
    ids = [p["id"] for p in d["placements"]]
    assert len(ids) == 20 == len(set(ids)) and d["seed"] == 0
    for p in d["placements"]:
        assert np.linalg.norm(p["tape_xy"] - p["bowl_xy"]) >= 0.18


def test_overlay_lands_where_the_object_is(arm, table):
    """A point on the table straight ahead of the start pose projects into the picture, below its centre; the
    outlines of a placement in view all lie in the picture."""
    T = ea.camera_pose(arm, START)
    K = ea.camera_K(960, 720)
    uv, z = ea.project(T, K, np.array([[0.48, 0.0, float(table.z(0.48, 0.0))]]))
    assert z[0] > 0 and 0 < uv[0, 0] < 960 and 360 < uv[0, 1] < 720
    assert abs(uv[0, 0] - 480) < 60  # straight ahead stays near the middle column
    polys = ea.overlay_polys(arm, START, table, {"tape_xy": [0.47, 0.1], "bowl_xy": [0.48, -0.1]}, 960, 720)
    assert len(polys) == 4
    for pts, _, _ in polys:
        assert pts[:, 0].min() > -50 and pts[:, 0].max() < 1010


def test_records_and_summary(tmp_path):
    def rec(pid, outcome, model="m1", dry=False, t=30.0):
        return {"session": "s", "model": model, "episode": 1, "placement_id": pid, "outcome": outcome,
                "success": outcome == "success", "how": "detected" if outcome == "success" else "time limit",
                "active_s": t, "dry_run": dry, "continues": 1}

    for r in (rec("P01", "timeout"), rec("P01", "success"), rec("P02", "failure"), rec("P03", "aborted"),
              rec("P04", "success", dry=True), rec("P01", "success", model="m2")):
        ea.append_record(tmp_path, r)
    rows = (tmp_path / "episodes.csv").read_text().splitlines()
    assert len(rows) == 7 and rows[0].startswith("session,model")
    s = ea.summarize(ea.read_records([tmp_path]))
    assert s["m1"]["episodes"] == 2 and s["m1"]["successes"] == 1  # P01 re-run replaces its timeout; P03 aborted
    assert s["m2"]["episodes"] == 1
    lo, hi = ea.wilson(1, 2)
    assert s["m1"]["ci95"] == [round(lo, 3), round(hi, 3)] and 0 < lo < 0.5 < hi < 1
    assert ea.wilson(0, 10)[0] == 0.0 and ea.wilson(10, 10)[1] == 1.0
    assert "forward" in ea.cm_text([0.45, -0.1]) and "10.0 cm right" in ea.cm_text([0.45, -0.1])


# ------------------------------------------------------------------ whole sessions on the fake bridge


class TimedBridge:
    """test_iphumi_rollout_live's FakeBridge, noting the virtual time of every chunk it is sent."""

    def __init__(self, clock):
        from test_iphumi_rollout_live import FakeBridge

        self.fb, self.c = FakeBridge(clock), clock
        self.sent = []  # (time, start step, rows, accepted)
        self.arms = 0

    def __getattr__(self, name):
        return getattr(self.fb, name)

    def arm(self):
        self.arms += 1
        return self.fb.arm()

    def submit_chunk(self, start, actions):
        res = self.fb.submit_chunk(start, actions)
        self.sent.append((self.c.now, int(start), len(actions), bool(res["accepted"])))
        return res


PLACES = {"placements": [
    {"id": f"T{i}", "tape_xy": [0.42, 0.10], "bowl_xy": [0.42, -0.10], "tape_where": "t", "bowl_where": "b",
     "tape_bowl_cm": 20.0} for i in range(1, 6)], "seed": 0}


def session(monkeypatch, tmp_path, operator, episodes, name="s1", max_time=25.0, bridge=None, clock=None):
    from test_iphumi_rollout_live import Clock

    clock = clock or Clock()
    monkeypatch.setattr(time, "monotonic", clock.monotonic)
    monkeypatch.setattr(time, "sleep", clock.sleep)
    monkeypatch.setattr(time, "time", clock.time)
    r = ea.load_rollout(HERE / "iphumi_rollout.py")
    table = ea.Table.load()
    path = kit.pick_and_place([0.42, 0.10], [0.42, -0.10], grasp_h=0.10, carry_h=0.19, release_h=0.15, speed=1.0)
    kit.install(r, table.z, path, latency=0.3)
    (tmp_path / "places.json").write_text(json.dumps(PLACES))
    bridge = bridge or TimedBridge(clock)
    cfg = ea.SessionConfig(placements=tmp_path / "places.json", episodes=episodes, max_time=max_time,
                           out=tmp_path / "eval", session=name, model="scripted-pick",
                           rollout_args=["--policy", "scripted", "--camera", "synthetic", "--telemetry", "",
                                         "--rollout-runs", "", f"--start-q={ea.START_Q}", "--start-gripper", "0.92",
                                         "--script-latency", "0.3"],
                           allow_sim=True)
    cam = ea.Kept(r.SyntheticCamera())
    lines = []
    s = ea.Session(cfg, r, bridge, cam, ea.Keys(), ea.Sounds(False), None, operator, out=lines.append)
    r.YamBridge = lambda h, p: s.bridge
    r.open_camera = lambda kind, root="", episode=0: cam
    s.run()
    monkeypatch.undo()
    return s, bridge, lines


def test_session_detect_continue_confirm_fail_and_timeout(monkeypatch, tmp_path):
    """Episode 1: detected -> continue -> runs on to its time limit. Episode 2: detected -> confirmed success.
    Episode 3: marked failed by the operator before anything is detected."""
    op = kit.Operator({1: [("frozen", lambda c: True, "c")],
                       2: [("frozen", lambda c: True, "s")],
                       3: [("running", lambda c: c["started"] and c["clock"] > 4.0, "f")]})
    s, b, lines = session(monkeypatch, tmp_path, op, [0, 1, 2])
    recs = s.records
    assert [r["outcome"] for r in recs] == ["timeout", "success", "failure"]
    r1, r2, r3 = recs
    # 1: one detection, continued; the clock stopped while frozen and ran to the limit after
    assert r1["detections"] == 1 and r1["continues"] == 1 and r1["detection_list"][0]["decision"] == "continued"
    assert r1["frozen_s"] > 0.5 and 25.0 <= r1["active_s"] < 25.6
    d = r1["detection_list"][0]
    assert d["bowl_mm"] < 40 and d["lift_mm"] > 60 and 9 < d["t"] < 20
    # 2: confirmed at the detection: the episode ends there, as a detected success
    assert r2["success"] and r2["how"] == "detected" and abs(r2["active_s"] - r2["first_detection_s"]) < 0.3
    assert r3["how"] == "by hand" and r3["detections"] == 0 and 4.0 < r3["active_s"] < 4.6
    # the operator's ready key before every arming, and one arming per episode (the move home needs none)
    assert b.arms == 3 and [x[0] for x in op.log if x[0] == "ready"] == ["ready"] * 3
    # each episode ends back at the start pose, disarmed
    assert not b.fb.armed and np.allclose(b.fb.target[:6], START, atol=1e-3)
    assert b.fb.target[6] == pytest.approx(0.92)
    # files: rollout log and records
    z = np.load(r1["npz"])
    assert str(z["eval_outcome"]) == "timeout" and json.loads(str(z["eval_record"]))["placement_id"] == "T1"
    assert "run_checkpoint" in z.files and "chunk_fresh" in z.files
    rows = (tmp_path / "eval" / "s1" / "episodes.csv").read_text().splitlines()
    assert len(rows) == 4
    summ = json.loads((tmp_path / "eval" / "s1" / "summary.json").read_text())["scripted-pick"]
    assert summ["episodes"] == 3 and summ["successes"] == 1 and summ["false_detections_continued"] == 1


def test_freeze_holds_the_arm_and_stops_the_policy(monkeypatch, tmp_path):
    """While frozen: nothing but the one hold chunk reaches the bridge, the arm's target does not move, and after
    "continue" the first policy chunk is planned afresh (no leftover of the chunk that was playing)."""
    seen = {}

    def note_continue(c):
        seen.setdefault("t", time.monotonic())
        return True

    op = kit.Operator({1: [("frozen", note_continue, "c"), ("running", lambda c: c["clock"] > 16.0, "s")]})
    from test_iphumi_rollout_live import Clock

    clock = Clock()
    s, b, _ = session(monkeypatch, tmp_path, op, [0], clock=clock, max_time=30.0)
    rec = s.records[0]
    assert rec["outcome"] == "success" and rec["how"] == "by hand" and rec["continues"] == 1
    # find the freeze in the bridge's own record: the hold chunk is 2 rows of the same target
    holds = [i for i, x in enumerate(b.sent) if x[2] == 2]
    assert holds, "no hold was sent"
    i = holds[0]
    t_hold = b.sent[i][0]
    nxt = b.sent[i + 1]
    assert nxt[0] - t_hold > 1.5  # nothing else until the operator answered (and the old plan ran out)
    rows = [(k, q) for k, q in b.fb.rows if b.sent[i][1] <= k <= b.sent[i][1] + 20]
    assert len(rows) > 5 and np.allclose(np.array([q for _, q in rows]), rows[0][1])
    z = np.load(rec["npz"])
    fresh, k0 = z["chunk_fresh"], z["chunk_k0"]
    after = np.nonzero(k0 > b.sent[i][1])[0]
    assert len(after) and bool(fresh[after[0]])  # planned from where the arm holds, nothing handed over
    assert not np.any(fresh[1:after[0]])  # the chunks before the freeze were ordinary hand-overs


def test_ctrl_c_disarms_saves_and_ends_the_session(monkeypatch, tmp_path):
    op = kit.Operator({1: [("running", lambda c: c["started"] and c["clock"] > 3.0, "CTRL-C")]})
    s, b, lines = session(monkeypatch, tmp_path, op, [0, 1])
    assert len(s.records) == 1 and s.records[0]["outcome"] == "aborted"
    assert not b.fb.armed and b.arms == 1
    assert Path(s.records[0]["npz"]).is_file()  # the rollout saved its log on the way out
    assert (tmp_path / "eval" / "s1" / "summary.json").is_file()


def test_resume_from_episode_k(monkeypatch, tmp_path):
    """A first sitting does placements 1-2, a second one (same session name) 4-5 and skips 3 with n: the records
    accumulate in one folder, and the summary counts each placement once."""
    op1 = kit.Operator({1: [("frozen", lambda c: True, "s")], 2: [("frozen", lambda c: True, "f")]})
    session(monkeypatch, tmp_path, op1, [0, 1], name="same")
    op2 = kit.Operator({4: [("frozen", lambda c: True, "s")], 5: [("ready", None, "q")]})
    s, b, lines = session(monkeypatch, tmp_path, op2, [3, 4], name="same")
    recs = ea.read_records([tmp_path / "eval" / "same"])
    assert [r["placement_id"] for r in recs] == ["T1", "T2", "T4"]
    summ = ea.summarize(recs)["scripted-pick"]
    assert summ["episodes"] == 3 and summ["successes"] == 2


def test_no_arming_without_the_ready_key(monkeypatch, tmp_path):
    from test_iphumi_rollout_live import Clock

    clock = Clock()
    b = TimedBridge(clock)
    op = kit.Operator({1: [("ready", None, "q")]})
    s, b, _ = session(monkeypatch, tmp_path, op, [0, 1], bridge=b, clock=clock)
    assert b.arms == 0 and s.records == []
    eb = ea.EvalBridge(b, s)
    assert "refused" in eb.arm() and b.arms == 0


def test_refuses_a_sim_bridge_and_an_unsafe_start(monkeypatch, tmp_path):
    from test_iphumi_rollout_live import Clock, FakeBridge

    clock = Clock()
    fb = FakeBridge(clock)
    r = ea.load_rollout(HERE / "iphumi_rollout.py")
    (tmp_path / "p.json").write_text(json.dumps(PLACES))
    cfg = ea.SessionConfig(placements=tmp_path / "p.json", episodes=[0], max_time=5, out=tmp_path, session="x",
                           model="m", rollout_args=[])
    s = ea.Session(cfg, r, fb, None, ea.Keys(), ea.Sounds(False), None, None, out=lambda *_: None)
    with pytest.raises(SystemExit, match="simulation"):
        s.run()
    cfg.allow_sim = True
    fb.target[:6] = [0, 2.2, 0.3, -1.2, 0, 0]  # folded down: the way to the start pose sweeps the gripper low
    why = s.path_problem(fb.target, START)
    assert why is None or "table" in why
    fb.target[:6] = [0, 1.9, 0.2, -1.4, 0, 0]
    assert s.path_problem(START, START) is None


def test_window_process_shows_the_overlay_and_returns_keys(tmp_path, arm, table):
    """The popup's own process (headless here: it writes its picture to a file instead of a window): frames and
    outlines go in, key presses come back."""
    r = ea.load_rollout(HERE / "iphumi_rollout.py")
    keys = ea.Keys()
    out = tmp_path / "window.png"
    win = ea.Window(ea.Kept(r.SyntheticCamera()), keys, headless=str(out))
    try:
        polys = ea.overlay_polys(arm, START, table, {"tape_xy": [0.47, 0.1], "bowl_xy": [0.48, -0.1]}, win.W, win.H)
        win.show({"polys": polys, "lines": ["placement P01", ea.KEY_HELP["ready"]], "key": 1, "echo": "r"})
        t0 = time.monotonic()
        k = None
        while k is None and time.monotonic() - t0 < 20:
            k = keys.get()
            time.sleep(0.05)
        assert k == "r"
    finally:
        win.close()
    import cv2

    img = cv2.imread(str(out))
    assert img is not None and img.shape == (480 + 96, 640, 3)
    assert (img[:480, :, 1] > 200).sum() > 100  # the green tape outline is drawn


def test_command_line_session_against_a_sim_bridge(tmp_path, monkeypatch):
    """The whole command line (eval_assist.py run ...) in real time against yam_bridge_server.py --sim on a port of
    its own: the bridge's real client timeout (1 s) must never disarm the arm while it is frozen for 2.5 s, while the
    rollout saves, or on the way home; the episode is confirmed at the detection and the arm ends at the start pose,
    disarmed. Then the operator quits at the next ready prompt."""
    import sim_rollout_harness as harness

    src = (HERE / "iphumi_rollout.py").read_text()
    src += ("\nimport eval_assist_testkit as _kit, eval_assist as _ea\n"
            "_kit.install(sys.modules[__name__], _ea.Table.load().z, _kit.pick_and_place([0.42, 0.10], [0.42, -0.10], "
            "grasp_h=0.10, carry_h=0.19, release_h=0.15))\n")
    wrapper = tmp_path / "rollout_with_path.py"
    wrapper.write_text(src)
    (tmp_path / "places.json").write_text(json.dumps(PLACES))
    sim = harness.SimBridge(tmp_path / "bridge.log")
    seen = {}
    op = kit.Operator({1: [("frozen", lambda c: seen.setdefault("t", time.monotonic()) + 2.5 < time.monotonic(),
                            "s")],
                       2: [("ready", None, "q")]})
    monkeypatch.setattr(ea.Session, "next_key", lambda self, kind, ctx: op(kind, ctx))
    try:
        ea.main(["run", "--placements", str(tmp_path / "places.json"), "--episodes", "1-2", "--max-time", "30",
                 "--out", str(tmp_path / "eval"), "--session", "cli", "--rollout", str(wrapper), "--no-window",
                 "--no-sound", "--allow-sim", "--",
                 "--policy", "scripted", "--camera", "synthetic", "--telemetry", "", "--rollout-runs", "",
                 "--port", str(sim.port), "--iphumi-meta",
                 str(ea.REPO.parent / "training/data/lerobot/tape-bowl-v2/meta/iphumi.json")])
        from yam_bridge_client import YamBridge

        b = YamBridge("127.0.0.1", sim.port)
        st = b.state()
        b.close()
    finally:
        sim.close()
    recs = ea.read_records([tmp_path / "eval" / "cli"])
    assert len(recs) == 1 and recs[0]["outcome"] == "success" and recs[0]["how"] == "detected"
    assert recs[0]["frozen_s"] >= 2.5
    assert not st["armed"] and np.allclose(st["joint_pos"][:6], START, atol=0.02)
    log = (tmp_path / "bridge.log").read_text()
    assert "armed at step" in log and "client silent" not in log  # never disarmed by the watchdog
