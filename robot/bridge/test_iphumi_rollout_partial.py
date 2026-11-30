"""Chunks cut short by a limit in bridge/iphumi_rollout.py, and the speed of the move to the start pose.

    python -m pytest bridge/test_iphumi_rollout_partial.py -q          (needs mujoco, mink and i2rt; no policy)

A limit never drops a chunk: the rows before the first failing one are sent and played, and the arm holds the last of
them for the rest of the chunk. These runs put an out-of-reach pose into chosen chunks of the scripted policy and check
that on the fake bridge of test_iphumi_rollout_live.py (virtual clock, never a real bridge).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import test_iphumi_rollout_live as live  # noqa: E402

current = live.current  # the fixture: the script as it is in this folder


def out_of_reach(monkeypatch, mod, chunks, from_row, seen):
    """The scripted policy's chunks numbered ``chunks`` (1 = the first) ask for a pose 3 m away from ``from_row`` on.
    ``seen`` gets the leftover poses each call was given."""
    orig = mod.ScriptedClient.infer

    def infer(self, rgb, T_now, T_prev, width, leftover_poses=None, leftover_widths=None, inference_delay=0, **kw):
        poses, widths = orig(self, rgb, T_now, T_prev, width, leftover_poses, leftover_widths, inference_delay)
        seen.append(None if leftover_poses is None else np.array(leftover_poses))
        if len(seen) in chunks:
            poses = poses.copy()
            poses[from_row:, 0, 3] += 3.0
        return poses, widths

    monkeypatch.setattr(mod.ScriptedClient, "infer", infer)


def chunk_submits(bridge, log):
    """(start, rows) of every chunk the loop submitted, in order (the move to the start pose left out)."""
    starts = [int(s) for s in log["chunk_start"]]
    sub = [(s, r, a) for s, r, a in bridge.submits if r.shape[0] == 32]
    assert [s for s, _, _ in sub][: len(starts)] == starts[: len(sub)]
    return sub


@pytest.fixture(scope="module")
def arm():
    from yam_console import kinematics_core as kc

    return kc.load_arm(end_effector="umi_phone_plate_20deg")


def test_ik_failing_mid_chunk_sends_the_rows_before_it_then_holds(monkeypatch, tmp_path, current, arm):
    """IK fails from row 20 of chunks 3 and 4: those chunks are still sent, every row before the cut is a solved
    row, every row from the cut on is the row before it, and the log, the text and the summary say how much was kept."""
    seen = []
    out_of_reach(monkeypatch, current, {3, 4}, 20, seen)
    b, log = live.fake_run(monkeypatch, tmp_path, current, ["--rollout-runs", str(tmp_path / "runs")])
    sub = chunk_submits(b, log)
    for i in (2, 3):
        assert log["chunk_limit"][i] == "ik" and log["chunk_accepted"][i]
        cut = int(log["chunk_cut"][i])
        assert 0 < cut <= 20  # smoothing pulls the rows just before 20 out too: never later than the bad row
        rows = sub[i][1]
        assert np.array_equal(rows[cut:], np.tile(rows[cut - 1], (32 - cut, 1)))  # nothing from the cut on moves
        assert np.abs(np.diff(rows[:cut, :6], axis=0)).max() > 0  # the rows before it do
        assert log["chunk_kept"][i] == cut and log["chunk_new_rows"][i] == cut - log["chunk_delay"][i] > 0
    others = [i for i in range(len(log["chunk_limit"])) if i not in (2, 3)]
    assert all(log["chunk_limit"][i] == "none" and log["chunk_kept"][i] == 32 for i in others)
    r = json.loads(next((tmp_path / "runs" / "rollouts").glob("policy-*.json")).read_text())
    lim = [c["limit"] for c in r["chunks"] if c["limit"]]
    assert len(lim) == 2 and all(x["kept"] == x["row"] and x["new_rows"] > 0 for x in lim)
    assert all(f"Rows 0-{x['row'] - 1} are kept" in x["text"] for x in lim)


def test_the_next_plan_is_given_only_rows_that_were_sent(monkeypatch, tmp_path, current, arm):
    """The leftover handed to the policy after a cut chunk is the TCP of the rows the bridge was sent: the rows
    before the cut, then the held row. Never the rows the policy asked for past the cut."""
    seen = []
    out_of_reach(monkeypatch, current, {3}, 20, seen)
    b, log = live.fake_run(monkeypatch, tmp_path, current, ["--rollout-runs", ""])
    sub = chunk_submits(b, log)
    cut = int(log["chunk_cut"][2])
    start, rows = sub[2][0], sub[2][1]
    left = seen[3]  # what the fourth call was given: chunk 3's rows from its observation step on
    i0 = int(log["chunk_k0"][3]) - start
    want = current.tcp_poses(arm, log["X"], rows[i0:])
    assert left.shape == want.shape and np.allclose(left, want, atol=1e-12)
    held = current.tcp_poses(arm, log["X"], rows[cut - 1:cut])[0]
    assert np.allclose(left[cut - i0:], held, atol=1e-12)  # past the cut: only the held row


def test_failure_at_row_0_holds_the_commanded_pose(monkeypatch, tmp_path, current):
    """Out of reach from row 0 of the first chunk, smoothing off (smoothing makes a first chunk's row 0 "stay where
    you are"): nothing of it is kept; the arm holds where it was commanded."""
    seen = []
    out_of_reach(monkeypatch, current, {1}, 0, seen)
    b, log = live.fake_run(monkeypatch, tmp_path, current, ["--rollout-runs", str(tmp_path / "runs"),
                                                             "--smooth-rows", "0"])
    sub = chunk_submits(b, log)
    assert log["chunk_limit"][0] == "ik" and log["chunk_cut"][0] == 0 and log["chunk_new_rows"][0] == 0
    start, rows, _ = sub[0]
    held = np.array([q for k, q in b.rows if k == int(log["chunk_k0"][0])][0])
    assert np.array_equal(rows, np.tile(held, (32, 1)))
    r = json.loads(next((tmp_path / "runs" / "rollouts").glob("policy-*.json")).read_text())
    assert "Nothing of it is kept" in r["chunks"][0]["limit"]["text"]


def test_failure_inside_the_previous_chunks_leftover_adds_nothing_new(monkeypatch, tmp_path, current):
    """Out of reach from row 2 of chunk 4, smoothing off (so rows 0-1 stay the previous chunk's): the cut comes before
    the row the chunk takes over at, so the arm goes back to row 1 and holds; nothing past the cut is sent."""
    seen = []
    out_of_reach(monkeypatch, current, {4}, 2, seen)
    b, log = live.fake_run(monkeypatch, tmp_path, current, ["--rollout-runs", str(tmp_path / "runs"),
                                                             "--smooth-rows", "0"])
    sub = chunk_submits(b, log)
    i = 3
    cut, delay = int(log["chunk_cut"][i]), int(log["chunk_delay"][i])
    assert log["chunk_limit"][i] == "ik" and log["chunk_accepted"][i] and cut == 2 < delay
    assert log["chunk_new_rows"][i] == 0
    rows = sub[i][1]
    assert np.array_equal(rows[cut:], np.tile(rows[cut - 1], (32 - cut, 1)))
    r = json.loads(next((tmp_path / "runs" / "rollouts").glob("policy-*.json")).read_text())
    text = r["chunks"][i]["limit"]["text"]
    assert "adds nothing new" in text and "goes back to row 1" in text


def test_cut_chunks_are_sent_as_before(monkeypatch, tmp_path, current):
    """With chunks cut by IK in the middle and inside the leftover, every submit_chunk is bit for bit what the script
    as committed (git HEAD) sends: only what is logged and said about a cut chunk is new."""
    head = subprocess.run(["git", "show", "HEAD:bridge/iphumi_rollout.py"], cwd=REPO, capture_output=True, text=True)
    if head.returncode != 0:
        pytest.skip("git HEAD's iphumi_rollout.py is not available")
    old = live.load_script(head.stdout, "ir_head_partial")
    extra = ["--start-speed", "0.4"] if "--start-speed" not in head.stdout else []
    runs = []
    for mod, more in ((old, []), (current, extra)):
        seen = []
        out_of_reach(monkeypatch, mod, {3, 5}, 18, seen)
        b, log = live.fake_run(monkeypatch, tmp_path, mod, ["--rollout-runs", "", *more])
        runs.append((b, log))
    (b0, l0), (b1, l1) = runs
    assert list(l0["chunk_limit"]) == list(l1["chunk_limit"]) and "ik" in list(l1["chunk_limit"])
    assert len(b0.submits) == len(b1.submits) > 5
    for (s0, r0, a0), (s1, r1, a1) in zip(b0.submits, b1.submits):
        assert s0 == s1 and a0 == a1 and np.array_equal(r0, r1)


# ------------------------------------------------------------------ the move to the start pose


def ramp(bridge):
    return bridge.submits[0][1]  # the move to --start-q is the first thing submitted


def test_start_move_runs_at_start_speed(monkeypatch, tmp_path, current):
    """--start-speed is the peak joint speed of the minimum-jerk move to --start-q (default 0.6 rad/s), and is saved.
    Faster means fewer rows to the same pose."""
    hz, lengths = 20.0, []
    for speed in (None, 0.4, 0.9):
        extra = ["--rollout-runs", "", "--start-q=0.4,1.0,0.8,-0.3,0,0"]  # 0.4 rad from where the fake arm starts
        extra += [] if speed is None else ["--start-speed", str(speed)]
        b, log = live.fake_run(monkeypatch, tmp_path, current, extra)
        rows = ramp(b)
        peak = float(np.abs(np.diff(np.vstack([b.rows[0][1], rows]), axis=0)[:, :6]).max() * hz)
        want = 0.6 if speed is None else speed
        assert peak <= want + 1e-9 and peak > 0.95 * want
        assert np.allclose(rows[-1, :6], [0.4, 1.0, 0.8, -0.3, 0, 0])
        lengths.append(len(rows))
        assert float(log["run_start_speed"]) == want and json.loads(str(log["run_args"]))["start_speed"] == want
    assert lengths[2] < lengths[0] < lengths[1]


def test_start_speed_above_the_bridges_limit_is_refused(monkeypatch, tmp_path, current):
    """The fake bridge's joints may move 1 rad/s: 1.5 is refused before anything is armed, and so is 0."""
    for bad in ("1.5", "0"):
        with pytest.raises(SystemExit, match="start-speed"):
            live.fake_run(monkeypatch, tmp_path, current, ["--rollout-runs", "", "--start-speed", bad])
        monkeypatch.undo()


def test_step_mode_plays_a_cut_chunk_as_full_speed_does(monkeypatch, tmp_path, current):
    """--step-mode with IK failing mid-chunk: the same chunks are cut at the same rows, and the target at every
    policy step is the one full speed plays."""
    logs = []
    for extra, lines in (([], None), (["--step-mode"], ["1", "5", "10"] * 200)):
        out_of_reach(monkeypatch, current, {3, 4}, 20, [])
        b, log = live.fake_run(monkeypatch, tmp_path, current, ["--rollout-runs", "", *extra], lines=lines, seed=2)
        logs.append((b, log))
    (b_full, l_full), (b_step, l_step) = logs
    n = 6
    assert list(l_step["chunk_cut"][:n]) == list(l_full["chunk_cut"][:n]) and "ik" in list(l_step["chunk_limit"][:n])
    assert list(l_step["chunk_new_rows"][:n]) == list(l_full["chunk_new_rows"][:n])
    full, step = live.played_by_policy_step(b_full, l_full), live.played_by_policy_step(b_step, l_step)
    common = [t for t in step if t in full and t >= int(l_full["chunk_land"][0] - l_full["chunk_k0"][0])]
    assert len(common) > 40
    assert max(float(np.abs(step[t] - full[t]).max()) for t in common) <= 1e-9
