"""episodes.py: a LeRobot dataset's episodes by number, and one rolled out from a given arm pose.

    .venv-lerobot/bin/python -m pytest yam_console/test_episodes.py -q      (needs pandas and pyarrow)
"""

import json

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from yam_console import decode as dc  # noqa: E402
from yam_console import episodes as ep  # noqa: E402
from yam_console import kinematics_core as kc  # noqa: E402
from yam_console import mock_rollout as mr  # noqa: E402
from yam_console import rerun as rr  # noqa: E402

EE = "umi_phone_plate_20deg"
# the training data's calibration (training/configs/gripper_calibration.yaml, and every dataset's meta/iphumi.json)
TCP_IN_ARKIT = [[1, 0, 0, 0], [0, -0.9397, 0.3420, -0.0612], [0, -0.3420, -0.9397, -0.1605], [0, 0, 0, 1.0]]
REACH_DOWN = np.array([0.0, 1.176, 1.028, -0.638, 0.0, 0.0, 0.5])  # fingers pitched 45 deg down, 14 cm above z = 0


@pytest.fixture(scope="module")
def arm():
    return kc.load_arm(end_effector=EE)


def actions(T: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Poses and widths as the dataset stores them: [p, R row 0, R row 1, width]."""
    return np.concatenate([T[:, :3, 3], T[:, 0, :3], T[:, 1, :3], np.asarray(width)[:, None]], axis=1).astype(np.float32)


def demo(n: int, move: np.ndarray, world: np.ndarray = np.eye(4)) -> np.ndarray:
    """A demonstration of n ticks: the TCP sliding by ``move`` (metres, in its own frame: x right, y down, z forward),
    smoothly out, recorded in some world frame."""
    s = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, 3] = s[:, None] * np.asarray(move, dtype=float)
    return world @ T


@pytest.fixture
def dataset(tmp_path):
    """Two episodes (40 and 60 ticks at 20 Hz) in a LeRobot folder, with the training data's meta."""
    world = kc.make_T(kc.axis_angle_R(np.array([1.0, 2.0, 3.0]), 0.8), np.array([1.0, -2.0, 0.5]))
    rows = []
    for i, (n, move) in enumerate([(40, [0, 0, 0.05]), (60, [0.03, 0, 0.08])]):
        a = actions(demo(n, move, world), np.linspace(0.097, 0.02, n))
        rows += [{"episode_index": i, "action": a[k]} for k in range(n)]
    (tmp_path / "data" / "chunk-000").mkdir(parents=True)
    (tmp_path / "meta").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "data" / "chunk-000" / "file-000.parquet")
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"fps": 20}))
    (tmp_path / "meta" / "iphumi.json").write_text(json.dumps({
        "tcp_pose_in_arkit_frame": TCP_IN_ARKIT, "K_depth_by_demo": {"2026-11-21T19-52-09.361Z_1_first_demonstration": 0, "2026-11-21T19-53-37.184Z_2_second_demonstration": 0}}))
    return tmp_path


def test_listing_numbers_every_episode(dataset, tmp_path):
    out = ep.listing(dataset)
    assert out["error"] == "" and out["dataset"] == dataset.name
    assert [(e["index"], e["steps"], e["duration_s"]) for e in out["episodes"]] == [(0, 40, 2.0), (1, 60, 3.0)]
    assert out["episodes"][1]["name"].endswith("second_demonstration")


def test_listing_says_why_there_is_nothing(tmp_path):
    out = ep.listing(tmp_path / "nowhere")
    assert out["episodes"] == [] and "--episodes" in out["error"]


def test_poses_use_the_first_two_rows_of_R():
    R = kc.axis_angle_R(np.array([0.3, -1.0, 0.5]), 1.1)
    T = kc.make_T(R, np.array([0.1, 0.2, 0.3]))
    np.testing.assert_allclose(ep.poses_from_actions(actions(T[None], np.array([0.05])))[0], T, atol=1e-6)
    assert not np.allclose(R, R.T)  # rows and columns differ for this rotation, so the test can tell them apart


def test_rollout_is_the_demonstrations_motion_from_the_start_pose(arm):
    """5 cm out along the TCP's own forward axis, wherever and however the demonstration was recorded."""
    import iphumi_rollout as ir

    q0 = np.append(kc.home_q(arm), 0.5)
    T = demo(40, [0, 0, 0.05], kc.make_T(kc.axis_angle_R(np.array([0.0, 1.0, 0.2]), 2.0), np.array([3.0, 1.0, -1.0])))
    out = ep.build(arm, q0, T, np.full(40, 0.05), np.array(TCP_IN_ARKIT))
    X = ir.tcp_in_site(arm, np.array(TCP_IN_ARKIT))
    q = np.asarray(out["measured"])
    assert q.shape == (40, 7) and out["steps"] == 40 and len(out["chunks"]) == 5 and out["H"] == 32 and out["s"] == 8
    np.testing.assert_allclose(q[0, :6], q0[:6], atol=1e-4)  # it starts where the arm is
    rel = np.linalg.inv(ir.tcp_poses(arm, X, q[:1])[0]) @ ir.tcp_poses(arm, X, q)
    want = np.linalg.inv(T[0]) @ T
    assert np.abs(rel[:, :3, 3] - want[:, :3, 3]).max() < 2e-3  # 1 mm of IK tolerance per chunk, 5 chunks
    assert abs(rel[-1, 2, 3] - 0.05) < 2e-3 and np.abs(rel[-1, :2, 3]).max() < 2e-3
    e = out["episode"]
    assert e["limits"] == {"table": 0, "reach": 0, "ik": 0} and e["followed"] == 1.0 and e["first_limit"] is None
    # The same file format as mock_rollout.py's, so the Policy tab and rerun.py read it unchanged.
    assert {"id", "obs_step", "d", "land_step", "infer_ms", "q", "grip", "grip_raw", "achieved", "weights", "ik_ok", "ghosts"} <= set(out["chunks"][0])
    assert len(out["solid"]) == 40 and len(out["solid"][0]) == out["geoms"] and len(out["chunks"][0]["ghosts"]) == 32
    np.testing.assert_allclose(rr.commanded(out), q, atol=1e-4)  # what the arm re-runs is what the file shows
    # the gripper follows the demonstration's width through the width map
    assert np.allclose(q[:, 6], ir.WidthMap(ep.WIDTH_OPEN / ep.HAND_GAP_OPEN, 0.0, dc.arm_gap_range(arm)).command(0.05), atol=1e-4)


def test_table_limit_stops_a_descent_and_is_recorded(arm):
    """16 cm straight down from 14 cm above the table: the chunk that would go through it stops and says why."""
    import iphumi_rollout as ir

    X = ir.tcp_in_site(arm, np.array(TCP_IN_ARKIT))
    T0 = ir.tcp_poses(arm, X, REACH_DOWN[None])[0]
    T = np.tile(T0, (60, 1, 1))
    T[:, 2, 3] -= np.linspace(0, 0.16, 60)  # recorded in the arm's own base frame, for a descent along gravity
    out = ep.build(arm, REACH_DOWN, T, np.full(60, 0.05), np.array(TCP_IN_ARKIT))
    e = out["episode"]
    assert e["limits"]["table"] >= 1 and e["first_limit"]["kind"] == "table" and "Table limit" in e["first_limit"]["text"]
    assert 0.5 < e["followed"] < 1.0
    guard = ir.TableGuard(arm, 0.0, 0.010)
    low = min(float(np.delete(guard.heights(q), guard.link2).min()) for q in np.asarray(out["measured"]))
    assert 0.010 - 2e-4 <= low < 0.02  # it went down to the limit and no further
    c = next(c for c in out["chunks"] if c["limit"])
    assert c["ik_ok"][c["limit"]["row"] - 1] and not c["ik_ok"][c["limit"]["row"]] and c["limit"]["step"] == c["obs_step"] + c["limit"]["row"]
    np.testing.assert_allclose(c["q"][c["limit"]["row"]], c["q"][-1])  # held from there on


def test_rollout_writes_a_run_the_console_lists(dataset, tmp_path, monkeypatch, arm):
    monkeypatch.setattr(mr, "ROLLOUTS", tmp_path / "runs" / "rollouts")
    s = ep.rollout(1, np.append(kc.home_q(arm), 0.5), EE, "arm", root=dataset)
    assert s["kind"] == "episode" and s["episode"] == 1 and s["id"].startswith("ep001-") and s["steps"] == 60
    assert s["demo"] == f"{dataset.name} episode 001" and "from the arm's pose" in s["note"] and s["ik_failed"] == 0
    run = json.loads((tmp_path / "runs" / "rollouts" / f"{s['id']}.json").read_text())
    assert run["summary"] == s and run["episode"]["name"].endswith("second_demonstration") and run["end_effector"] == EE
    assert json.loads((tmp_path / "runs" / "rollouts" / "index.json").read_text())[0]["id"] == s["id"]
    assert rr.path_from_rollout(run, s["id"], "run").n == 60  # rerun.py takes it as it is
    assert "100% of the demonstration followed" in ep.describe(s)
    with pytest.raises(ValueError, match="no episode 7"):
        ep.rollout(7, kc.home_q(arm), EE, root=dataset)


def test_session_start_pose_is_the_arm_when_connected():
    from yam_console.arm_link import LinkState
    from yam_console.session import Session

    s = Session(end_effector=EE)
    q, where = s.start_pose()
    assert where == "model" and np.allclose(q[:6], s.q) and q[6] == 1.0
    target = np.array([0.0, 0.3, 0.5, -0.4, 0.0, -0.07, 0.25])
    s.link.snapshot = lambda: LinkState(connected=True, target=target, joint_pos=target - 0.01)
    q, where = s.start_pose()
    assert where == "arm" and np.allclose(q, target)  # where the bridge holds it, not where it hangs


def test_server_lists_and_rolls_out(dataset, tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from yam_console import server
    from yam_console.session import Session

    monkeypatch.setattr(mr, "ROLLOUTS", tmp_path / "runs" / "rollouts")
    monkeypatch.setattr(ep, "DATASET", dataset)
    session = Session(end_effector=EE)
    c = TestClient(server.create_app(session))
    assert [e["index"] for e in c.get("/api/episodes").json()["episodes"]] == [0, 1]
    r = c.post("/api/episodes/rollout", json={"episode": 0})
    assert r.status_code == 200 and r.json()["kind"] == "episode" and r.json()["followed"] == 1.0
    assert (tmp_path / "runs" / "rollouts" / f"{r.json()['id']}.json").is_file()
    session.tick()
    assert session.rerun.speed == "fit"  # the re-run is set to the speed that fits the bridge's limit
    assert c.post("/api/episodes/rollout", json={"episode": 9}).status_code == 400
