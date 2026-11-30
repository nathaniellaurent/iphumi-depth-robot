"""iphumi_rollout.py: the frame, width and time conversions between an iPhUMI policy and the bridge.

    python -m pytest bridge/test_iphumi_rollout.py -q        (needs mujoco, mink and i2rt; no bridge, no policy)
"""

import sys
from pathlib import Path

import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iphumi_rollout as ir  # noqa: E402
from yam_console import decode as dc  # noqa: E402
from yam_console import kinematics_core as kc  # noqa: E402
from yam_console.handheld import arm_site_pose  # noqa: E402

# the training data's calibration (training/configs/gripper_calibration.yaml, and every dataset's meta/iphumi.json)
TCP_IN_ARKIT = np.array([[1, 0, 0, 0], [0, -0.9397, 0.3420, -0.0612], [0, -0.3420, -0.9397, -0.1605], [0, 0, 0, 1.0]])


@pytest.fixture(scope="module")
def arm():
    return kc.load_arm(end_effector="umi_phone_plate_20deg")


@pytest.fixture(scope="module")
def X(arm):
    return ir.tcp_in_site(arm, TCP_IN_ARKIT)


def test_tcp_is_the_grasp_site_turned_a_quarter(X):
    """The handheld's camera-to-TCP calibration lands on the arm's own grasp site: same point to 3 mm."""
    assert np.allclose(X[:3, :3] @ X[:3, :3].T, np.eye(3), atol=1e-12)
    assert np.allclose(X[:3, :3], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-3)
    assert np.linalg.norm(X[:3, 3]) < 0.003


def test_tcp_axes_in_the_grip_frame(arm, X):
    """Dataset TCP: x to the right finger, y down, z out along the fingers. grip_frame: +x right finger, +y along
    the fingers, +z up. So x -> +x, y -> -z, z -> +y."""
    q = kc.home_q(arm)
    arm.set_q(q)
    R = (np.linalg.inv(arm_site_pose(arm, dc.GRIP_SITE)) @ kc.fk(arm, q) @ X)[:3, :3]
    assert np.allclose(R, [[1, 0, 0], [0, 0, 1], [0, -1, 0]], atol=1e-3)


def test_relative_actions_ignore_the_world_frame_but_not_the_tcp_frame(arm, X):
    rng = np.random.default_rng(0)
    qs = kc.home_q(arm) + np.linspace(0, 1, 5)[:, None] * np.array([0.3, -0.2, 0.25, 0.3, -0.25, 0.4])
    T = ir.tcp_poses(arm, X, qs)
    rel = np.linalg.inv(T[0]) @ T
    W = kc.make_T(kc.axis_angle_R(rng.normal(size=3), 1.0), rng.normal(size=3))  # any other world frame (ARKit's)
    assert np.allclose(np.linalg.inv((W @ T)[0]) @ (W @ T), rel, atol=1e-12)
    T_site = ir.tcp_poses(arm, np.eye(4), qs)  # the same motion described with the grasp site as the TCP
    assert not np.allclose(np.linalg.inv(T_site[0]) @ T_site, rel, atol=1e-3)


def test_decode_with_our_X_solves_the_absolute_targets(arm, X):
    """decode(q_obs, inv(T_now) @ poses, X=X) must ask IK for poses @ inv(X) and reach them."""
    qs = kc.home_q(arm) + np.linspace(0, 1, 12)[:, None] * np.array([0.2, -0.1, 0.15, 0.2, -0.15, 0.2])
    poses = ir.tcp_poses(arm, X, qs)
    T_now = poses[0]
    dec = dc.decode(arm, np.append(qs[0], 0.5), np.linalg.inv(T_now) @ poses, X=X)
    assert dec.first_fail is None
    assert np.allclose(dec.poses, poses @ np.linalg.inv(X), atol=1e-9)
    assert np.abs(ir.tcp_poses(arm, X, dec.joints)[:, :3, 3] - poses[:, :3, 3]).max() < dc.POS_TOL_M


def test_width_map_round_trip():
    wm = ir.WidthMap(scale=0.1027 / 0.080, offset=0.0, gap_range=(-0.001, 0.094))
    c = np.linspace(0, 1, 7)
    assert np.allclose(wm.command(wm.width(c)), c)
    assert wm.command(1.0) == 1.0 and wm.command(-1.0) == 0.0  # clipped to what the gripper can do
    assert np.isclose(wm.gap(0.1027), 0.080)


def test_plan_leftover_is_everything_from_the_observation_step():
    H = 32
    joints = np.arange(H * 7, dtype=float).reshape(H, 7)
    tcp = np.tile(np.eye(4), (H, 1, 1))
    tcp[:, 0, 3] = np.arange(H)
    plan = ir.Plan(100, joints, tcp, np.arange(H) * 1e-3)
    T, w = plan.leftover(109)
    assert len(T) == H - 9 and T[0, 0, 3] == 9 and np.isclose(w[0], 9e-3)  # row 0 = the target for step 109
    assert plan.leftover(131) == (None, None) and plan.leftover(200) == (None, None)
    assert np.array_equal(plan.row(100), joints[0]) and plan.row(132) is None


def test_hold_from():
    joints = np.arange(12, dtype=float).reshape(4, 3)
    assert np.array_equal(ir.hold_from(joints, 2, np.zeros(3))[2:], [joints[1], joints[1]])
    assert np.array_equal(ir.hold_from(joints, 0, np.full(3, 7.0)), np.full((4, 3), 7.0))


def test_scripted_client_goes_out_and_back_along_its_own_axis():
    c = ir.ScriptedClient(axis="z", amplitude=0.05, period=6.0, latency=0.0)
    T0 = kc.make_T(kc.axis_angle_R(np.array([1.0, 2.0, 3.0]), 0.7), np.array([0.3, 0.1, 0.4]))
    c.tick = 500
    poses, widths = c.infer(None, T0, T0, 0.04)
    c.started(500)
    assert poses.shape == (32, 4, 4) and np.allclose(poses[0], T0) and np.allclose(widths, 0.04)
    c.tick = 560  # 3 s later: the far point
    far = np.linalg.inv(T0) @ c.infer(None, T0, T0, 0.04)[0][0]
    assert np.allclose(far[:3, 3], [0, 0, 0.05], atol=1e-9) and np.allclose(far[:3, :3], np.eye(3))
    c.tick = 620
    assert np.allclose(c.infer(None, T0, T0, 0.04)[0][0], T0)


# ------------------------------------------------------------------ the table limit


def _lowest_brute(arm, q7):
    """Lowest z over EVERY vertex of every moving mesh, the slow way, with MuJoCo's full forward pass."""
    import mujoco

    arm.set_opening(q7[arm.n])
    arm.set_q(q7[: arm.n])
    m, d = arm.model, arm.data
    best = np.inf
    for g in range(m.ngeom):
        if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) in ir.TableGuard.SKIP:
            continue
        mesh = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
        best = min(best, (d.geom_xpos[g] + np.einsum("ij,kj->ki", d.geom_xmat[g].reshape(3, 3), v.astype(float)))[:, 2].min())
    return best


def test_table_guard_lowest_point_matches_every_vertex(arm):
    guard = ir.TableGuard(arm, table_z=0.0)
    names = {name for _, name, _ in guard.parts}
    assert {"umi tpu finger left", "umi tpu finger right", "iphone body", "phone plate mount 20deg", "link2"} <= names
    rng = np.random.default_rng(1)
    for k in range(25):
        q7 = np.append(kc.random_q(arm, rng), rng.uniform(0, 1))
        saved = arm.opening
        h, _ = guard.lowest(q7)
        assert arm.opening == saved  # the guard leaves the model's gripper opening alone
        assert abs(h - _lowest_brute(arm, q7)) < 1e-7  # the hull's lowest vertex is the mesh's lowest vertex
        arm.set_opening(saved)


def test_table_guard_follows_table_height(arm):
    q7 = np.append(kc.home_q(arm), 0.5)
    h0, part = ir.TableGuard(arm, table_z=0.0).lowest(q7)
    assert np.isclose(ir.TableGuard(arm, table_z=0.1).lowest(q7)[0], h0 - 0.1) and part


REACH_DOWN = np.array([0.0, 1.176, 1.028, -0.638, 0.0, 0.0, 0.5])  # fingers pitched 45 deg down, 14 cm above z = 0


def _descent(arm, X, depth, rows=30):
    """Joint rows for the TCP going straight down by depth (m) from REACH_DOWN, where the fingertips lead."""
    T0 = ir.tcp_poses(arm, X, REACH_DOWN[None])[0]
    poses = np.tile(T0, (rows, 1, 1))
    poses[:, 2, 3] -= np.linspace(0, depth, rows)
    dec = dc.decode(arm, REACH_DOWN, np.linalg.inv(T0) @ poses, X=X)
    assert dec.first_fail is None
    return dec.joints


def _gripper_low(guard, q):
    """Lowest point of everything but link2, whose shoulder end never moves."""
    return float(np.delete(guard.heights(q), guard.link2).min())


def test_table_guard_stops_the_first_row_that_goes_under_the_clearance(arm, X):
    """A straight 16 cm descent onto the table the arm stands on: the row before the refused one is still clear."""
    joints = _descent(arm, X, 0.16)
    guard = ir.TableGuard(arm, table_z=0.0, clearance=0.005)
    assert 0.13 < _gripper_low(guard, REACH_DOWN) < 0.15
    i, part, h = guard.first_bad(joints, REACH_DOWN)
    assert i is not None and 20 < i < 29 and h < 0.005 and "finger" in part
    assert _gripper_low(guard, joints[i - 1]) >= 0.005 > _gripper_low(guard, joints[i])
    assert _gripper_low(guard, joints[-1]) < 0  # the chunk as asked ends with the fingers through the table
    held = ir.hold_from(joints, i, REACH_DOWN)
    assert min(_gripper_low(guard, q) for q in held) >= 0.005 and guard.first_bad(held, REACH_DOWN)[0] is None
    assert ir.TableGuard(arm, table_z=-0.5).first_bad(joints, REACH_DOWN)[0] is None  # a table far below: nothing to stop


def test_table_guard_judges_each_part_on_its_own(arm, X):
    """A table above the shoulder puts link2's shoulder end under it for good. That must not hide the fingers."""
    joints = _descent(arm, X, 0.04)
    i, part, _ = ir.TableGuard(arm, table_z=0.12).first_bad(joints, REACH_DOWN)  # 2 cm under the fingertips
    assert i is not None and "finger" in part


def test_table_guard_lets_an_arm_inside_the_clearance_go_up_but_not_down(arm, X):
    down = _descent(arm, X, 0.03, rows=10)
    guard = ir.TableGuard(arm, table_z=_gripper_low(ir.TableGuard(arm), REACH_DOWN) - 0.002, clearance=0.005)  # 2 mm clear
    T0 = ir.tcp_poses(arm, X, REACH_DOWN[None])[0]
    up = np.tile(T0, (10, 1, 1))
    up[:, 2, 3] += np.linspace(0, 0.03, 10)
    q_up = dc.decode(arm, REACH_DOWN, np.linalg.inv(T0) @ up, X=X).joints
    assert guard.first_bad(q_up, REACH_DOWN)[0] is None
    assert guard.first_bad(down, REACH_DOWN)[0] == 1  # row 0 is where the arm already is; any lower is refused


def test_table_guard_floor_never_comes_down(arm, X):
    """The real arm hangs a little under its target. Being told a lower pose is "now" must not lower the floor,
    or a hold would sink by the sag on every chunk."""
    down = _descent(arm, X, 0.004, rows=5)  # 0, 1, 2, 3, 4 mm lower
    guard = ir.TableGuard(arm, table_z=_gripper_low(ir.TableGuard(arm), REACH_DOWN) - 0.002, clearance=0.005)
    assert guard.first_bad(down[:1], down[0])[0] is None  # commanded here, 2 mm clear: this is the floor
    for sagged in down[1:]:  # "now" reported 1, 2, 3 mm lower than that
        assert guard.first_bad(down[1:2], sagged)[0] == 0  # 1 mm under the floor is still refused
    # ... and once the arm has been commanded up and out, the way back in is closed
    T0 = ir.tcp_poses(arm, X, REACH_DOWN[None])[0]
    T_up = T0.copy()
    T_up[2, 3] += 0.02
    q_up = dc.decode(arm, REACH_DOWN, np.linalg.inv(T0) @ T_up[None], X=X).joints[0]
    assert guard.first_bad(down[:1], q_up)[0] == 0  # the start pose itself (2 mm clear) is now under the 5 mm floor


def test_hold_at_row_zero_keeps_the_commanded_pose():
    joints = np.arange(12, dtype=float).reshape(4, 3)
    q_cmd = np.array([9.0, 9.0, 9.0])
    assert np.array_equal(ir.hold_from(joints, 0, q_cmd), np.tile(q_cmd, (4, 1)))


# ------------------------------------------------------------------ smoothing and speed


def _noisy_chunk(rng, H=32, noise_m=0.007, noise_deg=1.0):
    """A straight 16 cm move with a 40 deg turn, plus the scatter the real policy shows: (clean, noisy) [H,4,4]."""
    k = np.linspace(0, 1, H)
    clean = np.tile(np.eye(4), (H, 1, 1))
    clean[:, :3, 3] = k[:, None] * np.array([0.02, 0.06, 0.15])
    noisy = clean.copy()
    for i in range(H):
        clean[i, :3, :3] = kc.axis_angle_R(np.array([1.0, 0.0, 0.0]), np.radians(40) * k[i])
        jitter = kc.axis_angle_R(rng.normal(size=3), np.radians(noise_deg) * abs(rng.normal()))
        noisy[i, :3, :3] = clean[i, :3, :3] @ jitter
        noisy[i, :3, 3] = clean[i, :3, 3] + rng.normal(size=3) * noise_m
    return clean, noisy


def _path_len(T):
    return float(np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1).sum())


def test_smoothing_takes_out_the_noise_and_keeps_the_move():
    rng = np.random.default_rng(0)
    clean, noisy = _noisy_chunk(rng)
    w = np.linspace(0.09, 0.02, 32) + rng.normal(size=32) * 0.002
    T, ws = ir.smooth_chunk(noisy, w, window=9)
    err = lambda A: np.linalg.norm(A[:, :3, 3] - clean[:, :3, 3], axis=1)  # noqa: E731
    assert np.median(err(T)) < 0.65 * np.median(err(noisy))  # closer to the move that was meant (about half the scatter)
    assert _path_len(noisy) > 2.0 * _path_len(clean) and _path_len(T) < 1.4 * _path_len(clean)  # the zigzag is gone
    assert np.allclose(T[:, :3, :3] @ np.swapaxes(T[:, :3, :3], 1, 2), np.eye(3), atol=1e-9)  # still rotations
    assert np.abs(np.diff(ws, n=2)).max() < np.abs(np.diff(w, n=2)).max()
    same, _ = ir.smooth_chunk(clean, w, window=9)  # a clean straight move with a steady turn is left as it is
    assert np.abs(same[:, :3, 3] - clean[:, :3, 3]).max() < 1e-9


def test_smoothing_keeps_the_committed_rows_and_joins_them_without_a_step():
    rng = np.random.default_rng(1)
    clean, noisy = _noisy_chunk(rng)
    w = np.full(32, 0.05)
    d = 7
    pinned = clean[:d].copy()
    pinned[:, :3, 3] += np.array([0.004, -0.003, 0.002])  # the old plan sits a few mm from the new chunk's rows
    T, ws = ir.smooth_chunk(noisy, w, pinned, np.full(d, 0.06), window=9)
    assert np.allclose(T[:d], pinned, atol=1e-9) and np.allclose(ws[:d], 0.06)  # exactly what the arm is already doing
    steps = np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1)
    assert steps[d - 1] < 2.0 * np.median(steps)  # no jump where the new rows take over
    # nothing playing: one pinned row, "stay", so the path starts at the arm
    T0, _ = ir.smooth_chunk(noisy, w, np.eye(4)[None], w[:1], window=9)
    assert np.allclose(T0[0], np.eye(4), atol=1e-9)
    assert np.linalg.norm(T0[1, :3, 3]) < 0.012


def test_smoothing_can_be_switched_off():
    rng = np.random.default_rng(2)
    _, noisy = _noisy_chunk(rng)
    T, w = ir.smooth_chunk(noisy, np.zeros(32), window=0)
    assert np.array_equal(T, noisy)


def test_fit_to_speed_slows_only_where_needed_and_stays_on_the_path():
    lim = np.full(6, 0.05)  # the bridge's default: 1 rad/s at 20 Hz
    q = np.zeros((32, 7))
    q[:, 0] = np.concatenate([np.linspace(0, 0.2, 8), 0.2 + np.linspace(0.12, 2.88, 24)])  # 0.029 then 0.12 rad per row
    q[:, 6] = np.linspace(0.8, 0.1, 32)
    out, t = ir.fit_to_speed(q, lim, 6)
    assert np.abs(np.diff(out[:, :6], axis=0)).max() <= 0.05 + 1e-9  # nothing over the limit any more
    assert np.allclose(out[:8], q[:8])  # the slow rows keep their timing
    assert np.isclose(t[7], 7.0) and t[-1] > 31  # and the fast ones take longer than the chunk has
    assert out[-1, 0] < q[-1, 0]  # so the chunk ends before the end of what was asked
    # every new row lies on the old joint path (same points, later): joint 0 and the gripper stay in step
    assert np.allclose(np.interp(out[:, 0], q[:, 0], q[:, 6]), out[:, 6], atol=1e-9)
    same, t2 = ir.fit_to_speed(q[:8], lim, 6)
    assert np.array_equal(same, q[:8]) and np.isclose(t2[-1], 7.0)  # already slow enough: untouched


def test_fit_to_speed_ignores_the_gripper():
    q = np.zeros((10, 7))
    q[:, 6] = np.linspace(0, 1, 10)  # the gripper snapping open: the bridge limits that itself
    out, t = ir.fit_to_speed(q, np.full(6, 0.05), 6)
    assert np.array_equal(out, q) and np.isclose(t[-1], 9.0)


def test_plan_progress_counts_a_slowed_row_for_less():
    """The policy's clock: a chunk played at half speed advances it by half a step per bridge step, and a chunk
    that has run out (or is holding) stops it."""
    H = 8
    joints, tcp = np.zeros((H, 7)), np.tile(np.eye(4), (H, 1, 1))
    slowed = ir.Plan(100, joints, tcp, np.zeros(H), tau=np.arange(H) / 2.0, p0=10.0)
    assert slowed.progress(100) == 10.0
    assert slowed.progress(104) == 12.0
    assert slowed.progress(500) == 13.5  # past the last row: no further progress
    assert slowed.progress(90) == 10.0  # before row 0
    plain = ir.Plan(100, joints, tcp, np.zeros(H))
    assert plain.progress(103) == 3.0


# Stand-ins for the USB reader process: the same pipe protocol, no phone and no pypeertalk.
FAKE_READER = r"""
import os, struct, sys, time
import cv2, numpy as np
out = os.fdopen(int(sys.argv[1]), "wb")
frames = int(os.environ.get("FAKE_FRAMES", "100000"))
for i in range(frames):
    jpg = cv2.imencode(".jpg", np.full((720, 960, 3), i % 200, np.uint8))[1].tobytes()
    out.write(struct.pack("<I", len(jpg)) + jpg)
    out.flush()
    time.sleep(0.02)
time.sleep(60)  # a stream that has gone quiet, with the reader still there
"""


def _fake_camera(monkeypatch, frames, wait=8.0):
    import sys

    monkeypatch.setenv("FAKE_FRAMES", str(frames))
    monkeypatch.setattr(ir.IphumiUsbCamera, "NEEDS", None)
    monkeypatch.setattr(ir.IphumiUsbCamera, "READER", [sys.executable, "-u", "-c", FAKE_READER])
    return ir.IphumiUsbCamera(wait=wait, log=lambda *_: None)


def test_iphumi_usb_camera_reads_the_readers_jpeg_stream(monkeypatch):
    """Frames from the reader process come out as the newest BGR frame, and the main thread keeps its speed."""
    import time

    cam = _fake_camera(monkeypatch, 100000)
    try:
        ok, a = cam.read()
        assert ok and a.shape == (720, 960, 3) and a.dtype == np.uint8
        time.sleep(0.3)
        ok, b = cam.read()
        assert ok and int(b[0, 0, 0]) != int(a[0, 0, 0])  # a later frame, not the first one again
        n0, t0 = cam.frames, time.monotonic()
        time.sleep(0.5)
        assert (cam.frames - n0) / (time.monotonic() - t0) > 20  # about 50 a second arrive
    finally:
        cam.release()
    assert cam._proc.poll() is not None  # the reader process is gone


def test_iphumi_usb_camera_never_returns_an_old_picture(monkeypatch):
    """A stream that stops gives (False, None) within a few seconds, even though the reader is still running."""
    import time

    cam = _fake_camera(monkeypatch, 15)
    try:
        monkeypatch.setattr(ir.IphumiUsbCamera, "FRESH_S", 0.05)
        time.sleep(1.0)
        t = time.monotonic()
        ok, c = cam.read()
        assert not ok and c is None and time.monotonic() - t < 3.0
    finally:
        cam.release()
    assert cam._proc.poll() is not None


def test_iphumi_usb_camera_says_what_to_do_when_no_frame_comes(monkeypatch):
    with pytest.raises(RuntimeError, match="Deployment screen"):
        _fake_camera(monkeypatch, 0, wait=3.0)


def test_iphumi_usb_camera_new_frames_only_waits_for_an_unseen_frame(monkeypatch):
    """For bridge/camera_stream.py, whose loop runs once per frame: two reads never return the same frame."""
    import sys

    monkeypatch.setenv("FAKE_FRAMES", "100000")
    monkeypatch.setattr(ir.IphumiUsbCamera, "NEEDS", None)
    monkeypatch.setattr(ir.IphumiUsbCamera, "READER", [sys.executable, "-u", "-c", FAKE_READER])
    cam = ir.IphumiUsbCamera(wait=8.0, log=lambda *_: None, new_frames_only=True)
    try:
        seen = [int(cam.read()[1][0, 0, 0]) for _ in range(5)]
        assert len(set(seen)) == 5 and cam.width == 960 and cam.height == 720
    finally:
        cam.release()


def test_camera_preview_feeds_the_console_at_its_camera_feeds_rate(monkeypatch):
    """While a rollout holds the phone, CameraPreview sends what the console's own camera feed would: the camera
    "iphone", 480 px wide, about 15 a second, tagged with the bridge step counted on from the loop's last one."""
    import time

    sys_path = str(Path(ir.__file__).resolve().parent)
    assert sys_path in sys.path
    from telemetry_client import encode_jpeg

    sent = []

    class Tel:
        def frame(self, camera, obs_step, jpeg, width=0, height=0, t_capture=None):
            sent.append((camera, obs_step, jpeg[1], jpeg[2]))

    cam = _fake_camera(monkeypatch, 100000)
    try:
        prev = ir.CameraPreview(cam, Tel(), encode_jpeg, hz=20.0)
        time.sleep(0.5)
        assert sent and all(s[1] == 0 for s in sent)  # no step known yet
        prev.step(1000)
        time.sleep(1.0)
        prev.stop()
    finally:
        cam.release()
    assert {s[0] for s in sent} == {"iphone"} and {s[2] for s in sent} == {480} and {s[3] for s in sent} == {360}
    assert 15 <= len(sent) <= 28  # 1.5 s at 15 a second
    assert 1015 <= sent[-1][1] <= 1021  # one second on from step 1000 at 20 steps a second


def test_console_start_camera_can_mean_the_iphumi_app():
    from yam_console import camera_launcher as cl

    args = cl.stream_args(11500, "127.0.0.1:11400", "iphumi")
    assert args[-2:] == ["--camera", "iphumi"] and "--record-control" in args and "--name" not in args
    assert cl.stream_args(11500, "", "iphone")[-2] != "--camera"  # the Continuity camera is still the default route
    with pytest.raises(ValueError):
        cl.stream_args(11500, "", "webcam")


def test_table_guard_counts_how_far_the_real_arm_sits_under_its_command(arm, X):
    """The first hardware run: the elbow rested 0.04 rad short of its target and the fingers 19 mm under the commanded
    pose. A descent that is clear as commanded must stop earlier once the arm is measured that far under it; with
    the arm on its command nothing changes; and an arm that sags may still hold where it is and go up."""
    joints = _descent(arm, X, 0.16)
    plain = ir.TableGuard(arm, table_z=0.0, clearance=0.005)
    i_cmd = plain.first_bad(joints, REACH_DOWN)[0]
    same = ir.TableGuard(arm, table_z=0.0, clearance=0.005)
    assert same.first_bad(joints, REACH_DOWN, REACH_DOWN.copy())[0] == i_cmd  # no error: the same answer

    sagged = REACH_DOWN.copy()
    sagged[2] -= 0.04  # the elbow short of its target, as measured on the arm
    drop = _gripper_low(plain, REACH_DOWN) - _gripper_low(plain, sagged)
    assert 0.008 < drop < 0.04  # the fingers sit one to four centimetres under the commanded pose
    guard = ir.TableGuard(arm, table_z=0.0, clearance=0.005)
    i, part, h = guard.first_bad(joints, REACH_DOWN, sagged)
    assert i is not None and i < i_cmd and "really sits" in part and h < 0.005
    low = min(_gripper_low(guard, q + (sagged - REACH_DOWN)) for q in joints[:i])
    assert low >= 0.005 - 3e-4  # every row before it keeps the sagging arm clear of the table

    # Already under the clearance in fact, though clear as commanded: holding and going up are allowed, down is not.
    tz = _gripper_low(ir.TableGuard(arm), sagged) - 0.002  # the sagging fingers are 2 mm above this table
    guard = ir.TableGuard(arm, table_z=tz, clearance=0.005)
    hold = np.tile(REACH_DOWN, (3, 1))
    assert guard.first_bad(hold, REACH_DOWN, sagged)[0] is None
    assert guard.first_bad(_descent(arm, X, 0.01, rows=5), REACH_DOWN, sagged)[0] == 1


def _follow(sent, band):
    """Joints with dry friction under the bridge's position loop: each stays put until its target is more than
    ``band`` (friction / kp, rad) away, then trails it by that much. Returns where they are after every row."""
    q = sent[0].copy()
    out = []
    for target in sent:
        q = np.clip(q, target - band, target + band)
        out.append(q.copy())
    return np.array(out)


BAND = np.array([0.0, 0.0087, 0.0194, 0.0071, 0.0, 0.0])  # friction / kp measured on the arm, 24 Nov


def _approach_and_lift():
    """The first real grasp, as joint rows: shoulder and elbow sweep out 1.5 and 1.3 rad, rest, and come 0.9 back."""
    def ramp(k):
        s = np.clip(np.arange(k) / (k - 15.0), 0, 1)
        return 10 * s**3 - 15 * s**4 + 6 * s**5
    out, back = ramp(60), ramp(50)
    plan = np.zeros((110, 7))
    plan[:60, 1], plan[:60, 2], plan[:60, 3] = 0.445 + 1.53 * out, 0.14 + 1.26 * out, 0.096 - 0.56 * out
    plan[60:, 1], plan[60:, 2], plan[60:, 3] = 1.975 - 0.9 * back, 1.40 - 0.9 * back, -0.464 + 0.9 * back
    plan[:, 6] = 0.8
    return plan


def test_track_comp_lands_a_joint_with_friction_on_its_plan():
    """Without it each joint stops its whole friction band short, at the bottom of the descent and again at the top
    of the lift. With the push at 80% of the band it stops within a fifth of the band of the plan, both times."""
    n, hz = 6, 20.0
    plan = _approach_and_lift()
    plain = _follow(plan[:, :n], BAND)
    sent, u = ir.track_comp(plan, np.zeros(n), 0.8 * BAND, np.zeros(n), hz, n)
    comp = _follow(sent[:, :n], BAND)
    for row in (59, 109):  # at rest after the descent, and after the lift
        short = np.abs(plan[row, :n] - plain[row])
        left = np.abs(plan[row, :n] - comp[row])
        assert np.allclose(short[1:4], BAND[1:4], atol=1e-4)
        assert np.all(left[1:4] <= 0.2 * BAND[1:4] + 1e-4)
    assert np.array_equal(sent[:, n], plan[:, n])  # the gripper is not touched
    assert np.all(np.abs(u) <= 0.8 * BAND + 1e-12)
    assert np.allclose(u[59, 1:3], 0.8 * BAND[1:3]) and np.allclose(u[109, 1:3], -0.8 * BAND[1:3])  # it stays pushed
    # A joint resting on its plan is not moved by the push that is left on it: the push is less than the friction.
    still = np.tile(plan[59], (20, 1))
    sent2, _ = ir.track_comp(still, u[59], 0.8 * BAND, np.zeros(n), hz, n)
    assert np.allclose(_follow(np.vstack([comp[59], sent2[:, :n]]), BAND)[-1], comp[59])


def test_track_comp_carries_on_across_chunks():
    """Two chunks cut from one plan, the second starting from the first one's push at that row, send the same rows
    as the plan compensated in one piece."""
    n, hz = 6, 20.0
    plan = _approach_and_lift()
    whole, u = ir.track_comp(plan, np.zeros(n), 0.8 * BAND, np.zeros(n), hz, n)
    second, u2 = ir.track_comp(plan[40:], u[40], 0.8 * BAND, np.zeros(n), hz, n)
    assert np.allclose(second, whole[40:]) and np.allclose(u2, u[40:])


def test_track_comp_lead_moves_the_target_ahead_in_time():
    n, hz = 6, 20.0
    plan = np.zeros((40, n + 1))
    plan[:, 3] = -0.9 * np.arange(40) / hz  # the wrist turning at -0.9 rad/s, as in the real approach
    sent, u = ir.track_comp(plan, np.zeros(n), np.zeros(n), np.array([0, 0, 0, 0.04, 0, 0.0]), hz, n)
    assert np.allclose(sent[5:35, 3] - plan[5:35, 3], -0.9 * 0.04)  # 0.036 rad further along, the lag seen on the arm
    assert np.allclose(sent[:, [0, 1, 2, 4, 5, 6]], plan[:, [0, 1, 2, 4, 5, 6]]) and not u.any()


def test_plan_remembers_how_far_the_sent_rows_run_ahead():
    H = 6
    joints = np.zeros((H, 7))
    joints[:, 2] = np.linspace(0, 0.1, H)
    sent, u = ir.track_comp(joints, np.zeros(6), 0.8 * BAND, np.zeros(6), 20.0, 6)
    plan = ir.Plan(100, joints, np.tile(np.eye(4), (H, 1, 1)), np.zeros(H), push=u, sent=sent)
    assert np.allclose(plan.at(103, "push"), u[3]) and np.allclose(plan.at(103, "ahead"), sent[3] - joints[3])
    assert np.allclose(plan.at(999, "push"), u[-1]) and np.allclose(plan.at(50, "push"), u[0])  # held at the ends
    assert ir.Plan(100, joints, np.tile(np.eye(4), (H, 1, 1)), np.zeros(H)).at(103, "push") is None


def test_camera_preview_records_the_view_with_the_step_of_every_frame(tmp_path):
    import cv2

    class Cam:
        shared = True

        def read(self):
            return True, np.full((240, 320, 3), 90, np.uint8)

    path = str(tmp_path / "view.mp4")
    pv = ir.CameraPreview(Cam(), None, None, hz=20.0, fps=30.0, record=path)
    pv.step(500)
    pv.note = "gripper cmd 0.80"
    time.sleep(1.0)
    pv.stop()
    assert len(pv.steps) >= 3 and pv.steps[-1] >= 500
    cap = cv2.VideoCapture(path)
    ok, frame = cap.read()
    assert ok and frame.shape == (264, 320, 3)  # the picture as it came, and a 24-pixel strip of text under it
    assert abs(int(frame[100, 100, 0]) - 90) < 12 and frame[250].max() > 100
