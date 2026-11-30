"""replay.py on a synthetic IphUMI recording: parsing, the camera -> grip conversion, windows and decoding."""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from yam_console import decode as dc
from yam_console import handheld as hh
from yam_console import kinematics_core as kc
from yam_console import replay as rp

EE = "umi_phone_plate_20deg"
HANDHELD = hh.HANDHELD_FOR[EE]


def _write_recording(folder, T_world_grip, hz=60.0):
    """An IphUMI-style .json whose ARKit camera poses put the handheld's grip frame at T_world_grip."""
    poses = hh.load(HANDHELD).link_poses(0.0)
    T_grip_cam = np.linalg.inv(poses["grip_frame"]) @ poses["iphone_main_camera"]
    cam_arkit = T_world_grip @ T_grip_cam @ np.linalg.inv(rp.ARKIT_TO_CV)
    t0 = datetime(2026, 11, 10, 23, 43, 2, tzinfo=timezone.utc)
    stamps = [(t0 + timedelta(seconds=i / hz)).isoformat().replace("+00:00", "Z") for i in range(len(T_world_grip))]
    name = "2026-11-10T23-43-02.000Z_1_test_demonstration_right"
    (folder / f"{name}.json").write_text(json.dumps({
        "poseTransforms": cam_arkit.tolist(), "poseTimes": stamps, "type": "demonstration", "side": "right"}))
    return folder


def _demo_motion(n=120):
    """A hand moving 15 cm forward and 10 cm down while pitching the fingers 20 degrees, in ARKit's Y-up frame."""
    T = np.tile(np.eye(4), (n, 1, 1))
    for i, u in enumerate(np.linspace(0, 1, n)):
        # Grip +z up (ARKit +Y), fingers (+y) along ARKit -Z: R columns are grip x, y, z in the world.
        R0 = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
        T[i, :3, :3] = R0 @ kc.axis_angle_R(np.array([1.0, 0, 0]), -np.radians(20) * u)
        T[i, :3, 3] = [3.0, 1.2 - 0.10 * u, -2.0 - 0.15 * u]  # far from the session origin, as in real recordings
    return T


@pytest.fixture(scope="module")
def arm():
    return kc.load_arm(end_effector=EE)


def test_load_and_convert_back_to_the_grip_frame(tmp_path):
    T = _demo_motion()
    demo = rp.load_demo(str(_write_recording(tmp_path, T)))
    assert len(demo.times) == len(T) and abs(demo.times[-1] - (len(T) - 1) / 60) < 1e-6
    assert np.allclose(rp.grip_poses(demo, HANDHELD), T, atol=1e-9)


def test_resample_hits_the_ends(tmp_path):
    T = _demo_motion()
    demo = rp.load_demo(str(_write_recording(tmp_path, T)))
    t, R = rp.resample(demo.times, T, 20.0)
    assert np.allclose(np.diff(t), 0.05) and np.allclose(R[0], T[0]) and np.linalg.norm(R[-1][:3, 3] - T[-1][:3, 3]) < 0.004  # the last 20 Hz sample is <= 2 frames from the end


def test_windows_start_at_identity_and_pad_with_the_last_pose():
    T = _demo_motion(30)
    ws = list(rp.windows(T, H=20, s=10))
    assert [k for k, _ in ws] == [0, 10, 20]
    assert all(np.allclose(w[0], np.eye(4)) for _, w in ws)
    assert np.allclose(ws[-1][1][9:], ws[-1][1][9])  # past the end: the hand stopped


def test_place_demo_keeps_up_up_and_points_the_fingers_out():
    B = rp.place_demo(_demo_motion(), yaw=0.0, origin=(0.3, 0.0, 0.2))
    assert np.allclose(B[0, :3, 3], [0.3, 0.0, 0.2])
    assert np.allclose(B[0, :3, 2], [0, 0, 1], atol=1e-9)  # grip +z up
    f = B[0, :3, 1]
    assert f[0] > 0.99 and abs(f[1]) < 1e-9  # fingers along +x
    assert B[-1, 2, 3] < B[0, 2, 3] - 0.09  # the 10 cm drop is still downwards


def test_auto_start_and_decode_follow_the_whole_demo(tmp_path, arm):
    demo = rp.load_demo(str(_write_recording(tmp_path, _demo_motion())))
    _, T = rp.resample(demo.times, rp.grip_poses(demo, HANDHELD), 20.0)
    q0, n = rp.auto_start(arm, T, verbose=False)
    assert n == len(T)
    chunks = list(rp.decode_demo(arm, T, np.append(q0, 1.0), H=20, s=10))
    assert all(d.first_fail is None for _, _, d in chunks)
    # Chained through the planned joints, the arm's grip frame ends where the placed demo ends.
    X = dc.grip_in_site(arm)
    placed = rp.place_demo(T, 0.0, (kc.fk(arm, q0) @ X)[:3, 3])
    end = kc.fk(arm, chunks[-1][2].joints[-1, :6]) @ X
    assert np.linalg.norm(end[:3, 3] - placed[-1, :3, 3]) < 2e-3


def test_three_phases_at_20hz_from_60hz(tmp_path):
    T = _demo_motion()
    demo = rp.load_demo(str(_write_recording(tmp_path, T)))
    offs = rp.phase_offsets(demo.times, 20.0)
    assert np.allclose(offs, [0.0, 1 / 60, 2 / 60], atol=1e-5)  # timestamps are whole microseconds
    seqs = [rp.resample(demo.times, T, 20.0, o) for o in offs]
    for o, (t, R) in zip(offs, seqs):
        assert np.allclose(t[0], o) and np.allclose(np.diff(t), 0.05)
        i = 3 * np.arange(len(t))  # each phase is every third source pose, shifted by its frame
        src = int(round(o * 60))
        assert np.allclose(R[:, :3, 3], T[i + src, :3, 3], atol=1e-5)
    assert len(rp.phase_offsets(demo.times, 50.0)) == 1  # 50 Hz from 60 Hz: no whole-frame phases
