"""A depth policy's inputs in bridge/iphumi_rollout.py: the depth map and intrinsics given to infer().

    python -m pytest bridge/test_iphumi_rollout_depth.py -q        (mujoco, mink, i2rt; no bridge, no policy, no phone)

The rollout runs against the fake bridge on a virtual clock from test_iphumi_rollout_live.py, with the scripted policy
dressed up as a depth policy (it records what infer() is given). No model is loaded: this checks the plumbing, not the
model. The phone's depth stream is covered by decode_depth here and by bridge/depth_check.py on the phone itself.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from iphumi_usb_camera import decode_depth  # noqa: E402
from test_iphumi_rollout_live import fake_run, load_script  # noqa: E402

DATASET = HERE.parent.parent / "training" / "data" / "lerobot" / "tape-bowl-v3"
MEDIAN_K = [190.2, 190.2, 128.2, 95.5]  # what a checkpoint's config holds: the training data's median


@pytest.fixture()
def script():
    return load_script((HERE / "iphumi_rollout.py").read_text(), "ir_depth")


def depth_client(mod, calls):
    """The scripted client as a depth policy: the attributes PolicyClient has for one, and a log of infer()'s inputs."""
    class Config:
        depth_intrinsics = MEDIAN_K

    class Policy:
        config = Config()

    class DepthScripted(mod.ScriptedClient):
        depth_mode, depth_hw, depth_range, policy = "pointmap", (192, 256), (0.05, 3.0), Policy()

        def infer(self, rgb, *a, depth=None, depth_intrinsics=None, **kw):
            calls.append((depth, depth_intrinsics))
            return super().infer(rgb, *a, **kw)

    return DepthScripted


def test_decode_depth_shapes_and_padding():
    d = np.random.default_rng(0).uniform(0.1, 2.0, (240, 320)).astype(np.float32)
    assert np.array_equal(decode_depth(d.tobytes()), d)
    padded = np.zeros((240, 336), np.float32)
    padded[:, :320] = d
    assert np.array_equal(decode_depth(padded.tobytes()), d)
    small = d[:192, :256].copy()
    assert np.array_equal(decode_depth(small.tobytes()), small)
    with pytest.raises(ValueError):
        decode_depth(b"\x00" * 1000)


def test_rgb_policy_gets_no_depth(monkeypatch, tmp_path, script):
    """An RGB checkpoint: infer() is called exactly as before, with no depth arguments."""
    seen = []
    orig = script.ScriptedClient.infer

    def spy(self, *a, **kw):
        seen.append(set(kw))
        return orig(self, *a, **kw)

    monkeypatch.setattr(script.ScriptedClient, "infer", spy)
    fake_run(monkeypatch, tmp_path, script, ["--rollout-runs", ""])
    assert seen and all(k == {"inference_delay"} for k in seen)


def test_synthetic_depth_resized_with_the_checkpoints_intrinsics(monkeypatch, tmp_path, script):
    """--camera synthetic: the app-sized 320 x 240 wall arrives at the policy's 256 x 192, and with no live intrinsics
    the checkpoint's median ones are used. The log has the depth numbers per chunk."""
    calls = []
    monkeypatch.setattr(script, "ScriptedClient", depth_client(script, calls))
    _, log = fake_run(monkeypatch, tmp_path, script, ["--rollout-runs", "", "--synthetic-depth", "0.45"])
    assert len(calls) > 5
    for depth, K in calls:
        assert depth.shape == (192, 256) and depth.dtype == np.float32
        assert np.allclose(depth, 0.45)
        assert np.allclose(K, MEDIAN_K)
    assert np.allclose(log["chunk_depth_valid"], 1.0) and np.allclose(log["chunk_depth_median_m"], 0.45)


def test_depth_intrinsics_override(monkeypatch, tmp_path, script):
    calls = []
    monkeypatch.setattr(script, "ScriptedClient", depth_client(script, calls))
    fake_run(monkeypatch, tmp_path, script, ["--rollout-runs", "", "--depth-intrinsics", "200,201,127.5,95.5"])
    assert calls and all(np.allclose(K, [200, 201, 127.5, 95.5]) for _, K in calls)


@pytest.mark.skipif(not (DATASET / "meta" / "iphumi.json").is_file(), reason="no tape-bowl-v3 dataset beside this repo")
def test_episode_depth_is_metres_with_its_own_intrinsics(monkeypatch, tmp_path, script):
    """--camera episode: the recorded depth in METRES (LeRobot's default is millimetres, which a depth policy would
    read as no depth at all) and the recording's own focal length, not the median."""
    pytest.importorskip("lerobot")
    calls = []
    monkeypatch.setattr(script, "ScriptedClient", depth_client(script, calls))
    episode = 200
    fake_run(monkeypatch, tmp_path, script, ["--rollout-runs", "", "--camera", "episode", "--episode-root", str(DATASET),
                                             "--episode", str(episode), "--duration", "2"])
    side = json.loads((DATASET / "meta" / "iphumi.json").read_text())
    K = side["K_depth_by_demo"][side["demo_by_episode"][episode]]
    want = [K[0][0], K[1][1], K[0][2], K[1][2]]
    assert calls
    for depth, Kd in calls:
        assert depth.shape == (192, 256)
        ok = (depth > 0.05) & (depth < 3.0)
        assert ok.mean() > 0.5 and 0.1 < np.median(depth[ok]) < 2.0  # metres: a tabletop, not 983
        assert np.allclose(Kd, want, atol=1e-3)
    assert not np.allclose(want, MEDIAN_K, atol=0.5)  # this recording's focal length really differs from the median


# ------------------------------------------------------------------ the app's ARKit capture source


IPHUMI_PARSER = HERE.parent.parent / "third_party" / "iPhUMI" / "python_package" / "iphumi" / \
    "deployment" / "common" / "arkit_frame_info.py"


def arkd_message(depth, fx=1444.5, fy=1444.5, cx=963.1, cy=724.9, index=7, t=123.25, tracking=2, confidence=True):
    """An ARKit frame info message as ARKitStreamer.swift writes it (iPhUMI arkit_frame_info.py's layout)."""
    import struct

    dh, dw = depth.shape
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [0.1, -0.2, 0.3]
    head = struct.pack("<4sIIQdIIIIffff16fII", b"ARKD", 1, 132, index, t, 1920, 1440, dw, dh, fx, fy, cx, cy,
                       *pose.T.reshape(-1), tracking, int(confidence))
    body = depth.astype("<f4").tobytes() + (np.zeros(depth.shape, np.uint8).tobytes() if confidence else b"")
    return head + body


def test_arkit_frame_info_parsed_like_the_apps_own_parser():
    from iphumi_usb_camera import ARKitFrame

    depth = np.random.default_rng(1).uniform(0.2, 2.5, (192, 256)).astype(np.float32)
    msg = arkd_message(depth)
    f = ARKitFrame(msg)
    assert np.array_equal(f.depth, depth) and f.frame_index == 7 and f.timestamp == 123.25 and f.tracking_state == 2
    assert np.allclose(f.camera_to_world[:3, 3], [0.1, -0.2, 0.3])
    K = f.intrinsics_at(256, 192)
    s = 256 / 1920
    # the training data's convention (pixel centres on integers): cx' = (cx + 0.5) s - 0.5
    assert np.allclose(K, [1444.5 * s, 1444.5 * s, (963.1 + 0.5) * s - 0.5, (724.9 + 0.5) * s - 0.5], atol=1e-4)
    if IPHUMI_PARSER.is_file():  # against iPhUMI's reference parser: same frame, same focal length, centre 0.43 px apart
        import importlib.util

        spec = importlib.util.spec_from_file_location("arkit_frame_info", IPHUMI_PARSER)
        ref = importlib.util.module_from_spec(spec)
        sys.modules["arkit_frame_info"] = ref
        spec.loader.exec_module(ref)
        r = ref.parse_frame_info(msg)
        assert np.array_equal(r.depth, f.depth) and np.allclose(r.camera_to_world, f.camera_to_world)
        Kr = r.intrinsics_for(256, 192)
        assert np.allclose([Kr[0, 0], Kr[1, 1]], K[:2], atol=1e-4)
        assert np.allclose([Kr[0, 2] - K[2], Kr[1, 2] - K[3]], 0.5 - 0.5 * s, atol=1e-4)


def test_arkit_frame_info_rejects_a_bad_message():
    from iphumi_usb_camera import ARKitFrame

    msg = arkd_message(np.ones((192, 256), np.float32))
    with pytest.raises(ValueError):
        ARKitFrame(msg[:-10])
    with pytest.raises(ValueError):
        ARKitFrame(b"XXXX" + msg[4:])


def test_live_intrinsics_go_to_the_policy(monkeypatch, tmp_path, script):
    """A depth source that sends ARKit frames (as --camera iphumi does with Capture Source ARKit): each depth map
    reaches the policy with its own frame's intrinsics, not the checkpoint's median."""
    from iphumi_usb_camera import ARKitFrame

    calls = []
    monkeypatch.setattr(script, "ScriptedClient", depth_client(script, calls))
    fxs = iter(np.linspace(1400, 1500, 1000))

    class LiveDepth:
        frame = None

        def __init__(self, *a, **k):
            self.read()

        def read(self):
            self.frame = ARKitFrame(arkd_message(np.full((192, 256), 0.8, np.float32), fx=next(fxs), fy=1444.5))
            return True, self.frame.depth

        def intrinsics_at(self, w, h):
            return self.frame.intrinsics_at(w, h)

        def age(self):
            return 0.01

        def release(self):
            pass

    monkeypatch.setattr(script, "SyntheticDepth", LiveDepth)
    _, log = fake_run(monkeypatch, tmp_path, script, ["--rollout-runs", ""])
    fx = [K[0] for _, K in calls]
    assert len(fx) > 5 and len(set(np.round(fx, 3))) == len(fx)  # a new focal length with every map
    assert all(1400 * 256 / 1920 - 1e-3 <= v <= 1500 * 256 / 1920 + 1e-3 for v in fx)
    assert np.allclose(log["chunk_depth_median_m"], 0.8)
