"""How bridge/iphumi_rollout.py ends a run, and what a depth policy's log keeps.

    python -m pytest bridge/test_iphumi_rollout_stop.py -q        (mujoco, mink, i2rt; no bridge, no policy, no phone)

The runs use the fake bridge on a virtual clock from test_iphumi_rollout_live.py and the scripted policy. Checked:
Ctrl-C mid-run still writes the log; a second Ctrl-C while the run is being saved does not cut the saving short
(the case that left a video that would not open and no log); an error mid-run saves the log and is then raised; the
video file is not reopened by a frame that arrives while it is being closed; and a depth policy's log holds every
observation's depth map and intrinsics.
"""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_iphumi_rollout_depth import MEDIAN_K, depth_client  # noqa: E402
from test_iphumi_rollout_live import fake_run, load_script  # noqa: E402


@pytest.fixture()
def script():
    return load_script((HERE / "iphumi_rollout.py").read_text(), "ir_stop")


def stop_after(monkeypatch, script, calls: int, what):
    """The scripted policy, raising ``what`` at its ``calls``-th inference of the run."""
    orig, n = script.ScriptedClient.infer, [0]

    def infer(self, *a, **kw):
        n[0] += 1
        if n[0] == calls:
            raise what
        return orig(self, *a, **kw)

    monkeypatch.setattr(script.ScriptedClient, "infer", infer)


def run(monkeypatch, tmp_path, script, extra=()):
    """fake_run that also works when main() raises: (the exception or None, the log or None)."""
    out = tmp_path / f"{script.__name__}-0.npz"
    err = None
    try:
        fake_run(monkeypatch, tmp_path, script, ["--rollout-runs", "", *extra])
    except Exception as e:  # noqa: BLE001
        err = e
    finally:
        monkeypatch.undo()
    return err, (dict(np.load(out)) if out.exists() else None)


def test_guard_holds_ctrl_c_off_and_gives_it_back(script):
    before = signal.getsignal(signal.SIGINT)
    g = script.ShutdownGuard()
    g.enter()
    os.kill(os.getpid(), signal.SIGINT)  # would raise KeyboardInterrupt here without the guard
    time.sleep(0.05)
    assert g.presses == 1
    g.leave()
    assert signal.getsignal(signal.SIGINT) is before
    with pytest.raises(KeyboardInterrupt):
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.5)


def test_ctrl_c_mid_run_saves_the_log(monkeypatch, tmp_path, script):
    before = signal.getsignal(signal.SIGINT)
    stop_after(monkeypatch, script, 5, KeyboardInterrupt())
    err, log = run(monkeypatch, tmp_path, script)
    assert err is None and log is not None
    assert len(log["chunk_k0"]) == 4 and len(log["step"]) > 0  # the four chunks sent before it, and the bridge's log
    assert signal.getsignal(signal.SIGINT) is before  # Ctrl-C works again after the run


def test_second_ctrl_c_while_saving_does_not_cut_it_short(monkeypatch, tmp_path, script):
    """The first Ctrl-C ends the run; the second arrives while the camera is being closed, before the log is written."""
    stop_after(monkeypatch, script, 5, KeyboardInterrupt())
    pressed = []

    def release(self):
        pressed.append(1)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.05)

    monkeypatch.setattr(script.SyntheticCamera, "release", release)
    err, log = run(monkeypatch, tmp_path, script)
    assert pressed and err is None
    assert log is not None and len(log["chunk_k0"]) == 4


def test_error_mid_run_saves_the_log_then_raises(monkeypatch, tmp_path, script):
    stop_after(monkeypatch, script, 5, RuntimeError("the camera returned no frame"))
    err, log = run(monkeypatch, tmp_path, script)
    assert isinstance(err, RuntimeError) and "no frame" in str(err)
    assert log is not None and len(log["chunk_k0"]) == 4


def test_a_failing_shutdown_step_does_not_cost_the_log(monkeypatch, tmp_path, script):
    stop_after(monkeypatch, script, 5, KeyboardInterrupt())

    def release(self):
        raise OSError("the reader would not stop")

    monkeypatch.setattr(script.SyntheticCamera, "release", release)
    err, log = run(monkeypatch, tmp_path, script)
    assert err is None and log is not None and len(log["chunk_k0"]) == 4


def test_depth_maps_and_intrinsics_are_in_the_log(monkeypatch, tmp_path, script):
    calls = []
    monkeypatch.setattr(script, "ScriptedClient", depth_client(script, calls))
    err, log = run(monkeypatch, tmp_path, script, ["--synthetic-depth", "0.45"])
    assert err is None
    n = len(log["chunk_k0"])
    assert n > 5
    assert log["chunk_depth"].shape == (n, 192, 256) and log["chunk_depth"].dtype == np.float16
    assert np.allclose(log["chunk_depth"], 0.45, atol=1e-3)
    assert log["chunk_depth_K"].shape == (n, 4) and np.allclose(log["chunk_depth_K"], MEDIAN_K, atol=1e-3)
    # the maps logged are the ones the policy was given for the chunks of the run (the calls before are the warm-up)
    for (depth, K), saved in zip(calls[-n:], log["chunk_depth"]):
        assert np.allclose(depth, saved, atol=1e-3)


def test_an_rgb_policy_logs_no_depth(monkeypatch, tmp_path, script):
    err, log = run(monkeypatch, tmp_path, script)
    assert err is None and "chunk_depth" not in log and "chunk_depth_K" not in log


def test_the_video_is_not_reopened_by_a_late_frame(tmp_path):
    """stop() closes the file; a frame the camera hands over after that must not open (and so empty) it again."""
    import cv2

    import iphumi_rollout as ir

    class Cam:
        def read(self):
            time.sleep(0.01)
            return True, np.full((240, 320, 3), 90, np.uint8)

    path = str(tmp_path / "view.mp4")
    pv = ir.CameraPreview(Cam(), None, None, hz=20.0, fps=30.0, record=path)
    pv.step(500)
    time.sleep(1.0)
    pv.stop()
    size = os.path.getsize(path)
    pv._write(np.full((240, 320, 3), 90, np.uint8), 501)  # the late frame
    assert pv._writer is None and os.path.getsize(path) == size
    cap = cv2.VideoCapture(path)
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 3
