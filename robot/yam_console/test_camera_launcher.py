"""Starting the phone camera feed from the console: the Terminal script it writes, and stop/start bookkeeping.
Nothing here opens Terminal or a camera."""

import os
import subprocess
from unittest import mock

from yam_console import camera_launcher as cl


def test_stream_args_point_at_this_console_and_bridge():
    a = cl.stream_args(11500, "192.0.2.2:11400")
    assert a[:3] == [str(cl.PYTHON), "-u", str(cl.SCRIPT)]
    assert a[a.index("--telemetry") + 1] == "127.0.0.1:11500"
    assert a[a.index("--bridge") + 1] == "192.0.2.2:11400"
    assert "--camera" not in a  # the iPhone is camera_stream.py's default
    s = cl.stream_args(11502, "", "synthetic")
    assert "--bridge" not in s and s[s.index("--camera") + 1] == "synthetic"


def test_command_file_runs_the_stream_from_the_repo():
    text = cl.command_text(cl.stream_args(11500, "127.0.0.1:11400"))
    assert text.startswith("#!/bin/zsh") and f"cd {cl.REPO}" in text
    assert "camera_stream.py --telemetry 127.0.0.1:11500" in text  # what stop() looks for


def test_start_opens_terminal_and_stop_interrupts(tmp_path, monkeypatch):
    monkeypatch.setattr(cl, "COMMAND_FILE", tmp_path / "camera_stream.command")
    calls = []
    monkeypatch.setattr(cl.subprocess, "run", lambda cmd, **k: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(cl, "_pids", lambda port: [])
    launcher = cl.CameraLauncher(11500)
    assert launcher.start("127.0.0.1:11400")
    assert calls[-1][:3] == ["open", "-a", "Terminal"] and os.access(cl.COMMAND_FILE, os.X_OK)
    monkeypatch.setattr(cl, "_pids", lambda port: [424242])
    with mock.patch.object(cl.os, "kill") as kill:
        assert launcher.stop()
        kill.assert_called_once_with(424242, cl.signal.SIGINT)


def test_no_telemetry_no_camera():
    launcher = cl.CameraLauncher(0)
    assert not launcher.start("") and "telemetry" in launcher.message
    assert not launcher.running()
