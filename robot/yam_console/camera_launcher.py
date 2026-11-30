"""Start and stop the phone camera feed from the console, through Terminal.app.

macOS only gives camera access to apps that ask for it (Terminal does; the Claude app and anything it starts,
this server included, are refused without a prompt). So Start writes a small ``.command`` script and opens it with
``open -a Terminal``: a Terminal window runs ``bridge/camera_stream.py``, which pushes JPEG frames to this console's
telemetry port (and tags each with the bridge's control step). Stop interrupts that process; its window stays open
showing why it ended. The first time, Terminal asks for camera access: click Allow.

Recording: the stream is started with ``--record-control`` (a JSON file per console, runs/capture/control-<port>.json),
so it captures at the camera's full resolution and rate. ``record_start(id, folder)`` and ``record_stop()`` write that
file; the stream writes the video, preview JPEGs and frame index into ``folder`` (see bridge/camera_stream.py), and
reports what it is doing in control-<port>.status.json a few times a second (``ready()``, ``capture_status()``).

``source`` "iphone" opens the iPhone (Continuity Camera, found by name); "synthetic" streams a test card, which
needs no camera (for the sim bridge, or to check the pipeline); "iphumi" reads the iPhUMI app's Deployment screen
over USB (bridge/iphumi_usb_camera.py), for a phone that is not on this Mac's Apple account. ``PHONE`` is which of
"iphone" and "iphumi" the console's Start camera button means (the console's --phone-camera).
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from yam_console import eventlog

REPO = Path(__file__).resolve().parent.parent
PYTHON = REPO / ".venv-lerobot" / "bin" / "python"  # has OpenCV, which the console's venv lacks
if not PYTHON.exists():  # one environment for everything (conda): the console's own Python runs the stream
    PYTHON = Path(sys.executable)
SCRIPT = REPO / "bridge" / "camera_stream.py"
COMMAND_FILE = REPO / "runs" / "camera_stream.command"
OUTPUT_FILE = REPO / "runs" / "camera_stream.log"  # what the stream prints, also shown in the console's Activity drawer
SOURCES = ("iphone", "iphumi", "synthetic")
PHONE = "iphone"  # the source the Start camera button's "iphone" stands for: "iphone" or "iphumi"
CAPTURE = REPO / "runs" / "capture"  # the record control and status files, one pair per console


def control_path(telemetry_port: int) -> Path:
    return CAPTURE / f"control-{int(telemetry_port)}.json"


def status_path(telemetry_port: int) -> Path:
    return control_path(telemetry_port).with_suffix(".status.json")


def stream_args(telemetry_port: int, bridge: str, source: str = "iphone", fps: float = 15.0) -> List[str]:
    """camera_stream.py's command line for this console: a small preview at ``fps`` for the UI, and recording on
    request at the camera's full resolution and rate."""
    if source not in SOURCES:
        raise ValueError(f"camera source must be one of {SOURCES}, not {source!r}")
    args = [str(PYTHON), "-u", str(SCRIPT), "--telemetry", f"127.0.0.1:{int(telemetry_port)}", "--fps", f"{fps:g}",
            "--record-control", str(control_path(telemetry_port))]
    if bridge:
        args += ["--bridge", bridge]
    if source == "synthetic":
        args += ["--camera", "synthetic", "--name", "phone"]
    if source == "iphumi":
        args += ["--camera", "iphumi"]  # named "iphone" like the Continuity camera, so the console shows it the same
    return args


def command_text(args: List[str]) -> str:
    """The .command script Terminal runs: the stream, then a pause so the window shows how it ended."""
    return (
        "#!/bin/zsh\n"
        "# Written by the YAM console (yam_console/camera_launcher.py): the phone camera feed, run by Terminal.app\n"
        "# because macOS gives camera access to Terminal, not to the console. Ctrl+C here, or Stop camera, ends it.\n"
        f"cd {shlex.quote(str(REPO))} || exit 1\n"
        f"{' '.join(shlex.quote(a) for a in args)} 2>&1 | tee {shlex.quote(str(OUTPUT_FILE))}\n"
        'echo; echo "Camera feed ended. This window can be closed."\n'
    )


def _pids(telemetry_port: int) -> List[int]:
    """camera_stream.py processes feeding this console's telemetry port."""
    pattern = f"camera_stream.py --telemetry 127.0.0.1:{int(telemetry_port)}"
    try:
        out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [int(p) for p in out.split() if p.isdigit() and int(p) != os.getpid()]


class CameraLauncher:
    def __init__(self, telemetry_port: int) -> None:
        self.port = telemetry_port
        self.source: Optional[str] = None
        self.message = ""
        self._seen = (0.0, False)  # (when, running): pgrep at most once a second

    def running(self, fresh: bool = False) -> bool:
        now = time.monotonic()
        if fresh or now - self._seen[0] > 1.0:
            self._seen = (now, bool(self.port) and bool(_pids(self.port)))
        return self._seen[1]

    def start(self, bridge: str, source: str = "iphone") -> bool:
        if not self.port:
            self.message = "The console was started with --telemetry-port 0: no camera feed."
            return False
        if source == "iphone":
            source = PHONE  # the phone, by whichever route this console was started for
        if self.running(fresh=True):
            self.message = "The camera feed is already running."
            return True
        if not PYTHON.exists():
            self.message = f"No {PYTHON.relative_to(REPO)} (it has OpenCV for the camera): create it first."
            return False
        COMMAND_FILE.parent.mkdir(parents=True, exist_ok=True)
        self._write_control(None)  # a new stream never resumes an old recording
        COMMAND_FILE.write_text(command_text(stream_args(self.port, bridge, source)))
        COMMAND_FILE.chmod(0o755)
        shown = COMMAND_FILE.relative_to(REPO) if COMMAND_FILE.is_relative_to(REPO) else COMMAND_FILE
        eventlog.log("camera", f"$ open -a Terminal {shown}\n  runs: "
                     + " ".join(shlex.quote(a) for a in stream_args(self.port, bridge, source)))
        r = subprocess.run(["open", "-a", "Terminal", str(COMMAND_FILE)], capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            self.message = f"Could not open Terminal: {r.stderr.strip() or r.returncode}"
            eventlog.log("camera", self.message, "error")
            return False
        self.source = source
        self._seen = (time.monotonic(), True)  # assume it runs; the next check (a second on) corrects a failed start
        self.message = {"iphone": "Opened the camera feed in a Terminal window. The first time, Terminal asks for "
                                  "camera access: click Allow.",
                        "iphumi": "Opened the camera feed in a Terminal window: the iPhUMI app over USB (phone "
                                  "unlocked, on the app's Deployment screen). Stop it before a policy rollout: "
                                  "the phone sends to one program at a time.",
                        }.get(source, "Streaming the test card from a Terminal window.")
        return True

    def stop(self) -> bool:
        pids = _pids(self.port) if self.port else []
        for pid in pids:
            try:
                os.kill(pid, signal.SIGINT)  # camera_stream.py closes the camera and exits on Ctrl+C
            except OSError:
                pass
        self._seen = (0.0, False)
        self.message = "Camera feed stopped." if pids else "No camera feed was running from this console."
        eventlog.log("camera", f"$ kill -INT {' '.join(map(str, pids))}: {self.message}" if pids else self.message)
        return bool(pids)

    # ------------------------------------------------------------------ recording

    def _write_control(self, rid: Optional[str], folder: Optional[Path] = None) -> None:
        if not self.port:
            return
        path = control_path(self.port)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"record": rid, "dir": str(folder) if folder else None}))
        tmp.replace(path)

    def capture_status(self) -> Optional[dict]:
        """What the stream last said it is doing, or None if it has not said so in the last 2 s (not running, or an
        old stream started without --record-control)."""
        if not self.port:
            return None
        try:
            st = json.loads(status_path(self.port).read_text())
        except (OSError, ValueError):
            return None
        return st if time.time() - float(st.get("t", 0)) < 2.0 else None

    def ready(self) -> bool:
        """The running stream can record full-resolution video."""
        return self.capture_status() is not None

    def record_start(self, rid: str, folder: Path) -> None:
        self._write_control(rid, folder)
        eventlog.log("camera", f"recording {rid} at full resolution to {folder}")

    def record_stop(self) -> None:
        self._write_control(None)

    def output(self, n: int = 30) -> List[str]:
        """The newest lines the stream printed (its Terminal window shows the same)."""
        try:
            with open(OUTPUT_FILE, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 8000))
                return f.read().decode("utf-8", "replace").splitlines()[-n:]
        except OSError:
            return []

    def view(self) -> dict:
        return {"running": self.running(), "source": self.source, "message": self.message, "output": self.output()}
