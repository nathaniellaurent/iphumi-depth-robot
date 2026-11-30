"""``python -m yam_console.server --reload ...``: keep the console on the latest code without disarming the arm.

The console server is a client of the arm's bridge, and stopping it disconnects, which disarms the arm. So this does
not restart on every save the way uvicorn's own --reload would. It runs the server in a child process and polls the
console's Python files (and the bridge tools it imports) once a second; when one changes, it asks the server
(/api/health) whether a restart is safe, which means not armed and not in teleop, and restarts only then. While
the arm is armed it waits, and the console's banner says so. Disarm (Stop) and the restart follows within a second.

It also keeps the web app built: ``vite build --watch`` rebuilds web/dist as the sources change, and open pages
reload themselves when the build they were loaded from is replaced (the server reports the build's time).

A child that exits on its own (a crash, a syntax error in a half-saved file) is started again after a short pause,
once its code has changed or 5 s have passed, so a typo does not loop.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
WATCH = (ROOT, REPO / "bridge")
WEB = ROOT / "web"
POLL_S = 1.0
STOP_WAIT_S = 10.0


def say(text: str) -> None:
    print(f"[reload {time.strftime('%H:%M:%S')}] {text}", flush=True)


def code_mtimes() -> Dict[Path, float]:
    out = {}
    for d in WATCH:
        for p in d.glob("*.py"):
            if p.name.startswith("test_"):
                continue
            try:
                out[p] = p.stat().st_mtime
            except OSError:
                pass
    return out


def port_of(argv: List[str]) -> int:
    from yam_console.server import DEFAULT_PORT

    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv):
            return int(argv[i + 1])
        if a.startswith("--port="):
            return int(a.split("=", 1)[1])
    return DEFAULT_PORT


def health(port: int) -> Optional[dict]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.5) as r:
            return json.loads(r.read())
    except Exception:
        return None


def start_server(argv: List[str]) -> subprocess.Popen:
    env = dict(os.environ, YAM_CONSOLE_RELOAD="1")
    return subprocess.Popen([sys.executable, "-m", "yam_console.server", *argv], cwd=REPO, env=env)


def stop_server(proc: subprocess.Popen) -> None:
    """Ctrl+C's signal, so the server disconnects from the bridge and closes the telemetry port cleanly."""
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=STOP_WAIT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def start_web_watch() -> Optional[subprocess.Popen]:
    """``vite build --watch``: web/dist follows the sources (no type check: run npm run build for that)."""
    npx = shutil.which("npx")
    if npx is None or not (WEB / "node_modules").exists():
        say("not watching the web app (no npx or web/node_modules): run npm install in yam_console/web")
        return None
    return subprocess.Popen([npx, "vite", "build", "--watch", "--logLevel", "warn"], cwd=WEB)


def supervise(argv: List[str]) -> None:
    port = port_of(argv)
    web = start_web_watch()
    seen = code_mtimes()
    proc = start_server(argv)
    say(f"console on :{port}, restarting when its code changes (only while the arm is disarmed)")
    pending: List[str] = []
    waiting_said = False
    crashed_at: Optional[float] = None
    try:
        while True:
            time.sleep(POLL_S)
            now = code_mtimes()
            changed = sorted({p.name for p, t in now.items() if t > seen.get(p, 0.0) + 1e-6} | set(pending))
            if proc.poll() is not None:  # it exited on its own
                if crashed_at is None:
                    crashed_at = time.monotonic()
                    say(f"the console exited (code {proc.returncode}); starting it again when the code changes or in 5 s")
                if changed or time.monotonic() - crashed_at > 5.0:
                    seen, pending, crashed_at = now, [], None
                    proc = start_server(argv)
                continue
            if not changed:
                continue
            h = health(port)
            if h is not None and not h.get("safe_to_restart", True):
                if not waiting_said:
                    say(f"{', '.join(changed)} changed; waiting: the arm is armed (a restart would disarm it)")
                    waiting_said = True
                pending, seen = changed, now
                continue
            say(f"{', '.join(changed)} changed: restarting the console")
            stop_server(proc)
            seen, pending, waiting_said = now, [], False
            proc = start_server(argv)
    except KeyboardInterrupt:
        pass
    finally:
        stop_server(proc)
        if web is not None and web.poll() is None:
            web.terminate()
