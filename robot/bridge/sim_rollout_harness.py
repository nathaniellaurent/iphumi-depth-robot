"""Runs bridge/iphumi_rollout.py against a MuJoCo sim bridge, optionally typing step-mode batches into it, for the
tests in test_iphumi_rollout_sim.py. Never touches a real arm: it starts its own --sim bridge on a port of its own.
"""

from __future__ import annotations

import json
import random
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
START_Q = "0,1.0,0.8,-0.3,0,0"  # well clear of the table and of IK's limits for the scripted 5 cm move


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SimBridge:
    """yam_bridge_server.py --sim on a free port, for as long as the object lives."""

    def __init__(self, log: Path) -> None:
        self.port = free_port()
        self._log = open(log, "w")
        self.proc = subprocess.Popen([sys.executable, str(HERE / "yam_bridge_server.py"), "--sim", "--port", str(self.port),
                                      "--log-dir", "", "--end-effector", "umi_phone_plate_20deg"],
                                     stdout=self._log, stderr=subprocess.STDOUT, cwd=REPO)
        sys.path.insert(0, str(HERE))
        from yam_bridge_client import YamBridge

        t = time.monotonic()
        while time.monotonic() - t < 60:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the sim bridge exited; see {log}")
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.3):
                    pass
                b = YamBridge("127.0.0.1", self.port)
                self.info = b.info()
                b.close()
                if not bool(self.info["sim"]):
                    raise RuntimeError("not a sim bridge")
                return
            except (OSError, ConnectionError):
                time.sleep(0.3)
        raise RuntimeError("the sim bridge did not come up in 60 s")

    def close(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._log.close()


def run_rollout(port: int, folder: Path, name: str, duration: float = 4.0, latency: float = 0.275,
                batches: Optional[list] = None, pauses=(0.2, 1.2), long_pause: float = 0.0, seed: int = 0) -> dict:
    """One scripted rollout. ``batches``: None for full speed; else the step-mode inputs typed in turn, each once the
    run is paused waiting for one (a pause of random length first), cycling until the run ends. ``long_pause``: one
    pause of this many seconds before the third batch. Returns the npz log, the saved rollout and the output."""
    rng = random.Random(seed)
    out = folder / f"{name}.npz"
    runs = folder / f"runs-{name}"
    cmd = [sys.executable, str(HERE / "iphumi_rollout.py"), "--policy", "scripted", "--camera", "synthetic",
           "--port", str(port), "--telemetry", "", "--record", "", "--keep", "", "--start-q=" + START_Q,
           "--script-latency", str(latency), "--duration", str(duration), "--out", str(out), "--rollout-runs", str(runs)]
    if batches is not None:
        cmd.append("--step-mode")
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         cwd=REPO, bufsize=1)
    lines, prompts = [], [0]

    def read():
        for line in p.stdout:
            lines.append(line)
            if "N + Enter plays" in line:
                prompts[0] += 1

    t = threading.Thread(target=read, daemon=True)
    t.start()
    if batches is not None:
        sent, i = 0, 0
        while p.poll() is None:
            if prompts[0] > sent:  # paused, waiting for a batch
                wait = rng.uniform(*pauses) + (long_pause if sent == 2 else 0.0)
                time.sleep(wait)
                try:
                    p.stdin.write(f"{batches[i % len(batches)]}\n")
                    p.stdin.flush()
                except BrokenPipeError:
                    break
                sent, i = sent + 1, i + 1
            time.sleep(0.02)
    p.wait(timeout=300)
    t.join(timeout=5)
    text = "".join(lines)
    if p.returncode != 0:
        raise RuntimeError(f"{name} failed:\n{text[-3000:]}")
    files = [f for f in (runs / "rollouts").glob("policy-*.json")]
    rollout = json.loads(files[0].read_text()) if files else None
    return {"log": dict(np.load(out)), "rollout": rollout, "out": text}


def by_policy_step(log: dict) -> dict:
    """policy step -> what the bridge was asked for (desired) at the start of it. Full speed: one bridge step per policy
    step, counted from the first observation. Step mode: the run's own map (played steps only)."""
    if "step_policy_step" in log:
        steps = {int(b): i for i, b in enumerate(log["step"])}
        return {int(p): np.asarray(log["desired"][steps[int(b)]]) for p, b in
                zip(log["step_policy_step"], log["step_bridge_step"]) if int(b) in steps}
    base = int(log["chunk_k0"][0])
    return {int(s) - base: np.asarray(d) for s, d in zip(log["step"], log["desired"]) if int(s) >= base}


def chunk_steps(log: dict) -> tuple:
    """(observation steps, landing steps) of the accepted chunks, counted from the first observation."""
    base = int(log["chunk_k0"][0])
    ok = np.asarray(log["chunk_accepted"], dtype=bool)
    return ((np.asarray(log["chunk_k0"])[ok] - base).tolist(), (np.asarray(log["chunk_land"])[ok] - base).tolist())
