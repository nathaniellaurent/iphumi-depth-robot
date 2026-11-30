"""A real policy run (bridge/iphumi_rollout.py) as a rollout in mock_rollout.py's format, written while it runs.

The rollout script hands this every chunk exactly as it submitted it and the joints it measured; this turns them into
runs/rollouts/<id>.json (the file the Policy tab's chunk view reads) and the observation frames into
runs/frames/<id>/NNNNN.jpg. The file is rewritten as the run goes, with ``summary.running`` true, and once more at
the end; the console follows a running one (lib/rollout.ts), and afterwards it is an ordinary saved rollout.

Steps are the run's policy steps, counted from the first observation (step 0). At full speed a policy step is a
bridge step; in step mode it advances only while a batch plays, so pauses do not appear.

Per chunk, beyond mock_rollout.py's fields:
  obs_step     the step the camera frame and joints were read at (the script's k0)
  start_step   the step row 0 of ``q`` is the target for (submit_chunk's start_step): row i belongs to start_step + i
  d            the bridge's ``delay`` (rows before it were played by the chunk before), land_step = start_step + d
  q            the rows as submitted, full precision (after smoothing, the speed stretch, a hold, tracking compensation)
  q_plan       the plan the rows were pushed ahead of, when tracking compensation made them differ
  grip, achieved, ghosts   the plan's grip frame and arm at each row (FK of the joints, after the stretch and hold)
  raw          the policy's output before smoothing: poses relative to the observation [x y z qw qx qy qz], widths
  rtc          what the script gave the policy for real-time chunking: inference_delay, execution_horizon, guided
  weights      null: the policy client does not expose the guidance weights it used
  frame        index of the observation's camera frame in runs/frames/<id>/
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from yam_console import decode as dc
from yam_console import kinematics_core as kc
from yam_console import meshes
from yam_console import mock_rollout as mr

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"


def _plain(o):
    """json's fallback for numpy values (the bridge's replies carry numpy scalars)."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def _f(a) -> list:
    """Full precision: json writes a float64 so it reads back bit for bit."""
    return np.asarray(a, dtype=float).tolist()


class PolicyRunRecord:
    def __init__(self, arm: kc.Arm, hz: float, H: int, s: int, note: str = "", source: str = "iphumi_rollout",
                 runs: Path = RUNS, run_id: str = "") -> None:
        self.arm, self.hz, self.H, self.s, self.note, self.source = arm, float(hz), int(H), int(s), note, source
        self.n = arm.n
        self.X_grip = dc.grip_in_site(arm)
        self.geoms = meshes.mesh_geoms(arm)
        created = datetime.now().astimezone()
        self.created = created.isoformat(timespec="seconds")
        self.id = run_id or "policy-" + created.strftime("%Y-%m-%dT%H-%M-%S")
        self.rollouts, self.frames = Path(runs) / "rollouts", Path(runs) / "frames" / self.id
        self.base: Optional[int] = None  # the policy step of the first observation: step 0 of the rollout
        self.chunks: List[dict] = []  # accepted chunks, as dicts (also kept as json text below)
        self._chunk_json: List[str] = []
        self.rejected: List[dict] = []
        self.measured: Dict[int, np.ndarray] = {}  # rollout step -> measured joints
        self._step_json: Dict[int, tuple] = {}  # rollout step -> (solid json, grip position)
        self.obs_frames: List[tuple] = []  # (rollout step, frame index)
        self.batches: List[dict] = []
        self.extra: dict = {}
        self.running = True
        self._lock = threading.Lock()
        self._dirty = threading.Event()
        self._stop = threading.Event()
        self._writer: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ input

    def rel(self, step: int) -> int:
        if self.base is None:
            self.base = int(step)
        return int(step) - self.base

    def _grip(self, q: np.ndarray) -> np.ndarray:
        return kc.fk(self.arm, np.asarray(q, dtype=float)[: self.n]) @ self.X_grip

    def _geoms(self, q: np.ndarray) -> list:
        self.arm.set_opening(float(q[self.n]))
        self.arm.set_q(np.asarray(q, dtype=float)[: self.n])
        return [[round(v, 4) for v in g] for g in meshes.geom_poses(self.arm, self.geoms)]

    def add_chunk(self, chunk_id: int, obs_step: int, start_step: int, accepted: bool, delay: int, infer_s: float,
                  sent: np.ndarray, plan: np.ndarray, T_raw: np.ndarray, widths_raw: np.ndarray, rtc: dict,
                  limit: Optional[dict], jpeg: Optional[bytes] = None, wait: int = 0, reply: Optional[dict] = None) -> None:
        """One chunk as the script submitted it. ``sent``: the rows given to submit_chunk; ``plan``: the rows the arm
        is meant to follow (equal to ``sent`` unless tracking compensation pushed them ahead)."""
        obs, start = self.rel(obs_step), self.rel(start_step)
        frame = None
        if jpeg is not None:
            frame = len(self.obs_frames)
            self.frames.mkdir(parents=True, exist_ok=True)
            (self.frames / f"{frame:05d}.jpg").write_bytes(jpeg)
            self.obs_frames.append((obs, frame))
        sent, plan = np.asarray(sent, dtype=float), np.asarray(plan, dtype=float)
        H = len(sent)
        raw = np.asarray(T_raw, dtype=float)
        c = {
            "id": int(chunk_id), "obs_step": obs, "start_step": start, "d": int(delay), "land_step": start + int(delay),
            "infer_ms": round(float(infer_s) * 1000, 1), "q": _f(sent),
            "weights": None, "rtc": rtc, "limit": limit, "frame": frame, "wait": int(wait),
            "raw": {"pose": [mr.pose7(T) for T in raw], "widths": _f(widths_raw)},
            "reply": reply,
        }
        if not accepted:
            with self._lock:
                self.rejected.append(c)
                self._dirty.set()
            return
        G = [self._grip(q) for q in plan]
        ok = np.ones(H, dtype=bool)
        if limit:
            ok[int(limit["row"]):] = False  # "followed", as episodes.py marks it: rows held at a limit are not
        c.update({
            "grip": [mr.pose7(g) for g in G], "grip_raw": mr.r4([g[:3, 3] for g in G]),
            "achieved": mr.r4([g[:3, 3] for g in G]), "ik_ok": ok.tolist(), "ghosts": [self._geoms(q) for q in plan],
        })
        if not np.array_equal(sent, plan):
            c["q_plan"] = _f(plan)
        text = json.dumps(c, separators=(",", ":"), default=_plain)
        with self._lock:
            self.chunks.append(c)
            self._chunk_json.append(text)
            self._dirty.set()

    def add_measured(self, step: int, q: np.ndarray) -> None:
        t = self.rel(step)
        if t < 0 or t in self.measured:
            return
        q = np.asarray(q, dtype=float)
        solid = json.dumps(self._geoms(q), separators=(",", ":"))
        with self._lock:
            self.measured[t] = q
            self._step_json[t] = (solid, self._grip(q)[:3, 3])
            self._dirty.set()

    def add_batch(self, step: int, n, wall: float) -> None:
        with self._lock:
            self.batches.append({"step": self.rel(step), "n": n, "wall": wall})
            self._dirty.set()

    # ------------------------------------------------------------------ output

    def _steps(self) -> int:
        last = max(list(self.measured) + [c["land_step"] for c in self.chunks] + [0])
        return last + 1

    def document(self) -> str:
        """The rollout file's text. Chunks and steps are serialised once each, as they come in."""
        with self._lock:
            steps = self._steps()
            known = sorted(self.measured)
            chunks_json = list(self._chunk_json)
            meas, solid, grip = [], [], []
            j = 0
            for t in range(steps):  # a step not measured (yet) repeats the one before
                while j + 1 < len(known) and known[j + 1] <= t:
                    j += 1
                k = known[j] if known and known[0] <= t else (known[0] if known else None)
                if k is None:
                    break
                meas.append(self.measured[k])
                solid.append(self._step_json[k][0])
                grip.append(self._step_json[k][1])
            frame = []
            obs = list(self.obs_frames)
            i = -1
            for t in range(len(meas)):  # the newest observation frame taken by step t
                while i + 1 < len(obs) and obs[i + 1][0] <= t:
                    i += 1
                frame.append(obs[max(i, 0)][1] if obs else 0)
            summary = self.summary(len(meas))
            head = {
                "summary": summary, "source": f"policy run: {self.source}", "end_effector": self.arm.end_effector,
                "hz": self.hz, "H": self.H, "s": self.s, "steps": len(meas), "geoms": len(self.geoms),
                "measured": _f(meas) if meas else [], "grip_measured": mr.r4(grip) if grip else [],
                "camera": ({"name": "iphone", "demo": self.id, "fps": None, "frame": frame} if obs else None),
                "rejected": self.rejected, "batches": self.batches, **self.extra,
            }
        body = json.dumps(head, separators=(",", ":"), default=_plain)[:-1]
        return (body + ',"chunks":[' + ",".join(chunks_json) + '],"solid":[' + ",".join(solid) + "]}")

    def summary(self, steps: int) -> dict:
        base = {"id": self.id, "created": self.created, "kind": "live", "running": self.running,
                "updated": time.time(),  # the console follows a running run only while this is recent
                "demo": self.source,
                "end_effector": self.arm.end_effector, "note": self.note, "phase": 0, "latency_s": "measured",
                "hz": self.hz, "H": self.H, "s": self.s, "steps": steps, "duration_s": round(steps / self.hz, 2),
                "chunks": len(self.chunks), "infer_ms_median": 0.0, "infer_ms_max": 0.0, "d_max": 0, "late_chunks": 0,
                "dry_steps": 0, "ik_failed": 0, "tracking_mm_median": None, "tracking_mm_max": None}
        if self.chunks and steps:
            grip = [self._step_json[k][1] for k in sorted(self.measured)][:steps]
            grip += [grip[-1]] * (steps - len(grip))
            s = mr.summarise(self.id, self.chunks, grip, self.H, self.s, self.hz, steps, self.created, self.source,
                             self.arm.end_effector, self.note, 0, "measured")
            base.update({k: v for k, v in s.items() if k not in ("kind", "latency_s", "demo")})
            base["ik_failed"] = sum(1 for c in self.chunks if c["limit"] and c["limit"].get("kind") == "ik")
        return base

    def write(self) -> Path:
        path = self.rollouts / f"{self.id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        text = self.document()
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(text)
        os.replace(tmp, path)  # the console never reads half a file
        # Only this run's row while running: rebuilding the whole index reads every saved rollout (seconds once there
        # are hundreds of MB), and on this thread that holds up the policy's inference until it is done.
        if (self.rollouts / "index.json").exists():
            self._index_row(json.loads(text)["summary"])
        else:
            mr.write_index(self.rollouts)
        return path

    def _index_row(self, summary: dict) -> None:
        """This run's row of index.json, replaced in place (the whole index is rebuilt only at the end)."""
        f = self.rollouts / "index.json"
        try:
            rows = json.loads(f.read_text())
        except (OSError, ValueError):
            rows = []
        rows = [r for r in rows if r.get("id") != self.id] + [summary]
        rows.sort(key=lambda r: r["created"], reverse=True)
        tmp = f.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rows, indent=1))
        os.replace(tmp, f)

    def start(self, every: float = 0.5, alive: float = 5.0) -> None:
        """Rewrite the file in the background whenever something new came in, at most every ``every`` s, and at
        least every ``alive`` s while running (a paused step-mode run is still running: its ``updated`` says so)."""
        def run():
            last = time.monotonic()
            while not self._stop.is_set():
                if self._dirty.wait(timeout=0.2) or time.monotonic() - last > alive:
                    self._dirty.clear()
                    last = time.monotonic()
                    try:
                        self.write()
                    except Exception as e:  # the run itself must not stop over the live view
                        print(f"  live rollout file not written: {e}")
                    self._stop.wait(every)
        self._writer = threading.Thread(target=run, name="live-rollout", daemon=True)
        self._writer.start()

    def finish(self) -> Path:
        """The last write: running false. Safe to call twice (the script calls it again once it has the full log)."""
        self._stop.set()
        if self._writer is not None:
            self._writer.join(timeout=5.0)
        self.running = False
        path = self.write()
        mr.write_index(self.rollouts)
        return path


def played(rollout: dict) -> np.ndarray:
    """[steps, dof]: the target the bridge played at the start of each step, from a rollout file (rerun.commanded)."""
    from yam_console import rerun

    return rerun.commanded(rollout)
