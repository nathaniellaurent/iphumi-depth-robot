"""Record a teleop demonstration into the Runs history, in the same format as a policy rollout, so it replays,
scrubs and re-runs with the same tools.

What it records, per bridge control step (from the bridge's own per-step log, so no step is missed or doubled):
the follower's measured joints (the truth), the target the bridge commanded, and the leader's pose. And the camera,
each frame tagged with the bridge step it was captured at (bridge/camera_stream.py --bridge):

- If the console's camera stream can record (``capture``, the CameraLauncher, says ``ready()``), the stream itself
  records every frame at the camera's full resolution and rate into runs/frames/<id>/: full.mp4, full.jsonl (one line
  per frame: index, capture time, bridge step) and a 480 px NNNNN.jpg preview per frame, which the console scrubs.
  Model inputs are made from full.mp4 afterwards (``python -m yam_console.frames``).
- Otherwise the 480 px preview frames the telemetry hub receives are saved (at most the preview rate, ~15 fps).

Controls (the console's buttons, or the teaching handle's while teleop is on, see Session._handle_buttons): start,
pause, resume, stop. Pausing closes a segment and resuming opens the next one, so a demonstration is a list of
segments over concatenated steps. Each segment names where it came from ("demo" here). That is the hook for DAgger:
a later expert correction is a segment of its own, branching from a rollout at a step and merged back into it.

On stop the demonstration is written as runs/rollouts/<id>.json (``kind`` "demo", no action chunks) with its frames
in runs/frames/<id>/, and the run index (runs/rollouts/index.json) is rebuilt. ``live()`` gives the same shape for the recording so far.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from yam_console import eventlog

REPO = Path(__file__).resolve().parent.parent
ROLLOUTS = REPO / "runs" / "rollouts"
FRAMES = REPO / "runs" / "frames"
POLL_S = 0.1


def r4(a) -> list:
    return np.round(np.asarray(a, dtype=float), 4).tolist()


def make_fk(arm) -> Callable:
    """q7 -> (geom poses, grip frame as a 4x4) on ``arm``: what the recorder saves per step. Posing ``arm`` is
    locked, so give it a model of its own (posing the UI's model from another thread would move the UI's arm)."""
    from yam_console import decode as dc
    from yam_console import kinematics_core as kc
    from yam_console import meshes

    geoms = meshes.mesh_geoms(arm)
    X = dc.grip_in_site(arm)
    lock = threading.Lock()

    def fk(q):
        q = np.asarray(q, dtype=float)
        n = arm.n
        with lock:
            arm.set_opening(float(np.clip(q[n], 0.0, 1.0)) if len(q) > n else 1.0)
            arm.set_q(q[:n])
            solid = meshes.geom_poses(arm, geoms)
            G = kc.fk(arm, q[:n]) @ X
        return solid, G

    return fk


def grip_parts(g) -> tuple:
    """(position, pose [x y z qw qx qy qz] or None) from FK's grip output: a 4x4 frame, or just a position."""
    g = np.asarray(g, dtype=float)
    if g.shape == (4, 4):
        from yam_console import kinematics_core as kc

        return g[:3, 3], [round(float(v), 5) for v in (*g[:3, 3], *kc.R_to_quat(g[:3, :3]))]
    return g, None


def add_grip_poses(run_id: str, arm_spec=("yam", "linear_4310", "grasp_site")) -> bool:
    """Give a saved demonstration ``grip_pose`` (the grip frame's pose at every step) if it lacks one: recordings
    made before poses were saved. FK of its measured joints on its own end effector. True if it was changed."""
    from yam_console import kinematics_core as kc

    path = ROLLOUTS / f"{run_id}.json"
    run = json.loads(path.read_text())
    if run.get("kind") != "demo" or run.get("grip_pose") or not run.get("measured"):
        return False
    fk = make_fk(kc.load_arm(*arm_spec, run["end_effector"]))
    run["grip_pose"] = [grip_parts(fk(q)[1])[1] for q in run["measured"]]
    path.write_text(json.dumps(run, separators=(",", ":")))
    return True


class DemoRecorder:
    """``link``: the ArmLink. ``telemetry``: the TelemetryHub (frames), or None. ``model``: a callable returning
    (end effector key, a function q7 -> (geom poses, grip position)) for FK, on a model of its own (thread-safe)."""

    def __init__(self, link, telemetry, model: Callable[[], tuple], capture=None) -> None:
        self.link = link
        self.telemetry = telemetry
        self.capture = capture  # the CameraLauncher: full-resolution recording by the camera stream, when it can
        self.model = model
        self.status = "idle"  # idle | recording | paused | saving
        self.message = ""
        self.last_saved: Optional[str] = None
        self._lock = threading.Lock()
        self._reset()
        self._thread = threading.Thread(target=self._run, name="demo-recorder", daemon=True)
        self._stop = threading.Event()
        self._thread.start()

    def _reset(self) -> None:
        self.id: Optional[str] = None
        self.created: Optional[str] = None
        self.hz = 20.0
        self.rows: Dict[str, list] = {"bridge_step": [], "measured": [], "commanded": [], "leader": [], "teleop": []}
        self.segments: List[dict] = []
        self.frames: List[tuple] = []  # (obs_step, receive time) per saved frame, in order
        self._last_step: Optional[int] = None
        self._frame_seq = -1
        self._camera: Optional[str] = None
        self._fk_cache: List[tuple] = []
        self._full = False  # the camera stream records full-resolution video (else hub preview frames are saved)
        self._index_pos = 0  # how far full.jsonl has been read
        self._capture_info: Optional[dict] = None
        self._stall_said = False

    # ------------------------------------------------------------------ controls

    def start(self, note: str = "") -> bool:
        s = self.link.snapshot()
        if not s.connected:
            self._say("Not connected to the bridge: nothing to record.", "warn")
            return False
        with self._lock:
            if self.status != "idle":
                return False
            self._reset()
            self.created = datetime.now().astimezone().isoformat(timespec="seconds")
            self.id = "demo-" + datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
            self.hz = float((s.info or {}).get("hz", 20.0))
            self.note = note or ("teleop demonstration" if s.teleop else "demonstration")
            self._last_step = s.step
            self.segments.append({"kind": "demo", "start": 0, "end": None, "bridge_start": s.step})
            (FRAMES / self.id).mkdir(parents=True, exist_ok=True)
            self._full = bool(self.capture is not None and self.capture.ready())
            if self._full:
                self.capture.record_start(self.id, FRAMES / self.id)
            self.status = "recording"
        cam = self.capture.capture_status() if self._full else None
        how = (f"camera at full resolution ({cam['size'][0]}x{cam['size'][1]})" if cam and cam.get("size")
               else "camera preview frames" if self.telemetry is not None else "no camera")
        self._say(f"Recording {self.id} from bridge step {s.step}, {how}.", "ok")
        return True

    def pause(self) -> bool:
        with self._lock:
            if self.status != "recording":
                return False
            self.segments[-1]["end"] = len(self.rows["bridge_step"])
            self.status = "paused"
        self._say(f"Paused after {self._duration():.1f} s.", "ok")
        return True

    def resume(self) -> bool:
        s = self.link.snapshot()
        with self._lock:
            if self.status != "paused":
                return False
            self._last_step = s.step  # what happened while paused is left out
            self.segments.append({"kind": "demo", "start": len(self.rows["bridge_step"]), "end": None,
                                  "bridge_start": s.step})
            self.status = "recording"
        self._say("Recording again.", "ok")
        return True

    def stop(self) -> Optional[str]:
        with self._lock:
            if self.status not in ("recording", "paused"):
                return None
            if self.segments and self.segments[-1]["end"] is None:
                self.segments[-1]["end"] = len(self.rows["bridge_step"])
            self.status = "saving"
        try:
            if self._full:
                self._finish_capture()
            rid = self._save()
            self.last_saved = rid
            self._say(f"Saved {rid}: {self._duration():.1f} s, {len(self.frames)} frames, {len(self.segments)} "
                      f"segment{'s' if len(self.segments) != 1 else ''}. It is in Runs.", "ok")
        except Exception as exc:
            rid = None
            self._say(f"Saving the demonstration failed: {exc}", "fault")
        with self._lock:
            self.status = "idle"
        return rid

    def discard(self) -> None:
        with self._lock:
            if self.status not in ("recording", "paused"):
                return
            self.status = "idle"
        if self._full:
            self.capture.record_stop()
            time.sleep(0.5)  # the stream closes the video within a control poll (0.25 s)
        import shutil

        shutil.rmtree(FRAMES / self.id, ignore_errors=True)
        self._say(f"Discarded {self.id}.", "warn")

    # ------------------------------------------------------------------ collecting

    def _run(self) -> None:
        while not self._stop.wait(POLL_S):
            if self.status != "recording":
                continue
            try:
                self._pull_steps()
                if self._full:
                    self._pull_index()
                    self._check_capture()
                else:
                    self._pull_frame()
            except Exception as exc:  # keep recording through a hiccup; the event log says what happened
                eventlog.log("record", f"collecting failed: {exc}", "warn")

    def _pull_steps(self) -> None:
        # Everything since the last step taken, plus a margin: a slow poll must not leave a gap.
        behind = max(0, self.link.snapshot().step - (self._last_step or 0))
        log = self.link.bridge_log(int(max(self.hz * 5, behind + self.hz)))
        if not log or "step" not in log or len(log["step"]) == 0:
            return
        steps = np.asarray(log["step"], dtype=int)
        with self._lock:
            if self.status != "recording":
                return
            new = steps > (self._last_step if self._last_step is not None else -1)
            for i in np.flatnonzero(new):
                self.rows["bridge_step"].append(int(steps[i]))
                self.rows["measured"].append(np.asarray(log["measured"][i], dtype=float))
                self.rows["commanded"].append(np.asarray(log["target"][i], dtype=float))
                lead = log.get("leader")
                self.rows["leader"].append(np.asarray(lead[i], dtype=float) if lead is not None else None)
                self.rows["teleop"].append(bool(log["teleop"][i]) if "teleop" in log else False)
            if new.any():
                self._last_step = int(steps[new].max())

    def _pull_frame(self) -> None:
        if self.telemetry is None:
            return
        snap = self.telemetry.snapshot()
        if snap.frame_seq == self._frame_seq or not snap.frames:
            return
        self._frame_seq = snap.frame_seq
        name = self._camera if self._camera in snap.frames else sorted(snap.frames)[0]
        self._camera = name
        f = snap.frames[name]
        if self.frames and f.t_recv <= self.frames[-1][1]:
            return  # the newest frame is one we already have
        n = len(self.frames)
        (FRAMES / self.id / f"{n:05d}.jpg").write_bytes(f.jpeg)
        self.frames.append((int(f.obs_step), float(f.t_recv)))

    def _pull_index(self) -> None:
        """New lines of the stream's frame index (full.jsonl): one per full-resolution frame, preview JPEG alongside."""
        path = FRAMES / self.id / "full.jsonl"
        try:
            with open(path, "rb") as f:
                f.seek(self._index_pos)
                data = f.read()
        except OSError:
            return
        end = data.rfind(b"\n") + 1  # whole lines only; the rest is still being written
        for line in data[:end].splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            self.frames.append((int(row["step"]), float(row["t"])))
        self._index_pos += end
        if self._camera is None and self.telemetry is not None:
            names = sorted(self.telemetry.snapshot().frames)
            self._camera = names[0] if names else None

    def _check_capture(self) -> None:
        """Say so once if the camera stops sending frames mid-recording (the stream reopens the phone itself)."""
        st = self.capture.capture_status() if self.capture is not None else None
        stalled = bool(st and st.get("stalled")) or st is None
        if stalled and not self._stall_said:
            self._say("The camera stopped sending frames; this recording has no video until it is back.", "warn")
        elif not stalled and self._stall_said:
            self._say("Camera frames are back.", "ok")
        self._stall_said = stalled

    def _finish_capture(self, timeout: float = 5.0) -> None:
        """Ask the stream to close the recording, wait for its capture.json, and read the rest of the index."""
        self.capture.record_stop()
        done = FRAMES / self.id / "capture.json"
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end and not done.exists():
            time.sleep(0.1)
        try:
            self._capture_info = json.loads(done.read_text())
        except (OSError, ValueError):
            self._say("The camera stream did not close its video in time; saving what is indexed.", "warn")
        self._pull_index()

    # ------------------------------------------------------------------ building the run

    def _duration(self) -> float:
        return len(self.rows["bridge_step"]) / self.hz if self.hz else 0.0

    def _frame_per_step(self, bridge_steps: List[int]) -> List[int]:
        """The newest frame captured by each step (frames carry the bridge step they were captured at)."""
        if not self.frames:
            return []
        obs = np.array([f[0] for f in self.frames])
        if obs.max() <= 0:  # untagged frames (camera_stream without --bridge): spread them evenly
            return [int(round(i * (len(obs) - 1) / max(len(bridge_steps) - 1, 1))) for i in range(len(bridge_steps))]
        idx = np.searchsorted(obs, np.asarray(bridge_steps), side="right") - 1
        return [int(i) for i in np.clip(idx, 0, len(obs) - 1)]

    def _fk(self, upto: int) -> None:
        """Extend the FK cache (geom poses, grip positions measured and commanded, the measured grip pose) to the
        first ``upto`` steps."""
        _, fk = self.model()
        while len(self._fk_cache) < upto:
            i = len(self._fk_cache)
            solid, grip = fk(self.rows["measured"][i])
            _, grip_cmd = fk(self.rows["commanded"][i])
            pos, pose = grip_parts(grip)
            pos_cmd, _ = grip_parts(grip_cmd)
            self._fk_cache.append(([[round(v, 4) for v in g] for g in solid], r4(pos), r4(pos_cmd), pose))

    def _as_rollout(self, final: bool) -> dict:
        with self._lock:
            n = len(self.rows["bridge_step"])
            rows = {k: list(v[:n]) for k, v in self.rows.items()}
            segments = [dict(s, end=s["end"] if s["end"] is not None else n) for s in self.segments]
        self._fk(n)
        key, _ = self.model()
        fk = self._fk_cache[:n]
        frame = self._frame_per_step(rows["bridge_step"])
        out = {
            "kind": "demo",
            "source": "teleop demonstration" if any(rows["teleop"]) else "demonstration",
            "end_effector": key,
            "hz": self.hz,
            "H": 0,
            "s": 0,
            "steps": n,
            "geoms": len(fk[0][0]) if fk else 0,
            "chunks": [],
            "segments": segments,
            "bridge_step": rows["bridge_step"],
            "measured": r4(rows["measured"]) if n else [],
            "commanded": r4(rows["commanded"]) if n else [],
            "leader": [None if q is None else r4(q) for q in rows["leader"]],
            "solid": [f[0] for f in fk],
            "grip_measured": [f[1] for f in fk],
            "grip_commanded": [f[2] for f in fk],
            # The grip frame's full pose at every step (x y z qw qx qy qz): what actions at any rate are cut from.
            "grip_pose": [f[3] for f in fk] if fk and all(f[3] is not None for f in fk) else None,
            "camera": (self._camera_entry(frame) if frame else None),
            "recording": not final,
        }
        out["summary"] = self._summary(out)
        return out

    def _camera_entry(self, frame: List[int]) -> dict:
        cam = {"name": self._camera or "camera", "demo": self.id, "fps": None, "frame": frame}
        if self._full:
            info = self._capture_info or {}
            cam.update(video="full.mp4", index="full.jsonl", size=info.get("size"), fps=info.get("fps_measured"),
                       codec=info.get("codec"))
        elif len(self.frames) > 1:
            span = self.frames[-1][1] - self.frames[0][1]
            cam["fps"] = round((len(self.frames) - 1) / span, 1) if span > 0 else None
        return cam

    def _summary(self, r: dict) -> dict:
        track = [1000 * float(np.linalg.norm(np.subtract(a, b))) for a, b in zip(r["grip_commanded"], r["grip_measured"])]
        return {
            "id": self.id, "created": self.created, "kind": "demo", "demo": "teleop demonstrations",
            "end_effector": r["end_effector"], "note": self.note, "phase": 0, "latency_s": "", "hz": r["hz"],
            "H": 0, "s": 0, "steps": r["steps"], "duration_s": round(r["steps"] / r["hz"], 2) if r["hz"] else 0,
            "chunks": 0, "segments": len(r["segments"]), "frames": len(self.frames),
            "infer_ms_median": 0.0, "infer_ms_max": 0.0, "d_max": 0, "late_chunks": 0, "dry_steps": 0, "ik_failed": 0,
            "tracking_mm_median": round(float(np.median(track)), 1) if track else None,
            "tracking_mm_max": round(float(np.max(track)), 1) if track else None,
        }

    def _save(self) -> str:
        r = self._as_rollout(final=True)
        if r["steps"] == 0:
            raise RuntimeError("no steps were recorded (is the bridge armed? the bridge logs steps only while armed)")
        ROLLOUTS.mkdir(parents=True, exist_ok=True)
        (ROLLOUTS / f"{self.id}.json").write_text(json.dumps(r, separators=(",", ":")))
        from yam_console import mock_rollout

        mock_rollout.write_index()
        return self.id

    def live(self) -> Optional[dict]:
        """The recording so far, as a run (``recording`` true), or None when not recording."""
        if self.status not in ("recording", "paused") or self.id is None:
            return None
        return self._as_rollout(final=False)

    # ------------------------------------------------------------------ view

    def _say(self, text: str, level: str = "dim") -> None:
        self.message, self.level = text, level
        eventlog.log("record", text, {"fault": "error", "warn": "warn"}.get(level, "info"))

    def view(self) -> dict:
        with self._lock:
            n = len(self.rows["bridge_step"])
            return {
                "status": self.status,
                "id": self.id,
                "steps": n,
                "duration_s": round(n / self.hz, 2) if self.hz else 0.0,
                "frames": len(self.frames),
                "segments": len(self.segments),
                "last_saved": self.last_saved,
                "message": self.message,
            }

    def close(self) -> None:
        self._stop.set()


if __name__ == "__main__":
    import sys

    ids = sys.argv[1:] or sorted(p.stem for p in ROLLOUTS.glob("demo-*.json"))
    for rid in ids:
        print(f"{rid}: {'added grip poses' if add_grip_poses(rid) else 'already has them (or is not a demonstration)'}")
