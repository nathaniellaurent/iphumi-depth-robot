"""Controlled evaluation of a tape-in-bowl policy on the arm: N episodes, each on a tape and bowl placement from a fixed
list, each with a time limit, with the tape-in-bowl moment detected for you.

    python bridge/eval_assist.py placements --n 20 --seed 0 --out bridge/eval_placements.json
    python bridge/eval_assist.py preview --placements bridge/eval_placements.json --camera iphumi
    python bridge/eval_assist.py run --placements bridge/eval_placements.json --episodes 1-20 --max-time 120 \
        -- --checkpoint <.../pretrained_model> --camera iphumi --start-q=0,0.445,0.14,0.096,0,0 ...
    python bridge/eval_assist.py summary runs/eval/<session>

Everything after ``--`` goes to bridge/iphumi_rollout.py unchanged (the model and the usual rollout flags). Each
episode is one run of that script, driven from here through its bridge: this file adds no motion of its own except
the slow move back to the start pose between episodes, and every limit of the rollout and of the bridge stays as it is.

One episode:
  1. The arm stands disarmed at the start pose. The popup window shows the phone's live picture with the outlines of
     where the tape and the bowl go (drawn on the table from the arm's pose, the camera's mounting and the measured
     table), and the terminal prints the same positions in centimetres from the centre of the arm's base. You place
     both, then press r: only then is the arm armed and the policy started.
  2. The policy runs. The episode clock counts only time the policy is running.
  3. When the gripper lets go near the bowl after carrying something (Detector), the arm is frozen where it is
     (still armed, holding), the clock stops and a sound plays. c continues (a wrong call), s ends the episode as a
     success, f ends it as a failure. s and f also work at any time without a detection, space freezes by hand.
  4. At the time limit the episode ends as a failure (timeout).
  5. The arm opens the gripper, moves slowly back to the start pose (table-checked), and is disarmed.
Ctrl-C (or q) at any moment disarms the arm, saves the episode under way and the summary, and ends the session.

Results: runs/eval/<session>/ (in robot/): episodes.csv and episodes.jsonl (one row per episode,
appended as you go), each episode's rollout log (npz, with the run_* settings and this file's eval_* fields) and
video, and summary.json. A session can be resumed with --session <name> and a later --episodes range.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import json
import math
import queue
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

USER_REPO = REPO  # robot/: runs/ holds the recordings
DEFAULT_OUT = USER_REPO / "runs" / "eval"
SCENE_JSON = HERE / "sim_scene" / "scene.json"
DEMO_RANGE_CSV = (REPO.parent / "training" / "outputs" / "rollout_analysis_2026-11-25" / "out"
                  / "demos" / "robot_implied_tape_bowl.csv")
DEFAULT_PLACEMENTS = HERE / "eval_placements.json"
LAYOUTS_27NOV = HERE / "eval_layouts_27nov.json"
START_Q = "0,0.445,0.14,0.096,0,0"

# Object sizes (scene.json, measured from the real frames): the tape roll and the bowl, metres.
TAPE_R, TAPE_H = 0.1070 / 2, 0.036
BOWL_RIM_R, BOWL_FOOT_R, BOWL_H = 0.1569 / 2, 0.0778 / 2, 0.0607
# The main camera's intrinsics at the app's 1920 x 1440 (the dataset's K_main; the live ARKit ones agree).
K_FULL = (1426.5668, 1426.5668, 965.01587, 719.81415, 1920, 1440)
CAMERA_SITE = "iphone_main_camera"


# ------------------------------------------------------------------ the table and the camera


class Table:
    """The table surface in the arm's base frame: z = a x + b y + c (scene.json, fitted to 521 views of 16 runs; it
    rises 1.9 degrees towards +x/+y, about -15 mm at (0.45, 0))."""

    def __init__(self, a=0.0289, b=0.0170, c=-0.0278):
        self.a, self.b, self.c = float(a), float(b), float(c)

    @classmethod
    def load(cls, path: Path = SCENE_JSON) -> "Table":
        try:
            return cls(*json.loads(Path(path).read_text())["table"]["plane_z_eq_ax_by_c"])
        except (OSError, KeyError, ValueError):
            return cls()

    def z(self, x, y):
        return self.a * np.asarray(x, dtype=float) + self.b * np.asarray(y, dtype=float) + self.c


def camera_K(width: int, height: int) -> np.ndarray:
    fx, fy, cx, cy, W, H = K_FULL
    sx, sy = width / W, height / H
    return np.array([[fx * sx, 0, (cx + 0.5) * sx - 0.5], [0, fy * sy, (cy + 0.5) * sy - 0.5], [0, 0, 1.0]])


def camera_pose(arm, q) -> np.ndarray:
    """The phone's main camera in the base frame at joints q (OpenCV axes: x right, y down, z forward)."""
    from yam_console.handheld import arm_site_pose

    arm.set_q(np.asarray(q, dtype=float)[: arm.n])
    T = arm_site_pose(arm, CAMERA_SITE)
    if T is None:
        raise ValueError(f"the arm model has no {CAMERA_SITE} site: load the phone end effector")
    return T


def project(T_cam: np.ndarray, K: np.ndarray, P: np.ndarray):
    """Base-frame points [N,3] -> (pixels [N,2], depth along the camera axis [N])."""
    Pc = (np.asarray(P, dtype=float) - T_cam[:3, 3]) @ T_cam[:3, :3]
    z = Pc[:, 2]
    uv = (Pc @ K.T)[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None]
    return uv, z


def ring(table: Table, xy, r: float, h: float, n: int = 90) -> np.ndarray:
    """A horizontal circle of radius r, h above the table, centred over xy: [n,3] in the base frame."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = xy[0] + r * np.cos(t), xy[1] + r * np.sin(t)
    return np.c_[x, y, table.z(x, y) + h]


def outlines(table: Table, tape_xy, bowl_xy) -> list:
    """What the overlay draws: (name, colour BGR, thickness, 3D ring). The tape's bottom and top edges; the bowl's
    rim (thick: the edge to match) and its small foot on the table (thin, seen through the bowl). The real object is
    in place when its edges lie on the rings."""
    return [("tape", (40, 220, 40), 2, ring(table, tape_xy, TAPE_R, 0.0)),
            ("tape", (40, 220, 40), 2, ring(table, tape_xy, TAPE_R, TAPE_H)),
            ("bowl", (40, 40, 240), 2, ring(table, bowl_xy, BOWL_RIM_R, BOWL_H)),
            ("bowl", (40, 40, 240), 1, ring(table, bowl_xy, BOWL_FOOT_R, 0.0))]


def overlay_polys(arm, q, table: Table, place: dict, width: int, height: int) -> list:
    """[(int pixel polyline, colour, thickness)] for the placement's outlines as the camera sees them at joints q."""
    T = camera_pose(arm, q)
    K = camera_K(width, height)
    out = []
    for _, col, th, P in outlines(table, place["tape_xy"], place["bowl_xy"]):
        uv, z = project(T, K, P)
        if np.all(z > 0.02):
            out.append((np.round(uv).astype(np.int32), col, th))
    return out


def cm_text(xy) -> str:
    """A table position as a person measures it: from the centre of the arm's base (the vertical axis it turns
    about), forward along the direction the arm points at joint 1 = 0, and to the left of that seen from behind."""
    f, l = float(xy[0]) * 100, float(xy[1]) * 100
    side = f"{abs(l):.1f} cm {'left' if l >= 0 else 'right'}"
    return f"{f:.1f} cm forward, {side} (straight-line {math.hypot(f, l):.1f} cm from the base centre)"


# ------------------------------------------------------------------ the placements


def real_layouts(scene_json: Path = SCENE_JSON, extra: Optional[Path] = LAYOUTS_27NOV) -> list:
    """Every recorded real layout with both objects: [(tape_xy, bowl_xy, name)]."""
    out = []
    try:
        pl = json.loads(Path(scene_json).read_text())["placements"]
        for k, v in pl.items():
            if v.get("tape_xy") and v.get("bowl_xy"):
                out.append((np.array(v["tape_xy"], float), np.array(v["bowl_xy"], float), "20261125-" + k))
    except (OSError, KeyError, ValueError):
        pass
    if extra is not None and Path(extra).is_file():
        for k, v in json.loads(Path(extra).read_text()).items():
            if v.get("tape") and v.get("bowl"):
                out.append((np.array(v["tape"]["xy"], float), np.array(v["bowl"]["xy"], float), "20261127-" + k))
    return out


def demo_box(path: Path = DEMO_RANGE_CSV, margin: float = TAPE_R) -> tuple:
    """(x range, y range) of the demonstrations' grasp and release points (5th..95th percentile), widened by the
    tape's radius: the grasp point sits on the roll's wall, not at its centre."""
    lo, hi = np.array([0.425, -0.128]), np.array([0.730, 0.171])
    try:
        rows = list(csv.DictReader(open(path)))
        val = {(r["point"], r["axis"]): (float(r["p5"]), float(r["p95"])) for r in rows if r["p5"]}
        xs = [val[(p, "x_cm")] for p in ("grasp", "release")]
        ys = [val[(p, "y_cm")] for p in ("grasp", "release")]
        lo = np.array([min(a for a, _ in xs), min(a for a, _ in ys)]) / 100
        hi = np.array([max(b for _, b in xs), max(b for _, b in ys)]) / 100
    except (OSError, KeyError, ValueError):
        pass
    return (lo[0] - margin, hi[0] + margin), (lo[1] - margin, hi[1] + margin)


def reachable(arm, q_start: np.ndarray, xy, h: float, table: Table, pitch_deg: float = 55.0,
              tol: float = 0.004) -> bool:
    """Can the arm put the point between its fingertips h above the table over xy, with the fingers pointing
    ``pitch_deg`` down (the real grasps' median was 59 degrees) and turned towards xy about the base, give or take
    30 degrees? IK from the start pose, the rollout's own solver."""
    from yam_console import kinematics_core as kc

    R0 = kc.fk(arm, q_start[: arm.n])[:3, :3]
    z0 = R0[:, 2]
    tilt = math.radians(pitch_deg) - math.asin(float(np.clip(-z0[2], -1, 1)))  # extra tilt about the base's y axis
    Ry = np.array([[math.cos(tilt), 0, math.sin(tilt)], [0, 1.0, 0], [-math.sin(tilt), 0, math.cos(tilt)]])
    for dyaw in (0.0, 0.5, -0.5):
        yaw = math.atan2(xy[1], xy[0]) + dyaw
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])
        goal = np.eye(4)
        goal[:3, :3] = Rz @ Ry @ R0
        goal[:3, 3] = [xy[0], xy[1], float(table.z(*xy)) + h]
        q = kc.solve_ik_trace(arm, goal, q_start[: arm.n], max_iters=300).q_final
        if float(np.linalg.norm(kc.fk(arm, q)[:3, 3] - goal[:3, 3])) < tol:
            return True
    return False


def in_view(arm, q_start, table: Table, xy, h: float, size=(960, 720), margin: int = 10) -> bool:
    """Is the centre of an object (h above the table at xy) inside the picture at the start pose?"""
    uv, z = project(camera_pose(arm, q_start), camera_K(*size), np.array([[xy[0], xy[1], float(table.z(*xy)) + h]]))
    return bool(z[0] > 0 and margin <= uv[0, 0] <= size[0] - margin and margin <= uv[0, 1] <= size[1] - margin)


def sample_placements(n: int, seed: int, arm, q_start: np.ndarray, table: Table, layouts: list,
                      jitter: float = 0.02, min_gap: float = 0.18, max_tries: int = 20000) -> tuple:
    """n tape and bowl positions, each a recorded real layout moved by up to ``jitter`` in x and y, kept only if:
    the centres are at least ``min_gap`` apart, both lie inside the demonstrations' range, both are in front of the
    base (x > 0.25 m), the arm can reach a grasp over the tape (3 cm up) and a release over the bowl (15 cm up) from
    the start pose, and both centres are in the picture at the start pose. Alternates the tape left and right of the
    bowl. Returns (placements, what was rejected and why)."""
    rng = np.random.default_rng(seed)
    (x0, x1), (y0, y1) = demo_box()
    out, why = [], {"too close": 0, "outside the demonstrations' range": 0, "behind": 0, "unreachable": 0,
                    "not in view at the start pose": 0}

    def inside(p):
        return x0 <= p[0] <= x1 and y0 <= p[1] <= y1

    tries = 0
    while len(out) < n and tries < max_tries:
        tries += 1
        tape_left = len(out) % 2 == 0  # alternate: tape on the left of the bowl, then on the right
        pool = [L for L in layouts if (L[0][1] > L[1][1]) == tape_left] or layouts
        t, b, name = pool[int(rng.integers(len(pool)))]
        t = t + rng.uniform(-jitter, jitter, 2)
        b = b + rng.uniform(-jitter, jitter, 2)
        if np.linalg.norm(t - b) < min_gap:
            why["too close"] += 1
        elif not (inside(t) and inside(b)):
            why["outside the demonstrations' range"] += 1
        elif min(t[0], b[0]) < 0.25:
            why["behind"] += 1
        elif not (reachable(arm, q_start, t, 0.03, table) and reachable(arm, q_start, b, 0.15, table)):
            why["unreachable"] += 1
        elif not (in_view(arm, q_start, table, t, TAPE_H / 2) and in_view(arm, q_start, table, b, BOWL_H / 2)):
            why["not in view at the start pose"] += 1
        else:
            out.append({"id": f"P{len(out) + 1:02d}", "tape_xy": np.round(t, 4).tolist(),
                        "bowl_xy": np.round(b, 4).tolist(), "from_layout": name,
                        "tape_where": cm_text(t), "bowl_where": cm_text(b),
                        "tape_bowl_cm": round(float(np.linalg.norm(t - b)) * 100, 1)})
    return out, why


def load_placements(path) -> dict:
    d = json.loads(Path(path).read_text())
    for p in d["placements"]:
        p["tape_xy"], p["bowl_xy"] = np.array(p["tape_xy"], float), np.array(p["bowl_xy"], float)
    return d


def parse_range(text: str, n: int) -> List[int]:
    """'1-20', '5', '3-' or '2,4,9' (1-based, as the placement ids count) -> 0-based indices."""
    if not text:
        return list(range(n))
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a) - 1, (int(b) if b else n)))
        else:
            out.append(int(part) - 1)
    bad = [i + 1 for i in out if not 0 <= i < n]
    if bad:
        raise ValueError(f"episodes {bad} are not in the placement list (1..{n})")
    return out


# ------------------------------------------------------------------ success detection


@dataclass
class DetectorParams:
    """When "the tape went into the bowl" is called. Tuned on the labelled real runs of 25 and 27 Nov
    (bridge/eval_detector_check.py)."""

    closed_below: float = 0.5  # gripper command (0 closed .. 1 open) under which the gripper counts as shut
    min_closed_s: float = 0.8  # shut at least this long (a grasp, not a twitch)
    min_lift: float = 0.04  # m the fingertip point rose while shut (it carried something up)
    bowl_radius: float = 0.10  # m from the bowl's centre (flat distance) the fingertip point may be at the release
    min_carry: float = 0.05  # m it came nearer the bowl between the close and the release (carried, not just rose)
    min_height: float = 0.0  # m above the table at the release
    max_height: float = 0.30  # m above the table at the release
    tape_radius: float = 0.0  # m: if > 0, the close must have happened this near the tape's start position


@dataclass
class Detection:
    t: float  # episode clock (s) at the release
    step: int
    xy: list
    height_mm: float
    bowl_mm: float
    lift_mm: float
    closed_s: float
    decision: str = ""  # continued / success / failure / (none yet)


class Detector:
    """A release of the gripper over the bowl after it carried something, from the arm's own signals.

    Fed every bridge state (measured joints, commanded gripper). The gripper's own reading cannot tell a held tape
    from an empty close: on the real logs the motor sits on its command within 0.01 either way (it is position
    controlled and the TPU fingers give), so "holding" is read from what the arm did instead: it shut, rose, carried
    towards the bowl and let go within reach of its rim. The fingertip point is the grasp site, between the
    fingertips; the roll hangs off it by its wall, which is why the radius is wider than the bowl's.
    """

    def __init__(self, arm, table: Table, bowl_xy, tape_xy=None, params: Optional[DetectorParams] = None):
        from yam_console import kinematics_core as kc

        self._fk = lambda q: kc.fk(arm, np.asarray(q, dtype=float)[: arm.n])[:3, 3]
        self.table, self.p = table, params or DetectorParams()
        self.bowl = np.asarray(bowl_xy, dtype=float)
        self.tape = None if tape_xy is None else np.asarray(tape_xy, dtype=float)
        self.closes = 0
        self._shut = None  # while shut: {"t", "p", "h", "hmax"}

    def update(self, t: float, step: int, q_meas, grip_cmd: float) -> Optional[Detection]:
        p = self._fk(q_meas)
        h = float(p[2] - self.table.z(p[0], p[1]))
        if grip_cmd < self.p.closed_below:
            if self._shut is None:
                self._shut = {"t": t, "p": p, "h": h, "hmax": h}
                self.closes += 1
            else:
                self._shut["hmax"] = max(self._shut["hmax"], h)
            return None
        if self._shut is None:
            return None
        s, self._shut = self._shut, None
        closed_s, lift = t - s["t"], s["hmax"] - s["h"]
        d_bowl = float(np.linalg.norm(p[:2] - self.bowl))
        carry = float(np.linalg.norm(s["p"][:2] - self.bowl)) - d_bowl
        ok = (closed_s >= self.p.min_closed_s and lift >= self.p.min_lift and d_bowl <= self.p.bowl_radius
              and carry >= self.p.min_carry and self.p.min_height <= h <= self.p.max_height)
        if ok and self.p.tape_radius > 0 and self.tape is not None:
            ok = float(np.linalg.norm(s["p"][:2] - self.tape)) <= self.p.tape_radius
        if not ok:
            return None
        return Detection(t=round(t, 2), step=int(step), xy=np.round(p[:2], 4).tolist(), height_mm=round(h * 1000, 1),
                         bowl_mm=round(d_bowl * 1000, 1), lift_mm=round(lift * 1000, 1), closed_s=round(closed_s, 2))


# ------------------------------------------------------------------ bookkeeping


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """95% confidence interval of a success rate k/n (Wilson's: sensible at small n and at 0 or n)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - w), min(1.0, c + w)


CSV_FIELDS = ["session", "model", "episode", "placement_id", "tape_x", "tape_y", "bowl_x", "bowl_y", "started",
              "outcome", "success", "how", "active_s", "frozen_s", "detections", "first_detection_s", "continues",
              "closes", "max_time_s", "dry_run", "npz", "video", "run_checkpoint", "run_denoise_steps",
              "run_smooth_rows", "run_execution_horizon", "run_rtc", "run_phone", "note"]
SCORED = ("success", "timeout", "failure")  # outcomes that count towards a success rate


def append_record(folder: Path, rec: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "episodes.jsonl", "a") as f:
        f.write(json.dumps(rec, default=_jsonable) + "\n")
    new = not (folder / "episodes.csv").exists()
    with open(folder / "episodes.csv", "a", newline="") as f:
        w = csv.DictWriter(f, CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: rec.get(k, "") for k in CSV_FIELDS})


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


def read_records(folders) -> list:
    recs = []
    for f in folders:
        p = Path(f) / "episodes.jsonl" if Path(f).is_dir() else Path(f)
        if p.is_file():
            recs += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return recs


def summarize(recs: list) -> dict:
    """Per model: the newest scored record of each placement (a re-run replaces the old one), the success rate and
    its 95% interval, and what the operator had to do."""
    by_model = {}
    for r in recs:
        if r.get("dry_run") or r.get("outcome") not in SCORED:
            continue
        by_model.setdefault(r["model"], {})[r["placement_id"]] = r
    out = {}
    for model, per in by_model.items():
        rs = list(per.values())
        k = sum(bool(r["success"]) for r in rs)
        lo, hi = wilson(k, len(rs))
        t_ok = [r["active_s"] for r in rs if r["success"]]
        out[model] = {"episodes": len(rs), "successes": k, "rate": round(k / len(rs), 3),
                      "ci95": [round(lo, 3), round(hi, 3)],
                      "timeouts": sum(r["outcome"] == "timeout" for r in rs),
                      "operator_failures": sum(r["outcome"] == "failure" for r in rs),
                      "median_time_to_success_s": round(float(np.median(t_ok)), 1) if t_ok else None,
                      "auto_detected_successes": sum(r["success"] and r.get("how") == "detected" for r in rs),
                      "successes_marked_by_hand": sum(r["success"] and r.get("how") == "by hand" for r in rs),
                      "false_detections_continued": sum(int(r.get("continues", 0)) for r in rs),
                      "placements": sorted(per)}
    return out


def print_summary(summ: dict) -> None:
    if not summ:
        print("No scored episodes yet")
    for model, s in summ.items():
        print(f"{model}: {s['successes']}/{s['episodes']} succeeded = {s['rate'] * 100:.0f}% "
              f"(95% interval {s['ci95'][0] * 100:.0f}-{s['ci95'][1] * 100:.0f}%); {s['timeouts']} timed out, "
              f"{s['operator_failures']} marked failed; successes detected {s['auto_detected_successes']}, marked by "
              f"hand {s['successes_marked_by_hand']}; wrong detections continued {s['false_detections_continued']}"
              + (f"; median time to success {s['median_time_to_success_s']} s"
                 if s["median_time_to_success_s"] else ""))


# ------------------------------------------------------------------ sounds and keys


class Sounds:
    """macOS system sounds, played without waiting (afplay)."""

    FILES = {"detected": "Glass", "success": "Hero", "timeout": "Basso", "failure": "Funk", "ready": "Ping",
             "stopped": "Sosumi"}

    def __init__(self, on: bool = True):
        self.on = on and sys.platform == "darwin"
        self.played = []  # (kind) in order, for tests

    def play(self, kind: str) -> None:
        self.played.append(kind)
        if self.on:
            with contextlib.suppress(OSError):
                subprocess.Popen(["afplay", f"/System/Library/Sounds/{self.FILES[kind]}.aiff"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


KEY_HELP = {"ready": "r = arm and start   n = next placement   q = quit",
            "running": "s = success   f = failure   space = freeze   q = stop",
            "frozen": "c = continue   s = success   f = failure   q = stop",
            "busy": "q = stop"}


class Keys:
    """Single key presses from the popup window and from this terminal (no Enter needed in a terminal)."""

    def __init__(self):
        self.q = queue.Queue()
        self._tty = None

    def put(self, k: str) -> None:
        self.q.put(k)

    def get(self) -> Optional[str]:
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None

    def clear(self) -> None:
        while self.get() is not None:
            pass

    def read_terminal(self) -> None:
        """Feed key presses typed in this terminal. Ctrl-C keeps working (cbreak, not raw)."""
        if not sys.stdin.isatty():
            return
        import termios
        import tty

        fd = sys.stdin.fileno()
        self._tty = (fd, termios.tcgetattr(fd))
        tty.setcbreak(fd)

        def run():
            while True:
                ch = sys.stdin.read(1)
                if not ch:
                    return
                self.put(ch)

        threading.Thread(target=run, name="eval-keys", daemon=True).start()

    def restore_terminal(self) -> None:
        if self._tty is not None:
            import termios

            with contextlib.suppress(Exception):
                termios.tcsetattr(self._tty[0], termios.TCSADRAIN, self._tty[1])
            self._tty = None


def compose(frame: np.ndarray, st: dict) -> np.ndarray:
    """The window's picture: the frame with the outlines drawn on it, and a band of text under it."""
    import cv2

    img = frame.copy()
    for pts, col, th in st.get("polys", []):
        cv2.polylines(img, [np.asarray(pts, np.int32)], True, col, th, cv2.LINE_AA)
    band = np.zeros((96, img.shape[1], 3), np.uint8)
    band[:] = st.get("band", (30, 30, 30))
    for i, line in enumerate(st.get("lines", [])[:4]):
        cv2.putText(band, line, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([img, band])


def _window_main(frames, status, keys, title, headless=""):
    """The popup window, in a process of its own (on macOS a window must live on its process's main thread, and the
    rollout owns this one). Shows the newest frame with the newest status drawn on it; key presses go back.
    headless (tests): no window; each picture is written to that file instead, and a status's "key" is sent back."""
    import cv2

    if not headless:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 960, 760)
    frame, st = np.full((480, 640, 3), 40, np.uint8), {}
    while True:
        with contextlib.suppress(queue.Empty):
            while True:
                frame = frames.get_nowait()
        with contextlib.suppress(queue.Empty):
            while True:
                st = status.get_nowait()
                if st is None:
                    if not headless:
                        cv2.destroyAllWindows()
                    return
        img = compose(frame, st)
        if headless:
            cv2.imwrite(headless, img)
            if st.pop("key", None):
                keys.put(st.get("echo", "?"))
            time.sleep(0.03)
            continue
        cv2.imshow(title, img)
        k = cv2.waitKey(30)
        if k != -1 and (k & 0xFF) != 0xFF:
            keys.put(" " if k & 0xFF == 32 else chr(k & 0xFF).lower())


class Window:
    """Live camera, overlay, episode, clock and key hints in a popup (OpenCV). ``None`` frames source: no window."""

    W, H = 640, 480

    def __init__(self, cam, keys: Keys, title: str = "evaluation", headless: str = ""):
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.frames, self.status, self.keyq = ctx.Queue(2), ctx.Queue(4), ctx.Queue()
        self.proc = ctx.Process(target=_window_main, args=(self.frames, self.status, self.keyq, title, headless),
                                daemon=True)
        self.proc.start()
        self.cam, self.keys = cam, keys
        # A camera that only one thread may read (the Continuity Camera, a recorded episode) is read here only while
        # no episode runs; the phone over USB (iphumi) is read all the time.
        self.may_read = lambda: True if getattr(cam, "shared", False) else self.idle
        self.idle = True
        self._stop = threading.Event()
        threading.Thread(target=self._feed, name="eval-window", daemon=True).start()

    def _feed(self):
        import cv2

        while not self._stop.is_set():
            ok, bgr = self.cam.read() if self.may_read() else (False, None)
            if ok and bgr is not None:
                with contextlib.suppress(queue.Full):
                    self.frames.put_nowait(cv2.resize(bgr, (self.W, self.H), interpolation=cv2.INTER_AREA))
            with contextlib.suppress(queue.Empty):
                while True:
                    self.keys.put(self.keyq.get_nowait())
            self._stop.wait(0.07)

    def show(self, st: dict) -> None:
        with contextlib.suppress(queue.Full):
            self.status.put_nowait(st)

    def close(self) -> None:
        self._stop.set()
        with contextlib.suppress(Exception):
            self.status.put(None, timeout=0.5)
        self.proc.join(timeout=2.0)
        if self.proc.is_alive():
            self.proc.terminate()


# ------------------------------------------------------------------ the bridge as the rollout sees it


class EpisodeEnded(Exception):
    pass


class EvalBridge:
    """The bridge client handed to the rollout script, with this evaluation in between.

    Everything is passed through, except:
      arm()      refused unless the operator pressed the ready key for this episode;
      state()    also feeds the success detector, the clock and the window, reads the operator's keys, and freezes
                 or ends the episode (a freeze happens INSIDE this call: the rollout's loop simply does not get its
                 answer until the operator decides, so it plans nothing meanwhile);
      submit()   a chunk planned from an observation made before a freeze is refused as stale (the arm has held
                 since), so the first chunk after "continue" is planned fresh from where the arm is;
      disarm()   at the end of an episode that this evaluation ended (success, failure, timeout) the arm is kept armed
                 and holding, and kept alive, so it can be brought back to the start pose; after Ctrl-C, q, or any
                 error it disarms as always;
      close()    the connection stays open for the next episode.
    All calls go through one lock: a keep-alive thread may talk to the bridge while the rollout saves its files.
    """

    def __init__(self, inner, session: "Session"):
        self.b, self.s = inner, session
        self.lock = threading.RLock()
        self.ready = False
        self._alive = None

    # ---- passed through
    def info(self):
        with self.lock:
            return self.b.info()

    def log(self, last_n=0):
        with self.lock:
            lg = self.b.log(last_n)
        ep = self.s.ep
        if ep is not None and last_n == 2:
            ep.observed_since_resume = True
        return lg

    def stats(self, reset=False):
        with self.lock:
            res = self.b.stats(reset)
        if reset and self.s.ep is not None:
            self.s.ep.start_clock()  # the rollout resets the stats once, right before its loop: the clock starts
        return res

    def raw_state(self):
        with self.lock:
            return self.b.state()

    def close(self):
        pass

    # ---- with the evaluation in between
    def arm(self):
        if not self.ready:
            return {"refused": "the evaluation arms the arm only after the operator's ready key"}
        self.ready = False
        with self.lock:
            res = self.b.arm()
        if not res.get("refused") and self.s.ep is not None:
            self.s.ep.armed = True
        return res

    def disarm(self):
        ep = self.s.ep
        if ep is not None and ep.outcome in SCORED and not ep.stop_session:
            self.hold()
            self.keep_alive(True)
            return {"step": int(self.raw_state()["step"]), "kept_armed": True}
        self.keep_alive(False)
        with self.lock:
            res = self.b.disarm()
        if ep is not None:
            ep.armed = False
        return res

    def really_disarm(self):
        self.keep_alive(False)
        with self.lock:
            return self.b.disarm()

    def state(self):
        st = self.raw_state()
        ep = self.s.ep
        if ep is not None:
            st = ep.on_state(st)
        else:
            self.s.on_idle_state(st)
        return st

    def submit_chunk(self, start_step, actions):
        ep = self.s.ep
        if ep is not None and ep.resumed and not ep.observed_since_resume:
            with self.lock:
                k = int(self.b.state()["step"])
            return {"accepted": False, "reason": "stale", "step": k, "delay": 0, "why": "planned before a freeze"}
        with self.lock:
            res = self.b.submit_chunk(start_step, actions)
        if ep is not None and res.get("accepted"):
            ep.plan_end = int(start_step) + len(actions)
        return res

    def hold(self):
        """Hold the arm where it is commanded now (the target, not the measured pose: the arm hangs a little under
        its target, and holding where it hangs would let it sink)."""
        with self.lock:
            st = self.b.state()
            if not st["armed"]:
                return st
            q = np.asarray(st["target"], dtype=float)
            self.b.submit_chunk(int(st["step"]) + 1, np.stack([q, q]))
            return st

    def keep_alive(self, on: bool):
        """While the rollout writes its files nothing else talks to the bridge, and a bridge that hears nothing for
        its client timeout (1 s) disarms: this thread keeps it in contact until the arm has been brought home."""
        if on and self._alive is None:
            stop = threading.Event()

            def run():
                while not stop.wait(0.15):
                    with contextlib.suppress(Exception):
                        self.raw_state()

            t = threading.Thread(target=run, name="eval-keepalive", daemon=True)
            t.start()
            self._alive = (stop, t)
        elif not on and self._alive is not None:
            self._alive[0].set()
            self._alive[1].join(timeout=1.0)
            self._alive = None


# ------------------------------------------------------------------ one episode


class Episode:
    """What happens during one rollout run: the clock (paused while frozen), detections, freezes, the end."""

    def __init__(self, session: "Session", index: int, place: dict):
        self.s, self.index, self.place = session, index, place
        self.det = Detector(session.arm, session.table, place["bowl_xy"], place["tape_xy"], session.det_params)
        self.armed = False
        self.t_start = None  # monotonic time the clock started
        self.frozen_s = 0.0
        self.outcome, self.how, self.stop_session = None, "", False
        self.detections: List[Detection] = []
        self.freezes = []  # (clock time, seconds, why)
        self.freeze_spans = []  # (monotonic start, end) of each freeze
        self.resumed = False
        self.observed_since_resume = True
        self.plan_end = -1
        self.frozen = False

    def start_clock(self):
        if self.t_start is None:
            self.t_start = time.monotonic()

    def clock(self) -> float:
        return 0.0 if self.t_start is None else time.monotonic() - self.t_start - self.frozen_s

    def end(self, outcome: str, how: str = "", stop_session: bool = False):
        """End the episode from inside the rollout's loop: through its own Ctrl-C path (it saves everything)."""
        self.outcome, self.how, self.stop_session = outcome, how, stop_session
        if outcome in SCORED and self.armed:
            self.s.bridge.hold()
        self.s.sounds.play({"success": "success", "timeout": "timeout", "failure": "failure"}.get(outcome, "stopped"))
        raise KeyboardInterrupt

    def on_state(self, st: dict) -> dict:
        s = self.s
        if self.outcome is not None:  # ended: the rollout is saving, or the arm is going home
            s.show_status(self, st)
            return st
        if self.t_start is None and s.dry_run:
            self.start_clock()  # never armed: the clock runs from the first look at the bridge
        key = s.next_key("running", {"episode": self.index, "clock": self.clock(), "closes": self.det.closes,
                                     "started": self.t_start is not None})
        if key == "q":
            self.end("aborted", "q", stop_session=True)
        if self.t_start is None:  # before the policy's loop (moving to the start pose, warming up)
            s.show_status(self, st)
            return st
        if key == "s":
            self.end("success", "by hand")
        if key == "f":
            self.end("failure", "by hand")
        if key == " ":
            st = self.freeze("frozen by hand", st)
        if self.clock() >= s.max_time:
            self.end("timeout", "time limit")
        if self.armed or s.dry_run:
            d = self.det.update(self.clock(), int(st["step"]), st["joint_pos"], float(st["target"][s.gi]))
            if d is not None:
                self.detections.append(d)
                s.say(f"  episode clock {d.t:.1f} s: the gripper let go {d.bowl_mm:.0f} mm from the bowl's centre, "
                      f"{d.height_mm:.0f} mm above the table, after carrying for {d.closed_s:.1f} s: tape in the bowl?")
                s.sounds.play("detected")
                st = self.freeze("detected", st, d)
        s.show_status(self, st)
        return st

    def freeze(self, why: str, st: dict, det: Optional[Detection] = None) -> dict:
        """Hold the arm still (armed), stop the clock, and wait for the operator. Returns a fresh state."""
        s = self.s
        t0, clock0 = time.monotonic(), self.clock()
        if self.armed:
            s.bridge.hold()
        self.frozen = True
        s.say(f"  FROZEN ({why}) at {clock0:.1f} s: c = continue, s = success, f = failure")
        try:
            while True:
                st = s.bridge.raw_state()  # also keeps the bridge's client timeout fed
                if self.armed and not st["armed"]:
                    s.say("  the bridge disarmed itself while frozen")
                    self.end("aborted", "bridge disarmed", stop_session=True)
                s.show_status(self, st, frozen=why)
                key = s.next_key("frozen", {"episode": self.index, "clock": clock0, "detection": det})
                if key == "q":
                    self.end("aborted", "q", stop_session=True)
                if key in ("s", "f"):
                    if det is not None:
                        det.decision = "success" if key == "s" else "failure"
                    self.frozen_s += time.monotonic() - t0
                    self.freezes.append((round(clock0, 2), round(time.monotonic() - t0, 2), why))
                    self.end("success" if key == "s" else "failure", "detected" if det is not None and key == "s"
                             else "by hand")
                if key == "c":
                    # Continue only once the plan the arm was on has run out at the bridge, so the rollout plans
                    # the next chunk afresh from where the arm holds (nothing left to hand over).
                    while int(s.bridge.raw_state()["step"]) < self.plan_end + 1:
                        time.sleep(0.02)
                    if det is not None:
                        det.decision = "continued"
                    break
                time.sleep(0.03)
        finally:
            self.frozen = False
            self.freeze_spans.append((t0, time.monotonic()))
        self.frozen_s += time.monotonic() - t0
        self.freezes.append((round(clock0, 2), round(time.monotonic() - t0, 2), why))
        self.resumed, self.observed_since_resume = True, False
        s.say(f"  continuing at {self.clock():.1f} s")
        return s.bridge.raw_state()


# ------------------------------------------------------------------ the session


def load_rollout(path: Path):
    spec = importlib.util.spec_from_file_location("iphumi_rollout_eval", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class Kept:
    """A camera (or depth stream) kept open for the whole session: the rollout's release() at the end of each episode
    does nothing; close() really closes it."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def release(self):
        pass

    def close(self):
        with contextlib.suppress(Exception):
            self._inner.release()


@dataclass
class SessionConfig:
    placements: Path
    episodes: List[int]
    max_time: float
    out: Path
    session: str
    model: str
    rollout_args: list
    dry_run: bool = False
    start_q: np.ndarray = field(default_factory=lambda: np.array([float(v) for v in START_Q.split(",")]))
    start_gripper: float = 0.92
    open_gripper: float = 1.0
    home_speed: float = 0.6
    lift_to: float = 0.12
    home_table_z: float = -0.022
    home_clearance: float = 0.010
    allow_sim: bool = False


class Session:
    """The evaluation: episodes in order, the operator in the loop, the records."""

    def __init__(self, cfg: SessionConfig, rollout, inner_bridge, camera, keys: Keys, sounds: Sounds,
                 window: Optional[Window] = None, responder: Optional[Callable] = None, out=print):
        from yam_console import kinematics_core as kc

        self.cfg, self.r, self.keys, self.sounds, self.window = cfg, rollout, keys, sounds, window
        self.responder = responder  # tests: (prompt kind, context) -> key or None, asked whenever a key could matter
        self._out = out
        self.arm = kc.load_arm(end_effector="umi_phone_plate_20deg")
        self.table = Table.load()
        self.det_params = DetectorParams()
        self.dry_run, self.max_time = cfg.dry_run, cfg.max_time
        self.plist = load_placements(cfg.placements)
        self.cam = camera
        self.bridge = EvalBridge(inner_bridge, self)
        info = self.bridge.info()
        self.hz, self.gi = float(info["hz"]), int(info["gripper_index"])
        self.ep: Optional[Episode] = None
        self.folder = cfg.out / cfg.session
        self.records = []
        self.stop_requested = False
        self._last_ui, self._idle_place, self._idle_lines = 0.0, None, None

    # ---- operator interface
    def say(self, text: str) -> None:
        self._out(text)

    def next_key(self, kind: str, ctx: dict) -> Optional[str]:
        k = self.keys.get()
        if k is None and self.responder is not None:
            k = self.responder(kind, ctx)
        return k

    def show_status(self, ep: Optional[Episode], st: dict, frozen: str = "", lines=None, place=None,
                    force: bool = False) -> None:
        if self.window is None:
            return
        now = time.monotonic()
        if now - self._last_ui < 0.2 and not force:
            return
        self._last_ui = now
        place = place if place is not None else (ep.place if ep is not None else None)
        polys = []
        if place is not None:
            q = np.asarray(st["joint_pos"], dtype=float)
            polys = overlay_polys(self.arm, q, self.table, place, Window.W, Window.H)
        band = (30, 30, 30)
        if lines is None:
            n = len(self.cfg.episodes)
            head = f"episode {ep.index + 1} ({ep.place['id']}), {self.cfg.model}" if ep else ""
            if frozen:
                lines = [head, f"FROZEN ({frozen}) at {ep.clock():.1f} s of {self.max_time:.0f} s", KEY_HELP["frozen"]]
                band = (0, 90, 160)
            elif ep is not None and ep.outcome is not None:
                lines = [head, f"ended: {ep.outcome} at {ep.clock():.1f} s; saving, then back to the start pose",
                         KEY_HELP["busy"]]
            elif ep is not None:
                more = f", closes so far {ep.det.closes}" if ep.t_start else ", starting"
                lines = [head, f"running {ep.clock():.1f} s of {self.max_time:.0f} s{more}", KEY_HELP["running"]]
                band = (40, 100, 40)
            else:
                lines = [f"{n} episodes", "", KEY_HELP["busy"]]
        self.window.show({"polys": polys, "lines": lines, "band": band})

    def on_idle_state(self, st: dict) -> None:
        self.show_status(None, st, place=self._idle_place, lines=self._idle_lines)

    # ---- safety checks
    def check_bridge(self) -> None:
        info = self.bridge.info()
        if info.get("sim") and not self.cfg.allow_sim:
            raise SystemExit("This bridge is a simulation (--sim): the evaluation is for the real arm "
                             "(--allow-sim to test against it)")
        if info.get("robot_ok") is False:
            raise SystemExit(f"The bridge reports the robot stopped: {info.get('fault')}")

    def path_problem(self, q_from, q_to) -> Optional[str]:
        """Why the minimum-jerk joint path from q_from to q_to would be unsafe for the table, or None."""
        guard = self.r.TableGuard(self.arm, self.cfg.home_table_z, self.cfg.home_clearance)
        q_from = np.asarray(q_from, dtype=float)
        rows = []
        for tau in np.linspace(0, 1, 40):
            s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
            q = q_from.copy()
            q[: len(q_to)] = q_from[: len(q_to)] + s * (np.asarray(q_to, dtype=float) - q_from[: len(q_to)])
            rows.append(q)
        i, part, h = guard.first_bad(np.array(rows), q_from, q_from)
        if i is None:
            return None
        return f"the {part} would come to {h * 1000:+.0f} mm from the table"

    # ---- between episodes
    def wait_ready(self, idx: int, place: dict) -> str:
        """Disarmed: show where things go and wait for r (or n to skip ahead, q to quit)."""
        n = len(self.plist["placements"])
        self.say(f"\nEpisode {idx + 1} of the list ({place['id']}, {self.cfg.episodes.index(idx) + 1} of "
                 f"{len(self.cfg.episodes)} in this session)")
        self.say(f"  tape: {place['tape_where']}")
        self.say(f"  bowl: {place['bowl_where']}")
        self.say(f"  ({place['tape_bowl_cm']:.0f} cm apart). Place them on the outlines in the window, then press r. "
                 f"n skips this placement, q quits.")
        self._idle_place = place
        t, b = np.asarray(place["tape_xy"]) * 100, np.asarray(place["bowl_xy"]) * 100
        self._idle_lines = [f"placement {place['id']} ({idx + 1}/{n}): TAPE on the green rings, BOWL on the red",
                            f"from the base centre: tape {t[0]:.0f} cm forward {t[1]:+.0f} cm left, bowl {b[0]:.0f} "
                            f"forward {b[1]:+.0f} left", KEY_HELP["ready"]]
        q = np.asarray(self.bridge.raw_state()["joint_pos"], dtype=float)
        if np.max(np.abs(q[:6] - self.cfg.start_q[:6])) > 0.05:
            self.say("  (the arm is not at the start pose yet: the outlines are drawn for where it is now, which is "
                     "just as right; r first moves it to the start pose)")
        self.sounds.play("ready")
        self.keys.clear()
        while True:
            st = self.bridge.raw_state()
            self.show_status(None, st, place=place, lines=self._idle_lines)
            k = self.next_key("ready", {"episode": idx, "placement": place["id"]})
            if k in ("r", "q", "n"):
                return k
            time.sleep(0.05)

    def go_home(self, after: Optional[Episode]) -> None:
        """Open the gripper where it is, lift straight up if low, move slowly to the start pose, disarm. Each move is
        checked against the table first (the rollout's move_to refuses one that is not)."""
        from yam_console import kinematics_core as kc

        b, cfg = self.bridge, self.cfg
        guard = self.r.TableGuard(self.arm, cfg.home_table_z, cfg.home_clearance)
        try:
            st = b.raw_state()
            if not st["armed"]:
                return
            self.say("  opening the gripper, then back to the start pose (slowly)")
            self.r.move_to(b, np.zeros(0), self.hz, speed=cfg.home_speed, gripper=cfg.open_gripper)
            q = np.asarray(b.raw_state()["target"], dtype=float)
            T = kc.fk(self.arm, q[: self.arm.n])
            h = float(T[2, 3] - self.table.z(T[0, 3], T[1, 3]))
            if h < cfg.lift_to:
                goal = T.copy()
                goal[2, 3] += cfg.lift_to - h
                q_up = kc.solve_ik_trace(self.arm, goal, q[: self.arm.n], max_iters=300).q_final
                if np.linalg.norm(kc.fk(self.arm, q_up)[:3, 3] - goal[:3, 3]) < 0.005 and \
                        np.max(np.abs(q_up - q[: self.arm.n])) < 0.6:
                    self.r.move_to(b, q_up, self.hz, speed=cfg.home_speed, table=guard)
            self.r.move_to(b, cfg.start_q, self.hz, speed=cfg.home_speed, table=guard, gripper=cfg.start_gripper)
        finally:
            b.really_disarm()
            if after is not None:
                after.armed = False

    # ---- one episode
    def run_episode(self, idx: int, place: dict) -> dict:
        cfg, r = self.cfg, self.r
        ep = self.ep = Episode(self, idx, place)
        if self.window is not None:
            self.window.idle = False
        name = f"ep{idx + 1:02d}-{place['id']}-{time.strftime('%Y%m%d-%H%M%S')}"
        npz, mp4 = self.folder / f"{name}.npz", self.folder / f"{name}.mp4"
        self.folder.mkdir(parents=True, exist_ok=True)
        argv = ["iphumi_rollout.py", *cfg.rollout_args, "--duration", str(cfg.max_time * 20 + 3600), "--out", str(npz),
                "--record", str(mp4), "--keep", ""]
        if cfg.dry_run and "--dry-run" not in argv:
            argv.append("--dry-run")
        started = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.bridge.ready = not cfg.dry_run
        guard = r.ShutdownGuard()
        old_argv, sys.argv = sys.argv, argv
        error = None
        try:
            r._run(guard)
        except SystemExit as e:
            error = f"the rollout stopped: {e}"
        except KeyboardInterrupt:
            error = "interrupted"
            ep.outcome, ep.stop_session = ep.outcome or "aborted", True
        except Exception as e:  # noqa: BLE001  the rollout saved what it did, then raised this
            error = f"{type(e).__name__}: {e}"
        finally:
            sys.argv = old_argv
            guard.leave()
            self.bridge.ready = False
        if guard.presses:  # Ctrl-C while the rollout was saving: stop here
            ep.stop_session = True
        if ep.outcome is None:  # the rollout ended by itself (an error, a refused start, the bridge gone)
            ep.outcome, ep.stop_session = ("aborted" if ep.t_start is not None else "not started"), True
        self.ep = None
        if self.window is not None:
            self.window.idle = True
        rec = self.record(ep, place, started, npz, mp4, error)
        self._idle_place = None
        self._idle_lines = [f"episode {idx + 1} ({place['id']}): {ep.outcome}", "opening the gripper and going back "
                            "to the start pose", KEY_HELP["busy"]]
        if ep.armed or self.bridge.raw_state().get("armed"):
            if ep.stop_session:
                self.bridge.really_disarm()
            else:
                try:
                    self.go_home(ep)
                except KeyboardInterrupt:
                    self.bridge.really_disarm()
                    ep.stop_session = True
                except Exception as e:  # noqa: BLE001
                    self.say(f"  could not bring the arm back ({e}); it is disarmed where it is. Move it to the start "
                             "pose (console) before the next episode")
        self.stop_requested = ep.stop_session
        return rec

    def record(self, ep: Episode, place: dict, started: str, npz: Path, mp4: Path, error) -> dict:
        rec = {"session": self.cfg.session, "model": self.cfg.model, "episode": ep.index + 1,
               "placement_id": place["id"], "tape_x": float(place["tape_xy"][0]), "tape_y": float(place["tape_xy"][1]),
               "bowl_x": float(place["bowl_xy"][0]), "bowl_y": float(place["bowl_xy"][1]), "started": started,
               "outcome": ep.outcome, "success": ep.outcome == "success", "how": ep.how,
               "active_s": round(ep.clock(), 2), "frozen_s": round(ep.frozen_s, 2),
               "detections": len(ep.detections),
               "first_detection_s": ep.detections[0].t if ep.detections else "",
               "continues": sum(d.decision == "continued" for d in ep.detections), "closes": ep.det.closes,
               "max_time_s": self.max_time, "dry_run": self.dry_run,
               "npz": str(npz) if npz.exists() else "", "video": str(mp4) if mp4.exists() else "",
               "note": error or "", "detection_list": [asdict(d) for d in ep.detections], "freezes": ep.freezes,
               "placements_file": str(self.cfg.placements), "rollout_args": self.cfg.rollout_args}
        if npz.exists():
            with contextlib.suppress(Exception):
                z = dict(np.load(npz, allow_pickle=False))
                for k in ("run_checkpoint", "run_denoise_steps", "run_smooth_rows", "run_execution_horizon",
                          "run_rtc", "run_phone"):
                    if k in z:
                        rec[k] = z[k].item()
                z.update({"eval_record": np.array(json.dumps(rec, default=_jsonable)),
                          "eval_outcome": np.array(ep.outcome), "eval_placement_id": np.array(place["id"]),
                          "eval_tape_xy": np.asarray(place["tape_xy"]), "eval_bowl_xy": np.asarray(place["bowl_xy"])})
                np.savez(npz, **z)
        append_record(self.folder, rec)
        self.records.append(rec)
        self.say(f"  episode {ep.index + 1} ({place['id']}): {ep.outcome.upper()}"
                 + (f" ({ep.how})" if ep.how else "") + f" after {rec['active_s']:.1f} s of policy time"
                 + (f", {len(ep.detections)} detection(s), {rec['continues']} continued" if ep.detections else "")
                 + (f"; {error}" if error and error != "interrupted" else ""))
        return rec

    # ---- the whole session
    def run(self) -> dict:
        cfg = self.cfg
        self.check_bridge()
        st = self.bridge.raw_state()
        if st.get("armed"):
            raise SystemExit("The bridge is armed by someone else (the console?): disarm it first")
        q_now = np.asarray(st["joint_pos"], dtype=float)
        why = self.path_problem(q_now, cfg.start_q)
        if why:
            raise SystemExit(f"Not starting: the move from where the arm is to the start pose is not safe ({why}). "
                             "Bring the arm near the start pose first (console)")
        self.say(f"Session {cfg.session}: model {cfg.model}, episodes "
                 f"{', '.join(self.plist['placements'][i]['id'] for i in cfg.episodes)}, at most {cfg.max_time:.0f} s "
                 f"each{' (DRY RUN: never armed)' if cfg.dry_run else ''}. Results go to {self.folder}")
        try:
            for idx in cfg.episodes:
                place = self.plist["placements"][idx]
                k = self.wait_ready(idx, place)
                if k == "q":
                    break
                if k == "n":
                    continue
                q_now = np.asarray(self.bridge.raw_state()["joint_pos"], dtype=float)
                why = self.path_problem(q_now, cfg.start_q)
                if why:
                    self.say(f"  not starting: the move to the start pose is not safe ({why}); move the arm first")
                    break
                rec = self.run_episode(idx, place)
                if rec["outcome"] not in SCORED or self.stop_requested:
                    break
        except KeyboardInterrupt:
            self.say("stopped")
        finally:
            with contextlib.suppress(Exception):
                if self.bridge.raw_state().get("armed"):
                    self.bridge.really_disarm()
            self.ep = None
        summ = summarize(read_records([self.folder]))
        (self.folder / "summary.json").parent.mkdir(parents=True, exist_ok=True)
        (self.folder / "summary.json").write_text(json.dumps(summ, indent=1))
        self.say("")
        print_summary(summ) if self._out is print else self.say(json.dumps(summ))
        return summ


# ------------------------------------------------------------------ command line


def _split_rest(argv):
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def _flag(rest: list, name: str, default=None):
    """The value of a rollout flag in ``rest`` (--name value or --name=value)."""
    for i, a in enumerate(rest):
        if a == name and i + 1 < len(rest):
            return rest[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def cmd_placements(args):
    from yam_console import kinematics_core as kc

    arm = kc.load_arm(end_effector="umi_phone_plate_20deg")
    table = Table.load()
    q0 = np.array([float(v) for v in args.start_q.split(",")])
    layouts = real_layouts()
    pl, why = sample_placements(args.n, args.seed, arm, q0, table, layouts, jitter=args.jitter, min_gap=args.min_gap)
    (x0, x1), (y0, y1) = demo_box()
    doc = {"what": "tape and bowl positions for evaluation episodes, in the arm's base frame (metres: x forward from "
                   "the centre of the base, y to the left, z up); the same list for every model",
           "seed": args.seed, "n": len(pl), "created": time.strftime("%Y-%m-%d %H:%M"), "start_q": q0.tolist(),
           "drawn_from": f"{len(layouts)} recorded real layouts (25 Nov scene.json, 27 Nov measured), each moved by up "
                         f"to {args.jitter * 100:.0f} cm in x and y",
           "kept_if": {"tape_bowl_min_cm": args.min_gap * 100, "demo_range_x_m": [round(x0, 3), round(x1, 3)],
                       "demo_range_y_m": [round(y0, 3), round(y1, 3)], "reachable_from_start_pose": True,
                       "in_view_at_start_pose": True},
           "rejected": why, "table_plane_z_eq_ax_by_c": [table.a, table.b, table.c], "placements": pl}
    Path(args.out).write_text(json.dumps(doc, indent=1))
    print(f"{len(pl)} placements written to {args.out} (rejected on the way: {why})")
    for p in pl:
        print(f"  {p['id']}: tape {p['tape_where']}\n       bowl {p['bowl_where']}")


def open_bridge(r, host: str, port: int):
    try:
        return r.YamBridge(host, port)
    except ConnectionError as e:
        raise SystemExit(f"No bridge: {e}. Start it first (bridge/yam_bridge_server.py ...)")


def cmd_preview(args, rest):
    """Show the placements on the live camera, arm disarmed and never armed: n / p step through them, q quits."""
    r = load_rollout(Path(args.rollout))
    host, port = _flag(rest, "--host", "127.0.0.1"), int(_flag(rest, "--port", r.DEFAULT_PORT))
    b = open_bridge(r, host, port)
    cam = Kept(r.open_camera(_flag(rest, "--camera", "iphumi")))
    keys = Keys()
    keys.read_terminal()
    win = Window(cam, keys)
    from yam_console import kinematics_core as kc

    arm, table = kc.load_arm(end_effector="umi_phone_plate_20deg"), Table.load()
    plist = load_placements(args.placements)["placements"]
    i = 0
    try:
        while True:
            p = plist[i]
            q = np.asarray(b.state()["joint_pos"], dtype=float)
            win.show({"polys": overlay_polys(arm, q, table, p, Window.W, Window.H),
                      "lines": [f"placement {p['id']} ({i + 1}/{len(plist)})", f"tape: {p['tape_where']}"[:90],
                                f"bowl: {p['bowl_where']}"[:90], "n = next   p = previous   q = quit"]})
            k = keys.get()
            if k == "q":
                break
            if k in ("n", "p"):
                i = (i + (1 if k == "n" else -1)) % len(plist)
                print(f"{plist[i]['id']}: tape {plist[i]['tape_where']}; bowl {plist[i]['bowl_where']}")
            time.sleep(0.1)
    finally:
        keys.restore_terminal()
        win.close()
        cam.close()
        b.close()


def cmd_run(args, rest):
    if "--step-mode" in rest:
        sys.exit("--step-mode is not for evaluation runs")
    r = load_rollout(Path(args.rollout))
    plist = load_placements(args.placements)
    episodes = parse_range(args.episodes, len(plist["placements"]))
    ckpt = _flag(rest, "--checkpoint", "")
    model = args.model or (Path(ckpt).parent.name if ckpt else _flag(rest, "--policy", "iphumi"))
    session = args.session or f"{time.strftime('%Y%m%d-%H%M%S')}-{model}"
    start_q = np.array([float(v) for v in (_flag(rest, "--start-q", START_Q) or START_Q).split(",")])
    if "--start-q" not in " ".join(rest):
        rest = rest + [f"--start-q={START_Q}"]
    start_g = float(_flag(rest, "--start-gripper", 0.92))
    if "--start-gripper" not in rest:
        rest = rest + ["--start-gripper", str(start_g)]
    if "--rollout-runs" not in " ".join(rest):
        rest = rest + ["--rollout-runs", str(USER_REPO / "runs")]
    cfg = SessionConfig(placements=Path(args.placements), episodes=episodes, max_time=args.max_time, out=Path(args.out),
                        session=session, model=model, rollout_args=rest, dry_run=args.dry_run or "--dry-run" in rest,
                        start_q=start_q, start_gripper=start_g, home_speed=args.home_speed,
                        home_table_z=args.home_table_z, allow_sim=args.allow_sim)
    host, port = _flag(rest, "--host", "127.0.0.1"), int(_flag(rest, "--port", r.DEFAULT_PORT))
    inner = open_bridge(r, host, port)
    camera_kind = _flag(rest, "--camera", "iphone")
    root = _flag(rest, "--episode-root", "") or str(r.IPHUMI / "data/lerobot/tape-bowl-v2")
    cam = Kept(r.open_camera(camera_kind, root, int(_flag(rest, "--episode", 105))))
    depth = {}

    def kept_depth():
        if "d" not in depth:
            depth["d"] = Kept(orig_depth())
        return depth["d"]

    orig_depth = r.IphumiUsbDepth
    clients = {}
    orig_lpc = r.load_policy_client

    def cached_client(path):
        PolicyClient = orig_lpc(path)

        def factory(*a, **k):
            key = (repr(a), repr(sorted(k.items())))
            if key not in clients:
                clients[key] = PolicyClient(*a, **k)  # loaded once for the session: it keeps nothing between calls
            return clients[key]

        return factory

    sess_holder = {}
    r.YamBridge = lambda h, p: sess_holder["s"].bridge
    r.open_camera = lambda kind, root="", episode=0: cam
    r.IphumiUsbDepth = kept_depth
    r.load_policy_client = cached_client
    keys = Keys()
    keys.read_terminal()
    win = None if args.no_window else Window(cam, keys, title=f"evaluation {session}")
    sounds = Sounds(not args.no_sound)
    try:
        s = Session(cfg, r, inner, cam, keys, sounds, win)
        sess_holder["s"] = s
        s.run()
    finally:
        keys.restore_terminal()
        if win is not None:
            win.close()
        cam.close()
        if "d" in depth:
            depth["d"].close()
        with contextlib.suppress(Exception):
            inner.close()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    argv, rest = _split_rest(argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("placements", help="draw the fixed list of tape and bowl positions")
    a.add_argument("--n", type=int, default=20)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--jitter", type=float, default=0.02, help="m each recorded layout may be moved, in x and in y")
    a.add_argument("--min-gap", type=float, default=0.18, help="m between the tape's and the bowl's centres, at least")
    a.add_argument("--start-q", default=START_Q)
    a.add_argument("--out", default=str(DEFAULT_PLACEMENTS))
    for name in ("preview", "run"):
        a = sub.add_parser(name)
        a.add_argument("--placements", default=str(DEFAULT_PLACEMENTS))
        a.add_argument("--rollout", default=str(HERE / "iphumi_rollout.py"), help="the rollout script to drive")
        if name == "run":
            a.add_argument("--episodes", default="", help="which placements, 1-based: 1-20, 5-, 3,7 (default: all)")
            a.add_argument("--max-time", type=float, default=120.0, help="s of policy time per episode")
            a.add_argument("--session", default="", help="a session name to continue (default: a new one)")
            a.add_argument("--model", default="", help="name in the records (default: the checkpoint's run folder)")
            a.add_argument("--out", default=str(DEFAULT_OUT))
            a.add_argument("--dry-run", action="store_true", help="never arm: the policy runs, nothing moves")
            a.add_argument("--home-speed", type=float, default=0.6, help="rad/s, peak joint speed of the move back to the start pose (the bridge allows 1.0)")
            a.add_argument("--home-table-z", type=float, default=-0.022,
                           help="m, the table height the move back is checked against (the real runs' --table-z)")
            a.add_argument("--no-window", action="store_true")
            a.add_argument("--no-sound", action="store_true")
            a.add_argument("--allow-sim", action="store_true", help="accept a --sim bridge (testing)")
    a = sub.add_parser("summary", help="success rates of one or more session folders")
    a.add_argument("folders", nargs="+")
    args = p.parse_args(argv)
    if args.cmd == "placements":
        cmd_placements(args)
    elif args.cmd == "preview":
        cmd_preview(args, rest)
    elif args.cmd == "run":
        cmd_run(args, rest)
    else:
        summ = summarize(read_records(args.folders))
        print_summary(summ)


if __name__ == "__main__":
    main()
