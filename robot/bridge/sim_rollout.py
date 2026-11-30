"""Policy rollouts of the tape-in-bowl task in MuJoCo, through the real rollout script and the real bridge control law.

    python bridge/sim_rollout.py --checkpoint <.../pretrained_model> --episodes 5 --seed 0
    python bridge/sim_rollout.py --checkpoint <...> --episodes 1 --placement run:20261125-234858 -- --hand-gap-open 0.092 --start-gripper 0.92
    python bridge/sim_rollout.py --policy scripted --episodes 1 --duration 6
    python bridge/sim_rollout.py --checkpoint <...> --episodes 1 --pace 1 -- --step-mode

Everything after ``--`` goes to bridge/iphumi_rollout.py as it is. Per episode this

  * builds the cell (sim_world: arm, gripper, table, tape roll, bowl) with the tape and bowl where a real run had them
    (--placement run:<id>), or at a layout drawn from the real runs' layouts and jittered (--placement random);
  * starts yam_bridge_server.ChunkExecutor, the bridge's own control loop, unchanged, on sim_world.SimRobot, and runs
    it in lockstep with the physics on a virtual clock (sim_world.VirtualClock). Nothing listens on a socket, no CAN
    bus is opened, and the script refuses to start if a bridge server is running on this machine;
  * runs bridge/iphumi_rollout.py's main() unchanged in this process, with the bridge client replaced by direct calls
    into that ChunkExecutor, and the phone (--camera iphumi) replaced by renders of the phone's camera and depth;
  * adds the policy's inference time and the loop's IK time to the clock (drawn from the real runs' logged times, or
    --latency), since a virtual clock would otherwise make the policy infinitely fast;
  * writes what a real run writes (the npz log, an mp4 of the camera view), plus the sim's ground truth: where the tape
    and bowl were at every step, and a per-episode summary (episodes.json): success, lifted, grasp attempts, the
    fingertip height above the table at each close, and more (see ``Judge``).

An episode ends at --duration, or 2 s after the tape lies in the bowl with the gripper open.

``kill -USR1 <pid>`` stops the run cleanly: the episode under way ends through the rollout's own Ctrl-C path (it
disarms and saves), its summary is written, and no further episode starts. sim_panel.py's Stop button sends it.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import importlib.util
import io
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import sim_world as sw  # noqa: E402

REAL_RUNS = REPO / "runs"
DEFAULT_OUT = sw.SIM_OUT / "rollouts"

STOP = threading.Event()  # set by SIGUSR1: end the episode under way and start no other
SAVING = threading.Event()  # set once the rollout has begun saving its episode: a stop then waits for it to finish


# ------------------------------------------------------------------ safety


def refuse_if_real_bridge() -> None:
    """Stop if a bridge server that is not in --sim mode is running on this machine (it may be driving the arm)."""
    try:
        out = subprocess.run(["ps", "-axo", "pid=,args="], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        sys.exit("Could not list processes to check for a running bridge server; not starting")
    real = []
    for ln in out.splitlines():
        tok = ln.split()
        if len(tok) < 3 or "python" not in Path(tok[1]).name:
            continue
        script = next((t for t in tok[2:5] if t.endswith((".py",)) or t.startswith("-")), "")
        if script.endswith(("yam_bridge_server.py", "macctl.py")) and "--sim" not in tok:
            real.append(ln.strip())
    if real:
        sys.exit("A bridge server that is not a --sim one is running on this machine; the sim will not start next to "
                 "it:\n  " + "\n  ".join(real))


# ------------------------------------------------------------------ the bridge, in this process


class InProcessBridge:
    """yam_bridge_client.YamBridge's methods, answered by a ChunkExecutor in this process (no socket)."""

    def __init__(self, ex):
        self.ex = ex

    def info(self):
        return self.ex.info()

    def state(self):
        return self.ex.state()

    def arm(self):
        return self.ex.arm()

    def disarm(self):
        return self.ex.disarm()

    def submit_chunk(self, start_step, actions):
        return self.ex.submit_chunk(int(start_step), np.asarray(actions, dtype=float))

    def stats(self, reset=False):
        return self.ex.get_stats(reset)

    def log(self, last_n=0):
        return self.ex.get_log(int(last_n))

    def set_payload(self, phone_on=None, phone_kg=None, object_kg=None):
        return self.ex.set_payload(phone_on, phone_kg, object_kg)

    def close(self):
        pass


# ------------------------------------------------------------------ phone camera and depth


class _Frame:
    """ARKitFrame's intrinsics for the sim: the main camera's K at ARKit's 1920 x 1440 colour image."""

    image_size = (1920, 1440)

    def __init__(self):
        self.fx, self.fy, self.cx, self.cy = 1426.5668, 1426.5668, 965.01587, 719.81415
        self.tracking_state = 2

    def intrinsics_at(self, width, height):
        sx, sy = width / self.image_size[0], height / self.image_size[1]
        return np.array([self.fx * sx, self.fy * sy, (self.cx + 0.5) * sx - 0.5, (self.cy + 0.5) * sy - 0.5],
                        dtype=np.float32)


class SimCamera:
    """The phone's main camera as IphumiUsbCamera gives it: 960 x 720 BGR, the newest frame of a 30 fps stream, taken
    ``camera_age`` before it is read, through the app's JPEG compression."""

    shared = False  # the sim records its own video (CameraPreview reads from a second thread)
    FPS = 30.0

    def __init__(self, world: "World"):
        self.w = world
        self._cache = (None, None)

    def frame_time(self, age: float) -> float:
        return math.floor((self.w.plant.t - age) * self.FPS) / self.FPS

    def read(self):
        import cv2

        t = self.frame_time(self.w.params.camera_age)
        if self._cache[0] != t:
            rgb = self.w.renderer.main(t)
            ok, jpg = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, self.w.params.jpeg_quality])
            self._cache = (t, cv2.imdecode(jpg, cv2.IMREAD_COLOR))
        return True, self._cache[1]

    def release(self):
        pass


class SimDepth:
    """IphumiUsbDepth with Capture Source ARKit: 256 x 192 metres, with that frame's intrinsics (``frame``)."""

    shared = False

    def __init__(self, world: "World"):
        self.w = world
        self.frame = _Frame()
        self._t = 0.0

    def read(self):
        t = math.floor((self.w.plant.t - self.w.params.depth_age) * 30.0) / 30.0
        self._t = t
        dep = self.w.renderer.depth_map(t)
        import cv2

        dep[~np.isfinite(dep) | (dep > 5.0)] = 5.0  # nothing within reach of the LiDAR: ARKit tops out near 5 m
        # ARKit's sceneDepth is upsampled from a coarse LiDAR grid and smoothed: its object edges are soft
        return True, cv2.GaussianBlur(dep, (11, 11), 2.5)

    def intrinsics_at(self, width, height):
        return self.frame.intrinsics_at(width, height)

    def age(self) -> float:
        return self.w.plant.t - self._t

    def release(self):
        pass


# ------------------------------------------------------------------ the episode


def real_layouts() -> dict:
    f = sw.SCENE_DIR / "scene.json"
    if not f.is_file():
        return {}
    pl = json.loads(f.read_text())["placements"]
    return {k: v for k, v in pl.items() if v.get("tape_xy") and v.get("bowl_xy")}


def real_log_path(run: str) -> Path:
    """A real run's npz from its full id (20261125-234858) or its time alone (234858)."""
    hits = sorted(REAL_RUNS.glob(f"iphumi_rollout-*{run}.npz"))
    return hits[0] if len(hits) == 1 else REAL_RUNS / f"iphumi_rollout-{run}.npz"


def real_start_q(run: str):
    f = real_log_path(run)
    if not f.is_file():
        return None
    d = np.load(f)
    return d["measured"][0].copy() if len(d["step"]) else None


class Latency:
    """Seconds the policy's inference and the loop's IK take, drawn from real runs of the same kind: the RGB runs of
    the old RGB checkpoint (234558..235208, the latest RGB runs, ~0.41 s) or the depth policy's runs. Samples over
    0.9 s (a stall that disarms the bridge in either world) are left out."""

    def __init__(self, mode: str, depth: bool, rng: np.random.Generator):
        self.mode, self.rng = mode, rng
        groups = {k: v.get("group") for k, v in real_layouts().items()}
        infer, ik = [], []
        for f in sorted(glob.glob(str(REAL_RUNS / "iphumi_rollout-*.npz"))):
            d = np.load(f)
            if "chunk_infer_s" not in d.files or len(d["chunk_infer_s"]) < 3:
                continue
            g = groups.get(Path(f).stem[-6:])
            if (depth and "chunk_depth" not in d.files) or (not depth and g != "old_rgb"):
                continue
            infer.append(d["chunk_infer_s"][1:])
            ik.append(d["chunk_ik_ms"][1:] / 1000)
        a = np.concatenate(infer) if infer else np.array([0.41])
        self.infer = a[a < 0.9]
        self.ik = np.concatenate(ik) if ik else np.array([0.022])

    def inference(self, wall: float) -> float:
        if self.mode == "0":
            return 0.0
        if self.mode == "wall":
            return wall
        if self.mode == "real":
            return float(self.rng.choice(self.infer))
        return float(self.mode)

    def decode(self) -> float:
        return float(self.rng.choice(self.ik)) if self.mode != "0" else 0.0


_CLIENTS: dict = {}
_LATENCY: dict = {}
_LIVE: dict = {}  # "file": the open --live-fd stream, while the panel reads it


def live_note(state: dict) -> None:
    """A message to sim_panel.py with no picture (JPEG length 0): the state alone."""
    f = _LIVE.get("file")
    if f is None:
        return
    js = json.dumps(state).encode()
    try:
        f.write(struct.pack("<2I", len(js), 0) + js)
        f.flush()
    except (BrokenPipeError, OSError, ValueError):
        _LIVE.clear()


class World:
    """One episode's plant, renderer, bridge control loop and clock."""

    def __init__(self, params: sw.Params, scene: sw.Scene):
        self.params, self.scene = params, scene
        self.plant = sw.Plant(params, scene)
        self.renderer = sw.Renderer(self.plant)
        self.robot = sw.SimRobot(self.plant)
        m = self.plant.model
        self.tape_adr = m.jnt_qposadr[m.joint("tape_free").id]
        self.bowl_adr = m.jnt_qposadr[m.joint("bowl_free").id]

    def place(self, q7, tape_xy, bowl_xy, tape_yaw=0.0, bowl_yaw=0.0):
        s = self.scene
        tz = float(s.table_z(*tape_xy)) + 0.0005
        bz = float(s.table_z(*bowl_xy)) + 0.0005
        self.plant.t = 0.0
        self.plant.reset(q7, {"tape": ([*tape_xy, tz], tape_yaw), "bowl": ([*bowl_xy, bz], bowl_yaw)})
        # let the objects settle onto the (tilted) table with the arm held where it is
        self.plant.advance(0.5)
        self.plant.t = 0.0
        self.plant.hist_t, self.plant.hist_q = [0.0], [self.plant.q7()]
        self.renderer.snaps = []
        self.renderer.snapshot(0.0)

    def tape_pose(self):
        d = self.plant.data
        a = self.tape_adr
        return d.qpos[a:a + 3].copy(), d.qpos[a + 3:a + 7].copy()

    def bowl_pos(self):
        a = self.bowl_adr
        return self.plant.data.qpos[a:a + 3].copy()


class Recorder:
    """Every 10 ms: ground truth for the judge; at 15 fps: the camera view with the strip a real run's video has."""

    def __init__(self, world: World, video: str, fps: float = 15.0, overview: str = "", show: bool = False,
                 live=None, episode: int = 0):
        self.w, self.video, self.fps = world, video, fps
        self.overview = overview
        self.show = None  # the live window's process (--show), fed raw frames on its stdin
        if show:
            self.show = subprocess.Popen([sys.executable, str(HERE / "sim_viewer.py")], stdin=subprocess.PIPE)
            self._show_head = False
        self.live = live  # sim_panel.py's live view (--live-fd): one binary file for all episodes, left open here
        self.episode = episode
        self.rows = []
        self.writer = self.owriter = None
        self.next_frame = 0.0
        self.video_steps = []
        self.step_fn = lambda: 0
        self.note = ""
        self._ov = None

    def tick(self, now):
        w = self.w
        pl = w.plant
        w.renderer.snapshot(pl.t)
        tp, tq = w.tape_pose()
        site = pl.data.site("grasp_site").xpos.copy()
        con = self._finger_contacts()
        self.rows.append((pl.t, *tp, *tq, *w.bowl_pos(), *site, pl.q7()[6], con[0], con[1]))
        if (self.video or self.show or self.live) and pl.t + 1e-9 >= self.next_frame:
            self.next_frame += 1.0 / self.fps
            self._write(pl.t)

    def _finger_contacts(self):
        """(left, right) fingers touching the tape."""
        m, d = self.w.plant.model, self.w.plant.data
        tape_body = m.body("tape").id
        out = [0, 0]
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom[0]], m.geom_bodyid[c.geom[1]]
            for side, k in (("left", 0), ("right", 1)):
                pad = m.body(f"tpu_pad_{side}").id
                if {b1, b2} == {pad, tape_body}:
                    out[k] = 1
        return out

    def _write(self, t):
        import cv2

        rgb = self.w.renderer.main(t - self.w.params.camera_age)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        if self.writer is None and self.video:
            self.writer = cv2.VideoWriter(self.video, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (960, 744))
        strip = np.zeros((24, 960, 3), np.uint8)
        k = self.step_fn()
        cv2.putText(strip, f"step {k}  SIM  {self.note}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1,
                    cv2.LINE_AA)
        phone = np.vstack([bgr, strip])
        if self.writer is not None:
            self.writer.write(phone)
        self.video_steps.append(k)
        ov = None
        if self.overview or self.show or self.live:
            if self._ov is None:
                import mujoco

                self._ov = (mujoco.Renderer(self.w.plant.model, 480, 640), mujoco.MjvCamera(), mujoco.MjvOption())
                cam = self._ov[1]
                cam.lookat[:] = [0.35, 0.0, 0.05]
                cam.distance, cam.azimuth, cam.elevation = 1.0, 140.0, -30.0
                self._ov[2].geomgroup[:] = [1, 1, 1, 0, 0, 0]
                self._ov[2].sitegroup[:] = 0
                if self.overview:
                    self.owriter = cv2.VideoWriter(self.overview, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (640, 480))
            r, cam, opt = self._ov
            r.update_scene(self.w.plant.data, camera=cam, scene_option=opt)
            ov = np.ascontiguousarray(r.render()[:, :, ::-1])
            if self.owriter is not None:
                self.owriter.write(ov)
        if self.show is not None or self.live is not None:
            self._send(cv2.resize(phone, (640, 496), interpolation=cv2.INTER_AREA), ov, t)

    def _send(self, phone, ov, t):
        """One frame to the live window and/or the panel: the policy's camera beside the overview, with the sim time."""
        import cv2

        right = np.zeros((496, 640, 3), np.uint8)
        right[:480] = ov
        cv2.putText(right, f"sim time {t:6.2f} s", (8, 490), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)
        frame = np.ascontiguousarray(np.hstack([phone, right]))
        if self.show is not None:
            try:
                if not self._show_head:
                    self.show.stdin.write(struct.pack("<3I", *frame.shape))
                    self._show_head = True
                self.show.stdin.write(frame.tobytes())
                self.show.stdin.flush()
            except (BrokenPipeError, OSError):  # the window was closed: carry on without it
                self.show = None
        if self.live is not None:
            self._send_live(frame, t)

    def _send_live(self, frame, t):
        """One message to sim_panel.py: uint32 JSON length, uint32 JPEG length (little-endian), the JSON (the state
        the panel shows beside the picture), then the frame as JPEG."""
        import cv2

        pl, s = self.w.plant, self.w.scene
        site = pl.data.site("grasp_site").xpos
        tp, _ = self.w.tape_pose()
        row = self.rows[-1] if self.rows else None
        state = {"episode": self.episode, "sim_t": round(float(t), 3), "step": int(self.step_fn()),
                 "gripper": round(float(pl.q7()[6]), 3),
                 "tip_mm": round(float((site[2] - s.table_z(site[0], site[1])) * 1000), 1),
                 "tape_lift_mm": round(float((tp[2] - self.rows[0][3]) * 1000), 1) if row else 0.0,
                 "fingers_on_tape": int(row[15] + row[16]) if row else 0}
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        js = json.dumps(state).encode()
        try:
            self.live.write(struct.pack("<2I", len(js), len(jpg)) + js + jpg.tobytes())
            self.live.flush()
        except (BrokenPipeError, OSError, ValueError):  # the panel went away: carry on without it
            self.live = None
            _LIVE.clear()

    def close(self):
        if self.writer is not None:
            self.writer.release()
            to_h264(self.video)
        if self.owriter is not None:
            self.owriter.release()
            to_h264(self.overview)
        if self._ov is not None:
            self._ov[0].close()
            self._ov = None
        if self.show is not None:
            with contextlib.suppress(Exception):
                self.show.stdin.close()
                self.show.wait(timeout=5)
            self.show = None

    def table(self) -> dict:
        a = np.array(self.rows)
        return {"sim_t": a[:, 0], "sim_tape_pos": a[:, 1:4], "sim_tape_quat": a[:, 4:8], "sim_bowl_pos": a[:, 8:11],
                "sim_grasp_site": a[:, 11:14], "sim_gripper": a[:, 14], "sim_finger_contact": a[:, 15:17]}


def to_h264(path: str) -> None:
    """Re-encode a video OpenCV wrote (MPEG-4 part 2, which browsers and most players show blank) to H.264, in place.
    If ffmpeg is missing or fails, the original stays and the output says so."""
    if not path or not os.path.isfile(path):
        return
    ffmpeg = shutil.which("ffmpeg") or next((f for f in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg")
                                             if os.path.isfile(f)), None)
    if ffmpeg is None:
        print(f"ffmpeg not found: {path} stays MPEG-4 part 2 (browsers may not play it)", flush=True)
        return
    tmp = path[:-4] + ".h264.tmp.mp4"
    try:
        res = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", path, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                              "-crf", "23", "-movflags", "+faststart", tmp], capture_output=True, text=True, timeout=900)
        ok = res.returncode == 0 and os.path.getsize(tmp) > 0
        err = res.stderr.strip()[-300:]
    except (OSError, subprocess.TimeoutExpired) as e:
        ok, err = False, str(e)
    if ok:
        os.replace(tmp, path)
    else:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        print(f"Could not convert {path} to H.264 ({err}); kept the original MPEG-4 part 2 file", flush=True)


class Judge:
    """Success and grasp measures from the sim's ground truth and the run's log."""

    def __init__(self, scene: sw.Scene):
        self.s = scene

    def in_bowl(self, tape_pos, bowl_pos) -> bool:
        r = np.linalg.norm(tape_pos[:2] - bowl_pos[:2])
        h = tape_pos[2] - bowl_pos[2]
        return bool(r < self.s.bowl_rim_d / 2 - 0.01 and -0.005 < h < self.s.bowl_height)

    def judge(self, gt: dict, log: dict) -> dict:
        s = self.s
        tp, bp, site = gt["sim_tape_pos"], gt["sim_bowl_pos"], gt["sim_grasp_site"]
        rest_z = tp[0, 2]
        lift = tp[:, 2] - rest_z
        lifted = bool(lift.max() > 0.03)
        final_in = self.in_bowl(tp[-1], bp[-1])
        held = gt["sim_finger_contact"].sum(1) == 2
        closes = close_events(log)
        z_tip = site[:, 2] - s.table_z(site[:, 0], site[:, 1])
        tape_top = tp[:, 2] + s.tape_height
        events = []
        for e in closes:
            i = int(np.searchsorted(gt["sim_t"], e["t"]))
            i = min(i, len(z_tip) - 1)
            j = min(int(np.searchsorted(gt["sim_t"], e["t"] + 1.0)), len(z_tip) - 1)
            events.append({**e, "tip_above_table_mm_gt": float(z_tip[i] * 1000),
                           "tip_below_tape_top_mm": float((tape_top[i] - site[i, 2]) * 1000),
                           "tip_to_tape_axis_mm": float(np.linalg.norm(site[i, :2] - tp[i, :2]) * 1000),
                           "both_fingers_on_tape_1s_later": bool(held[j]),
                           "tape_lifted_after": bool(lift[j:min(j + 300, len(lift))].max() > 0.03) if j < len(lift) else False})
        return {"success": final_in and not held[-1], "lifted": lifted, "max_lift_mm": float(lift.max() * 1000),
                "final_tape_in_bowl": final_in, "tape_moved_mm": float(np.linalg.norm(tp[-1, :2] - tp[0, :2]) * 1000),
                "grasp_attempts": len(closes), "grasps_holding": int(sum(e["both_fingers_on_tape_1s_later"] for e in events)),
                "close_events": events}


def close_events(log: dict, open_at: float = 0.6, closed_at: float = 0.35) -> list:
    """Each time the measured gripper goes from above ``open_at`` to below ``closed_at``: the step and time it crossed
    the middle, and the fingertip point's height above the table there (FK of the measured joints; table plane)."""
    from yam_console import kinematics_core as kc

    g = np.asarray(log["measured"])[:, 6]
    steps = np.asarray(log["step"])
    out, armed_open, k0 = [], False, int(steps[0]) if len(steps) else 0
    arm = None
    s = sw.Scene.load()
    for i in range(len(g)):
        if g[i] > open_at:
            armed_open = True
        elif armed_open and g[i] < closed_at:
            armed_open = False
            j = i
            mid = 0.5 * (open_at + closed_at)
            while j > 0 and g[j - 1] < mid:
                j -= 1
            if arm is None:
                arm = kc.load_arm(end_effector=sw.END_EFFECTOR)
            q = np.asarray(log["measured"][j])[:6]
            p = kc.fk(arm, q)[:3, 3]
            out.append({"step": int(steps[j]), "t": float((steps[j] - k0) / 20.0),
                        "tip_above_table_mm": float((p[2] - s.table_z(p[0], p[1])) * 1000)})
    return out


# ------------------------------------------------------------------ running the rollout script


def load_rollout_module():
    spec = importlib.util.spec_from_file_location("iphumi_rollout_sim", str(HERE / "iphumi_rollout.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    enter = mod.ShutdownGuard.enter

    def saving(self):
        SAVING.set()
        enter(self)

    mod.ShutdownGuard.enter = saving
    return mod


def run_episode(args, mod, world: World, ep: int, rng: np.random.Generator, layouts: dict, out: Path) -> dict:
    import yam_bridge_server as ybs
    from yam_console import decode as dc

    s = world.scene
    # ---- where things are
    if args.placement.startswith("run:"):
        run = args.placement[4:].split("-")[-1]
        lay = layouts[run]
        tape_xy, bowl_xy = np.array(lay["tape_xy"]), np.array(lay["bowl_xy"])
        start_from = run
    else:
        keys = sorted(layouts) if args.placement == "random" else sorted(k for k in layouts if layouts[k].get("group") == args.placement)
        run = keys[int(rng.integers(len(keys)))]
        lay = layouts[run]
        tape_xy = np.array(lay["tape_xy"]) + rng.uniform(-0.015, 0.015, 2)
        bowl_xy = np.array(lay["bowl_xy"]) + rng.uniform(-0.015, 0.015, 2)
        if np.linalg.norm(tape_xy - bowl_xy) < 0.15:
            bowl_xy = tape_xy + (bowl_xy - tape_xy) / np.linalg.norm(bowl_xy - tape_xy) * 0.18
        start_from = run
    q0 = real_start_q(start_from) if args.start_from_run else None
    if q0 is None:  # the --start-q and --start-gripper of the real RGB runs
        q0 = np.r_[0.0, 0.445, 0.14, 0.096, 0.0, 0.0, 0.92]
    world.place(q0, tape_xy, bowl_xy, float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0, 2 * np.pi)))

    # the policy's own sampling noise, seeded per episode so a run can be repeated with one setting changed
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(args.seed * 1000 + ep)
    else:
        try:
            import torch

            torch.manual_seed(args.seed * 1000 + ep)
        except ImportError:
            pass
    # ---- the bridge's control loop, unchanged, on the virtual clock
    clock = sw.VirtualClock(world.plant, servo_dt=0.01, pace=args.pace)
    name = f"sim_rollout-{args.tag}-ep{ep:03d}"
    rec = Recorder(world, str(out / f"{name}.mp4") if args.record else "",
                   overview=str(out / f"{name}-overview.mp4") if args.overview else "", show=args.show,
                   live=_LIVE.get("file"), episode=ep)
    judge = Judge(s)
    done = {"at": None}
    SAVING.clear()

    def on_tick(now):
        rec.tick(now)
        if STOP.is_set() and not SAVING.is_set() and not done.get("stopped"):
            done["stopped"] = True
            raise KeyboardInterrupt  # the rollout's own Ctrl-C path: it disarms and saves
        if done["at"] is None and rec.rows and int(round(world.plant.t * 100)) % 10 == 0:
            tp, _ = world.tape_pose()
            done["lifted"] = done.get("lifted", False) or tp[2] - done.setdefault("z0", tp[2]) > 0.03
            if done["lifted"] and judge.in_bowl(tp, world.bowl_pos()) and world.plant.q7()[6] > 0.5:
                done["at"] = world.plant.t
        if done["at"] is not None and world.plant.t - done["at"] > 2.0 and not done.get("raised"):
            done["raised"] = True
            raise KeyboardInterrupt  # the rollout's own Ctrl-C path: it disarms and saves

    real_time = (time.monotonic, time.sleep, time.time)
    time.monotonic, time.sleep, time.time = clock.monotonic, clock.sleep, clock.time
    try:
        ex = ybs.ChunkExecutor(world.robot, 20.0, 1.0, 2.0, 0.3, 0.05, 1.0, 1.0, 100.0)
        ex.sim, ex.channel, ex.log_dir = True, None, None
        clock.attach(ex)
        ex.start()
        clock.started()
        clock.on_tick = on_tick
        rec.step_fn = lambda: ex.step
        latency = Latency(args.latency, depth=False, rng=rng)
        _LATENCY["now"] = latency
        real_decode = dc.decode

        def decode(*a, **k):
            res = real_decode(*a, **k)
            time.sleep(_LATENCY["now"].decode())
            return res

        def make_client(path):
            PolicyClient = load_policy_client_orig(path)

            class Timed(PolicyClient):
                def infer(self, *a, **k):
                    # the virtual clock stands still while the policy computes: the panel says so
                    live_note({"thinking": True})
                    t = real_time[0]()
                    res = super().infer(*a, **k)
                    wall = real_time[0]() - t
                    delay = _LATENCY["now"].inference(wall)
                    live_note({"thinking": False, "compute_s": round(wall, 3), "delay_s": round(delay, 3)})
                    time.sleep(delay)
                    return res

            def factory(*a, **k):
                """One loaded policy per checkpoint for the whole session (PolicyClient keeps no state between calls)."""
                key = (str(path), repr(a), repr(sorted(k.items())))
                if key not in _CLIENTS:
                    _CLIENTS[key] = Timed(*a, **k)
                inst = _CLIENTS[key]
                _LATENCY["now"] = Latency(args.latency, getattr(inst, "depth_mode", "none") != "none", rng)
                return inst

            return factory

        load_policy_client_orig = mod.__dict__.get("_sim_orig_lpc") or mod.load_policy_client
        mod._sim_orig_lpc = load_policy_client_orig
        mod.load_policy_client = make_client
        mod.YamBridge = lambda host, port: InProcessBridge(ex)
        mod.open_camera = lambda kind, root="", episode=0: SimCamera(world)
        mod.IphumiUsbDepth = lambda: SimDepth(world)
        dc.decode = decode
        npz = out / f"{name}.npz"
        argv = ["iphumi_rollout.py", "--camera", "iphumi", "--telemetry", "", "--record", "", "--keep", "",
                "--out", str(npz), "--rollout-runs", str(out / "runs") if args.rollout_runs else "",
                "--duration", str(args.duration)]
        if args.policy == "scripted":
            argv += ["--policy", "scripted"]
        else:
            argv += ["--checkpoint", args.checkpoint]
        argv += args.rest
        old_argv = sys.argv
        sys.argv = argv
        buf = io.StringIO()
        t_wall = real_time[0]()
        err = None
        try:
            with contextlib.redirect_stdout(Tee(buf, sys.stdout if args.verbose else None)):
                mod.main()
        except SystemExit as e:
            err = f"exit: {e}"
        except KeyboardInterrupt:
            if not STOP.is_set():
                raise
            err = "stopped on request before the rollout began"
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        finally:
            sys.argv = old_argv
            dc.decode = real_decode
        wall = real_time[0]() - t_wall
        ex._stop.set()
        clock._go.release()
        ex.thread.join(timeout=2.0)
    finally:
        time.monotonic, time.sleep, time.time = real_time
        rec.close()

    # ---- what happened
    text = buf.getvalue()
    (out / f"{name}.txt").write_text(text)
    gt = rec.table()
    summary = {"episode": ep, "name": name, "layout_from": run, "tape_xy": tape_xy.round(4).tolist(),
               "bowl_xy": bowl_xy.round(4).tolist(), "start_q": np.round(q0, 4).tolist(), "sim_seconds": float(world.plant.t),
               "wall_seconds": wall, "error": err, "ideal": list(world.params.ideal),
               "rollout_args": list(args.rest), "latency": args.latency, "stopped_on_request": STOP.is_set()}
    if npz.is_file():
        log = dict(np.load(npz))
        summary.update(judge.judge(gt, log))
        log.update(gt)
        log["video_step"] = np.array(rec.video_steps)
        log["sim_summary"] = np.array(json.dumps(summary, default=float))
        log["sim_params"] = np.array(json.dumps(sw.asdict(world.params) if hasattr(sw, "asdict") else {}, default=float))
        np.savez_compressed(npz, **log)
    print(f"episode {ep}: {'SUCCESS' if summary.get('success') else 'fail'}; lifted {summary.get('lifted')}, "
          f"{summary.get('grasp_attempts')} grasp attempts, closes at "
          f"{[round(e['tip_above_table_mm']) for e in summary.get('close_events', [])]} mm above the table; "
          f"{summary['sim_seconds']:.0f} s sim in {wall:.0f} s{'; ' + err if err else ''}", flush=True)
    return summary


class Tee(io.TextIOBase):
    def __init__(self, a, b=None):
        self.a, self.b = a, b

    def write(self, s):
        self.a.write(s)
        if self.b is not None:
            self.b.write(s)
        return len(s)

    def flush(self):
        if self.b is not None:
            self.b.flush()


def main():
    argv = sys.argv[1:]
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--policy", default="iphumi", choices=["iphumi", "scripted"])
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=60.0, help="s of policy time per episode (the rollout's --duration)")
    ap.add_argument("--placement", default="old_rgb",
                    help="run:<id> (that real run's layout and start pose), random (any real layout, jittered), or a "
                         "group of real runs (old_rgb, depth_policy, ...) to draw from, jittered")
    ap.add_argument("--start-from-run", action="store_true",
                    help="put the arm where the layout's real run started (its first logged pose) instead of the real "
                         "RGB runs' --start-q pose")
    ap.add_argument("--latency", default="real", help="real (drawn from the real runs), wall (this machine's), or seconds")
    ap.add_argument("--ideal", action="append", default=[],
                    help="remove a real-robot imperfection (repeat or comma-separate): gravity (perfect gravity "
                         "compensation, no sag), friction, tracking (the arm is exactly at every command), delays "
                         "(CAN command/measurement), camera-latency, inference-latency (the policy and IK take no "
                         "time), image (no blur or colour grading), all. Default: everything as fitted to the real arm")
    ap.add_argument("--pace", type=float, default=0.0, help="at most this many times faster than real time (0: as fast as possible)")
    ap.add_argument("--params", default=str(sw.PARAMS_FILE))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-record", dest="record", action="store_false")
    ap.add_argument("--overview", action="store_true", help="also record a third-person view")
    ap.add_argument("--rollout-runs", action="store_true", help="also write the console's chunk view (runs/rollouts)")
    ap.add_argument("--verbose", action="store_true", help="show the rollout script's output")
    ap.add_argument("--show", action="store_true",
                    help="open a live window: the policy's camera beside an overview, 15 frames per sim second "
                         "(add --pace 1 to watch in real time; closing the window does not stop the sim)")
    ap.add_argument("--live-fd", type=int, default=-1,
                    help="for sim_panel.py: write the live window's frames, as JPEG with the state shown beside them, "
                         "to this open file descriptor")
    args = ap.parse_args(argv)
    args.rest = rest
    if args.policy == "iphumi" and not args.checkpoint:
        sys.exit("--checkpoint is needed (or --policy scripted)")
    refuse_if_real_bridge()
    signal.signal(signal.SIGUSR1, lambda *_: STOP.set())
    if args.live_fd >= 0:
        _LIVE["file"] = os.fdopen(args.live_fd, "wb")
    if not args.tag:
        args.tag = (Path(args.checkpoint).parent.name if args.checkpoint else args.policy) + f"-s{args.seed}"
    out = Path(args.out_dir) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    ideal = [x for v in args.ideal for x in v.split(",") if x]
    params = sw.Params.load(Path(args.params)).idealized(ideal)
    if "inference-latency" in params.ideal:
        args.latency = "0"
    scene = sw.Scene.load()
    world = World(params, scene)
    mod = load_rollout_module()
    layouts = real_layouts()
    rng = np.random.default_rng(args.seed)
    results = []
    for ep in range(args.episodes):
        if STOP.is_set():
            break
        results.append(run_episode(args, mod, world, ep, rng, layouts, out))
        (out / "episodes.json").write_text(json.dumps({"args": vars(args), "episodes": results}, indent=1, default=float))
    if STOP.is_set():
        print(f"Stopped on request after {len(results)} of {args.episodes} episodes", flush=True)
    n = len(results)
    ok = sum(bool(r.get("success")) for r in results)
    print(f"{ok}/{n} episodes succeeded; summaries in {out / 'episodes.json'}")


if __name__ == "__main__":
    main()
