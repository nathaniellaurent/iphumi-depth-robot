"""A browser control panel for the tape-in-bowl simulator: set a rollout up, start it, watch it live, read its results.

    python bridge/sim_panel.py
    python bridge/sim_panel.py --port 8765

then open http://127.0.0.1:8765 . It only ever starts bridge/sim_rollout.py (one at a time), which never talks to
the arm, the bridge, the phone or a CAN bus. It also refuses to start a rollout while a real (non --sim) bridge
server is running on this machine, as sim_rollout.py itself does.

Live view: sim_rollout.py --live-fd writes the same frames as its --show window (the policy's camera beside an
overview, 15 per sim second) with the state shown beside them into a pipe this server reads; the page gets them as
an MJPEG stream. Stop sends SIGUSR1: the episode under way ends through the rollout's own Ctrl-C path (it disarms
and saves) and no further episode starts. Each rollout goes to outputs/sim/rollouts/panel-<time>-<policy>/, and the
panel's history of rollouts is kept in outputs/sim/rollouts/panel_history.json.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import datetime as dt
import json
import os
import re
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ROOT = REPO.parent  # the repository: training/, diffusion_policy/, robot/
IPHUMI = ROOT / "training"
IPHUMI_DP = ROOT / "diffusion_policy"
OUT = IPHUMI / "outputs" / "sim" / "rollouts"
SCENE = HERE / "sim_scene" / "scene.json"
REAL_RUNS = REPO / "runs"
HISTORY = OUT / "panel_history.json"
PAGE = HERE / "sim_panel.html"

# ------------------------------------------------------------------ what can be run

SWITCHES = [
    ("gravity", "Gravity", "Perfect gravity compensation: the arm does not sag under its own weight."),
    ("friction", "Joint friction", "No friction or damping in the arm's joints."),
    ("tracking", "Tracking", "The arm is exactly where each command puts it, at once (the gripper still moves physically)."),
    ("delays", "Motor-bus delays", "Commands reach the motors and readings come back with no delay."),
    ("camera-latency", "Camera delay", "The picture and depth the policy sees are fresh, not 80-100 ms old."),
    ("inference-latency", "Thinking time", "The policy and the arm's path planning take no time at all."),
    ("image", "Picture effects", "Clean renders: no blur or colour correction added to the camera picture."),
    ("all", "All of them", "Everything above at once: an ideal robot."),
]

RUN_WORDS = {"v3": "Old", "rowema": "New", "slowft": "Slow-motion fine-tune,", "v2": "Oldest (v2 data)",
             "every10": "Trained at 0.33x speed,"}
MODE_WORDS = {"none": "RGB", "pointmap": "depth"}
GROUP_SHORT = {"old_rgb": "old RGB policy", "depth_policy": "depth policy", "early_rgb": "early RGB policy"}
FEATURED = ["ckpt_v3_none_030000", "ckpt_v3_none_015000", "ckpt_rowema_none_030000", "ckpt_slowft_none_008000",
            "ckpt_v3_pointmap_015000", "ckpt_rowema_pointmap_030000", "ckpt_slowft_pointmap_008000",
            "ckpt_every10_none_030000", "ckpt_every10_pointmap_030000"]
GROUP_WORDS = {"old_rgb": "the old RGB policy's real runs", "depth_policy": "the depth policy's real runs",
               "early_rgb": "the early RGB real runs"}


def steps_words(n: int) -> str:
    return f"{n:,} training steps"


def discover_policies() -> list:
    """Every checkpoint folder on disk, labelled in plain words. The first is the default."""
    out = []
    for d in sorted((IPHUMI / "outputs").glob("ckpt_*")):
        if not (d / "pretrained_model" / "config.json").is_file():
            continue
        m = re.fullmatch(r"ckpt_(\w+?)_(?:(none|pointmap)_)?(\d+)", d.name)
        if not m:
            label, featured = d.name, False
        else:
            run, mode, step = m.group(1), m.group(2) or "none", int(m.group(3))
            if run == "slowft":
                label = f"Slow-motion fine-tune, {MODE_WORDS.get(mode, mode)} policy ({steps_words(step)})"
            else:
                label = f"{RUN_WORDS.get(run, run)} {MODE_WORDS.get(mode, mode)} policy ({steps_words(step)})"
            featured = d.name in FEATURED
        out.append({"id": d.name, "label": label, "featured": featured, "kind": "checkpoint",
                    "checkpoint": str(d / "pretrained_model"), "deploy_client": "", "latency": "real"})
    dp_client = IPHUMI_DP / "scripts" / "dp_deploy_client.py"
    if dp_client.is_file():
        found = sorted((IPHUMI_DP / "outputs").glob("*/*/pretrained_model/config.json"))
        by_run = collections.defaultdict(list)
        for f in found:
            by_run[f.parent.parent.parent.name].append(f.parent)
        for run, dirs in sorted(by_run.items()):
            dirs.sort(key=lambda p: p.parent.name)
            for d in dirs:
                step = int(d.parent.name) if d.parent.name.isdigit() else 0
                out.append({"id": f"dp:{run}/{d.parent.name}", "label":
                            f"Diffusion Policy, {run.replace('dp_run', 'run ').replace('_', ' ')} ({steps_words(step)})",
                            "featured": d is dirs[-1] and run == "dp_run1", "kind": "diffusion",
                            "checkpoint": str(d), "deploy_client": str(dp_client), "latency": "0.08"})
    out.append({"id": "scripted", "label": "Scripted test motion (no model: just checks the sim works)",
                "featured": True, "kind": "scripted", "checkpoint": "", "deploy_client": "", "latency": "real"})
    out.sort(key=lambda p: (not p["featured"], FEATURED.index(p["id"]) if p["id"] in FEATURED else 99))
    return out


def discover_layouts() -> dict:
    """The real runs' layouts the sim knows (scene.json), with when each run was and which group it belongs to."""
    try:
        pl = json.loads(SCENE.read_text())["placements"]
    except (OSError, ValueError, KeyError):
        pl = {}
    runs, groups = [], collections.Counter()
    for k, v in sorted(pl.items()):
        if not (v.get("tape_xy") and v.get("bowl_xy")):
            continue
        g = v.get("group") or "other"
        groups[g] += 1
        day = ""
        hits = sorted(REAL_RUNS.glob(f"iphumi_rollout-*-{k}.npz"))
        if hits:
            ds = hits[0].stem.split("-")[1]
            with_day = dt.datetime.strptime(ds, "%Y%m%d")
            day = f" on {with_day.day} {with_day:%b}"
        t = f"{k[:2]}:{k[2:4]}:{k[4:6]}" if len(k) == 6 else k
        tx, ty = v["tape_xy"]
        bx, by = v["bowl_xy"]
        runs.append({"value": f"run:{k}", "group": g,
                     "label": f"Run at {t}{day} ({GROUP_SHORT.get(g, g)})",
                     "detail": f"tape {tx * 100:.0f} cm out, {abs(ty) * 100:.0f} cm {'left' if ty > 0 else 'right'}; "
                               f"bowl {bx * 100:.0f} cm out, {abs(by) * 100:.0f} cm {'left' if by > 0 else 'right'}"})
    grp = [{"value": g, "label": f"Any layout from {GROUP_WORDS.get(g, g)} ({n}), moved up to 1.5 cm"}
           for g, n in sorted(groups.items())]
    grp.append({"value": "random", "label": f"Any real layout ({sum(groups.values())}), moved up to 1.5 cm"})
    return {"runs": runs, "groups": grp}


DEFAULTS = {
    "policy": "ckpt_v3_none_030000", "layout": "run:234858", "start_from_run": False,
    "episodes": 3, "seed": 0, "duration": 30, "pace": "1", "denoise_steps": 32,
    "latency_mode": "real", "latency_s": 0.08, "ideal": [],
    "table_z_mm": -22, "table_clearance_mm": 1, "table_limit": True, "smooth_rows": 5,
    "start_q": "0,0.445,0.14,0.096,0,0", "start_gripper": 0.92, "hand_gap_open_mm": 92, "max_reach_cm": 60,
    "record": True, "overview": True, "show_window": False,
    "iphumi_meta": str(IPHUMI / "data" / "lerobot" / "tape-bowl-v3" / "meta" / "iphumi.json"),
    "extra_launcher": "", "extra_rollout": "",
}


def num(x: float) -> str:
    return "%.6g" % float(x)


def build_command(s: dict, policies: list, tag: str) -> list:
    """sim_rollout.py's command line for the panel's settings (without --live-fd, which the panel adds)."""
    pol = next((p for p in policies if p["id"] == s["policy"]), None)
    if pol is None:
        raise ValueError("Pick a policy from the list.")
    ints = {"episodes": (1, 1000), "seed": (0, 10 ** 9), "denoise_steps": (1, 1000), "smooth_rows": (0, 100)}
    for k, (lo, hi) in ints.items():
        v = int(s[k])
        if not lo <= v <= hi:
            raise ValueError(f"{k.replace('_', ' ')} must be between {lo} and {hi}.")
        s[k] = v
    if not 0.5 <= float(s["duration"]) <= 3600:
        raise ValueError("The episode length must be between 0.5 and 3600 seconds.")
    q = [v for v in str(s["start_q"]).replace(" ", "").split(",") if v != ""]
    if len(q) != 6:
        raise ValueError("The start pose needs six joint angles, separated by commas.")
    [float(v) for v in q]
    if not 0 <= float(s["start_gripper"]) <= 1:
        raise ValueError("The start gripper opening must be between 0 (closed) and 1 (open).")
    if str(s["pace"]) not in ("0", "0.5", "1", "2"):
        raise ValueError("Pick a pace from the list.")
    layout = str(s["layout"])
    if not re.fullmatch(r"run:\d{6}|random|[a-z_]+", layout):
        raise ValueError("Pick a layout from the list.")

    cmd = [sys.executable, "bridge/sim_rollout.py"]
    if pol["kind"] == "scripted":
        cmd += ["--policy", "scripted"]
    else:
        cmd += ["--checkpoint", pol["checkpoint"]]
    cmd += ["--episodes", str(s["episodes"]), "--seed", str(s["seed"]), "--placement", layout]
    if s.get("start_from_run"):
        cmd += ["--start-from-run"]
    cmd += ["--duration", num(s["duration"]), "--pace", str(s["pace"])]
    if s["latency_mode"] == "wall":
        cmd += ["--latency", "wall"]
    elif s["latency_mode"] == "fixed":
        v = float(s["latency_s"])
        if not 0 <= v <= 5:
            raise ValueError("A fixed thinking time must be between 0 and 5 seconds.")
        cmd += ["--latency", num(v)]
    ideal = [x for x in s.get("ideal", []) if x in {k for k, _, _ in SWITCHES}]
    if "all" in ideal:
        ideal = ["all"]
    if ideal:
        cmd += ["--ideal", ",".join(ideal)]
    if not s.get("record"):
        cmd += ["--no-record"]
    if s.get("overview"):
        cmd += ["--overview"]
    if s.get("show_window"):
        cmd += ["--show"]
    cmd += ["--verbose", "--tag", tag]
    cmd += shlex.split(s.get("extra_launcher") or "")
    cmd += ["--", "--iphumi-meta", str(s["iphumi_meta"]), f"--start-q={','.join(q)}",
            "--start-gripper", num(s["start_gripper"]), "--hand-gap-open", num(float(s["hand_gap_open_mm"]) / 1000),
            f"--table-z={num(float(s['table_z_mm']) / 1000)}",
            "--table-clearance", num(float(s["table_clearance_mm"]) / 1000)]
    if not s.get("table_limit", True):
        cmd += ["--no-table-limit"]
    cmd += ["--max-reach", num(float(s["max_reach_cm"]) / 100), "--smooth-rows", str(s["smooth_rows"]),
            "--denoise-steps", str(s["denoise_steps"])]
    if pol["deploy_client"]:
        cmd += ["--deploy-client", pol["deploy_client"]]
    cmd += shlex.split(s.get("extra_rollout") or "")
    return cmd


def terminal_command(cmd: list) -> str:
    return f"cd {shlex.quote(str(REPO))} && {shlex.join(cmd)}"


# ------------------------------------------------------------------ safety


def real_bridges() -> list:
    """Bridge servers on this machine that are not --sim ones (they may be driving the arm). Like sim_rollout.py's
    own check, but a failure to list processes counts as a bridge, so nothing starts."""
    try:
        out = subprocess.run(["ps", "-axo", "pid=,args="], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ["(could not list this machine's processes)"]
    found = []
    for ln in out.splitlines():
        tok = ln.split()
        if len(tok) < 2:
            continue
        if any(Path(t).name in ("yam_bridge_server.py", "macctl.py") for t in tok[1:5]) and "--sim" not in tok:
            found.append(ln.strip())
    return found


# ------------------------------------------------------------------ one rollout at a time


class Live:
    """The newest frame (JPEG) and state from the running rollout's --live-fd pipe."""

    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg = idle_picture("No rollout running")
        self.state: dict = {}
        self.count = 0
        self.plan: dict = {}  # the policy's last plan: compute time on this Mac, the delay the sim then simulated
        self.think_since = None  # wall time the policy began computing (the sim's clock stands still meanwhile)

    def put(self, jpeg: bytes, state: dict | None):
        with self.lock:
            self.jpeg, self.count = jpeg, self.count + 1
            if state is not None:
                self.state = state

    def note(self, state: dict):
        with self.lock:
            if state.get("thinking"):
                self.think_since = time.time()
            else:
                self.think_since = None
                self.plan = {k: state[k] for k in ("compute_s", "delay_s") if k in state}

    def reset(self, jpeg: bytes):
        with self.lock:
            self.jpeg, self.count, self.state, self.plan, self.think_since = jpeg, self.count + 1, {}, {}, None

    def snapshot(self) -> dict:
        with self.lock:
            out = {**self.state, **self.plan}
            if self.think_since is not None:
                out["thinking_s"] = round(time.time() - self.think_since, 2)
            return out


def idle_picture(text: str) -> bytes:
    img = np.full((496, 1280, 3), 32, np.uint8)
    for x0, title in ((0, "the policy's camera"), (640, "overview")):
        cv2.putText(img, title, (x0 + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.line(img, (640, 0), (640, 496), (70, 70, 70), 1)
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.putText(img, text, ((1280 - w) // 2, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (210, 210, 210), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


class Runner:
    def __init__(self):
        self.lock = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.run: dict | None = None  # the rollout under way (also history[0])
        self.log = collections.deque(maxlen=4000)  # (number, line)
        self.log_n = 0
        self.live = Live()
        self.history = self._load_history()
        self._ep_mtime = 0.0

    # ---- history
    def _load_history(self) -> list:
        try:
            h = json.loads(HISTORY.read_text())
        except (OSError, ValueError):
            return []
        for r in h:
            if r.get("status") in ("starting", "running", "stopping"):
                r["status"] = "ended when the panel closed"
        return h

    def _save_history(self):
        try:
            OUT.mkdir(parents=True, exist_ok=True)
            tmp = HISTORY.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.history[:200], indent=1, default=str))
            tmp.replace(HISTORY)
        except OSError:
            pass

    # ---- start / stop
    def start(self, settings: dict, policies: list) -> dict:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                raise HTTPException(409, "A rollout is already running. Stop it first.")
            real = real_bridges()
            if real:
                raise HTTPException(403, "A real robot bridge is running on this machine, so the panel will not start "
                                         "a simulation next to it: " + "; ".join(real))
            s = {**DEFAULTS, **settings}
            pol = next((p for p in policies if p["id"] == s["policy"]), None)
            short = (pol["id"].replace("dp:", "dp-").replace("/", "-") if pol else "policy")
            tag = f"panel-{dt.datetime.now():%Y%m%d-%H%M%S}-{short}"
            try:
                cmd = build_command(s, policies, tag)
            except (ValueError, KeyError, TypeError) as e:
                raise HTTPException(400, str(e) or "A setting is not valid.")
            out = OUT / tag
            out.mkdir(parents=True, exist_ok=True)
            r, w = os.pipe()
            full = cmd[:cmd.index("--")] + ["--live-fd", str(w)] + cmd[cmd.index("--"):]
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            try:
                self.proc = subprocess.Popen(full, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, pass_fds=(w,), env=env, start_new_session=True)
            finally:
                os.close(w)
            self.log.clear()
            self._line(f"Started: {terminal_command(cmd)}")
            self.live.reset(idle_picture("Starting: loading the simulator and the policy..."))
            self._ep_mtime = 0.0
            self.run = {"tag": tag, "out": str(out), "started": time.time(), "ended": None, "status": "running",
                        "policy": pol["label"] if pol else s["policy"], "settings": s,
                        "layout": s["layout"], "episodes_wanted": s["episodes"],
                        "command": terminal_command(cmd), "episodes": [], "exit_code": None, "pid": self.proc.pid}
            self.history.insert(0, self.run)
            self._save_history()
            threading.Thread(target=self._read_output, args=(self.proc, out), daemon=True).start()
            threading.Thread(target=self._read_live, args=(r,), daemon=True).start()
            return self.run

    def stop(self, force: bool = False) -> str:
        with self.lock:
            p = self.proc
            if p is None or p.poll() is not None:
                return "Nothing is running."
            if force:
                p.kill()
                self._line("Force-stopped: the episode under way was not saved.")
                return "Force-stopped."
            p.send_signal(signal.SIGUSR1)
            if self.run is not None:
                self.run["status"] = "stopping"
            self._line("Stop asked: the episode under way ends and saves, and no further episode starts.")
            return "Stopping: the episode under way ends and saves its files."

    def shutdown(self):
        p = self.proc
        if p is not None and p.poll() is None:
            p.send_signal(signal.SIGUSR1)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()

    # ---- the rollout's output
    def _line(self, text: str):
        with self.lock:
            self.log_n += 1
            self.log.append((self.log_n, text))

    def _read_output(self, proc: subprocess.Popen, out: Path):
        f = open(out / "panel_output.txt", "w", encoding="utf-8")
        pending = ""
        while True:
            chunk = proc.stdout.read1(65536) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
            if not chunk:
                break
            text = chunk.decode("utf-8", "replace")
            f.write(text)
            f.flush()
            pending += text.replace("\r\n", "\n")
            *lines, pending = re.split(r"[\n\r]", pending)
            for ln in lines:
                if ln.strip():
                    self._line(ln)
        if pending.strip():
            self._line(pending)
        code = proc.wait()
        f.close()
        with self.lock:
            run = self.run
            if run is not None and run.get("pid") == proc.pid:
                self._refresh_episodes(force=True)
                was = run["status"]
                run["exit_code"] = code
                run["ended"] = time.time()
                if code == -signal.SIGKILL:
                    run["status"] = "force-stopped"
                elif was == "stopping":
                    run["status"] = "stopped"
                elif code == 0:
                    run["status"] = "finished"
                elif code < 0:
                    run["status"] = f"ended by signal {-code}"
                else:
                    run["status"] = "failed (see the output)"
                self._line(f"The rollout ended: {run['status']}.")
                self._save_history()

    def _read_live(self, fd: int):
        f = os.fdopen(fd, "rb")
        try:
            while True:
                head = f.read(8)
                if len(head) < 8:
                    break
                nj, ni = struct.unpack("<2I", head)
                js, img = f.read(nj), f.read(ni) if ni else b""
                if len(img) < ni:
                    break
                try:
                    state = json.loads(js)
                except ValueError:
                    state = None
                if ni == 0:
                    if state is not None:
                        self.live.note(state)
                else:
                    self.live.put(img, state)
        finally:
            f.close()

    def _refresh_episodes(self, force: bool = False):
        run = self.run
        if run is None:
            return
        f = Path(run["out"]) / "episodes.json"
        try:
            m = f.stat().st_mtime
        except OSError:
            return
        if m == self._ep_mtime and not force:
            return
        try:
            eps = json.loads(f.read_text())["episodes"]
        except (OSError, ValueError, KeyError):
            return
        self._ep_mtime = m
        run["episodes"] = [episode_row(run["out"], e) for e in eps]
        self._save_history()

    def status(self, log_after: int) -> dict:
        with self.lock:
            running = self.proc is not None and self.proc.poll() is None
            if running:
                self._refresh_episodes()
            lines = [(n, t) for n, t in self.log if n > log_after]
            return {"running": running, "run": self.run, "live": self.live.snapshot() if running else {},
                    "log": lines, "log_n": self.log_n, "history": self.history[:100]}


def episode_row(out: str, e: dict) -> dict:
    """One episode of episodes.json, as the page shows it."""
    name = e.get("name", "")
    vids = []
    for suffix, label in (("", "camera video"), ("-overview", "overview video")):
        p = Path(out) / f"{name}{suffix}.mp4"
        if p.is_file() and p.stat().st_size > 0:
            vids.append({"label": label, "file": p.name})
    closes = e.get("close_events", [])
    return {"episode": e.get("episode"), "layout_from": e.get("layout_from"), "success": e.get("success"),
            "lifted": e.get("lifted"), "max_lift_mm": e.get("max_lift_mm"), "in_bowl": e.get("final_tape_in_bowl"),
            "closes": e.get("grasp_attempts"), "holding": e.get("grasps_holding"),
            "close_heights_mm": [round(c.get("tip_above_table_mm_gt", c.get("tip_above_table_mm", 0))) for c in closes],
            "ideal": e.get("ideal", []), "sim_seconds": e.get("sim_seconds"), "wall_seconds": e.get("wall_seconds"),
            "error": e.get("error"), "stopped": e.get("stopped_on_request", False), "videos": vids}


# ------------------------------------------------------------------ web


def make_app() -> FastAPI:
    runner = Runner()

    @contextlib.asynccontextmanager
    async def lifespan(app):
        yield
        runner.shutdown()

    app = FastAPI(lifespan=lifespan)
    app.state.runner = runner
    policies = discover_policies()
    layouts = discover_layouts()

    @app.get("/", response_class=HTMLResponse)
    def page():
        return HTMLResponse(PAGE.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})

    @app.get("/api/config")
    def config():
        return {"policies": policies, "layouts": layouts, "defaults": DEFAULTS,
                "switches": [{"id": k, "label": a, "explain": b} for k, a, b in SWITCHES]}

    @app.post("/api/preview")
    def preview(settings: dict):
        s = {**DEFAULTS, **settings}
        try:
            return {"command": terminal_command(build_command(s, policies, "panel-<time>-<policy>"))}
        except (ValueError, KeyError, TypeError) as e:
            return {"command": "", "error": str(e) or "A setting is not valid."}

    @app.post("/api/start")
    def start(settings: dict):
        return runner.start(settings, policies)

    @app.post("/api/stop")
    def stop(body: dict | None = None):
        return {"message": runner.stop(force=bool((body or {}).get("force")))}

    @app.get("/api/status")
    def status(log_after: int = 0):
        return runner.status(log_after)

    @app.get("/api/safety")
    def safety():
        return {"real_bridges": real_bridges()}

    @app.get("/live.mjpg")
    async def live():
        async def frames():
            last = -1
            while True:
                lv = runner.live
                if lv.count != last:
                    with lv.lock:
                        jpg, last = lv.jpeg, lv.count
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() +
                           b"\r\n\r\n" + jpg + b"\r\n")
                await asyncio.sleep(0.03)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    def rollout_file(tag: str, file: str) -> Path:
        if not re.fullmatch(r"[\w.\-]+", tag) or not re.fullmatch(r"[\w.\-]+\.mp4", file):
            raise HTTPException(404, "No such video")
        p = (OUT / tag / file).resolve()
        if OUT.resolve() not in p.parents or not p.is_file():
            raise HTTPException(404, "No such video")
        return p

    @app.get("/video/{tag}/{file}")
    def video(tag: str, file: str):
        """The video as the browser can play it: H.264 as it is, or an older run's MPEG-4 part 2 re-encoded once."""
        src = rollout_file(tag, file)
        probe = subprocess.run([shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe", "-v", "error",
                                "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0",
                                str(src)], capture_output=True, text=True, timeout=30)
        if probe.stdout.strip() == "h264":  # sim_rollout.py now writes H.264 itself; older runs are converted here
            return FileResponse(src, media_type="video/mp4")
        web = src.parent / "web" / src.name
        if not web.is_file() or web.stat().st_mtime < src.stat().st_mtime:
            ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
            web.parent.mkdir(exist_ok=True)
            tmp = web.with_name(web.stem + ".part.mp4")
            res = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
                                  "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
                                 capture_output=True, text=True, timeout=600)
            if res.returncode != 0:
                raise HTTPException(500, "Could not convert the video for the browser: " + res.stderr[-500:])
            tmp.replace(web)
        return FileResponse(web, media_type="video/mp4")

    @app.post("/api/open")
    def open_file(body: dict):
        """Open a rollout's video in the Mac's own player, or its folder in Finder."""
        tag, file = str(body.get("tag", "")), str(body.get("file", ""))
        if file:
            p = rollout_file(tag, file)
            subprocess.Popen(["open", str(p)])
        else:
            if not re.fullmatch(r"[\w.\-]+", tag) or not (OUT / tag).is_dir():
                raise HTTPException(404, "No such rollout folder")
            subprocess.Popen(["open", str(OUT / tag)])
        return {"ok": True}

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    print(f"Simulator control panel: open http://127.0.0.1:{args.port} in a browser (Ctrl-C here to close it)")
    config = uvicorn.Config(make_app(), host="127.0.0.1", port=args.port, log_level="warning",
                            timeout_graceful_shutdown=2)
    uvicorn.Server(config).run()


if __name__ == "__main__":
    main()
