"""Replay a handheld IphUMI demonstration as UMI action chunks, decoded for the arm, into the console.

    .venv-i2rt/bin/python -m yam_console.replay ~/Downloads/<recording folder>            # stream to the console
    .venv-i2rt/bin/python -m yam_console.replay ~/Downloads/<recording folder> --dry      # just print the report

What a trained UMI policy would send is the gripper's motion over the next H steps relative to where
it is now. A demo cut into windows is exactly that, with a human as the "policy". So each cycle:

  1. Take the H demo poses from step k (resampled from the phone's 60 Hz to the action rate, --hz 20).
  2. Make them relative to the first: T_rel_i = inv(T_k) @ T_(k+i)   (decode.relative_to_first).
  3. Decode on the arm from the joints at the observation (decode.decode): IK per step, cut and held at
     the first unreachable step or joint jump.
  4. Send the chunk (joints, requested poses, the 10-number actions, ik_ok) and the recorded camera
     frames to the console's telemetry port, then wait --exec-horizon steps and repeat from k + s.

The observation for the next chunk is where this chunk had the arm at step s, as if it tracked
perfectly. The start (--start-q) is "auto" by default: the demo is set down in the arm's workspace
(gravity kept, its first finger direction pointing straight out from the base) where the arm can
follow all of it. "arm" starts from the real arm's joints instead (needs --bridge).

Nothing is sent to the bridge. --bridge is read once, at the start: the arm's joints and its step
counter, so the console's "now" marker lines up while it is connected. It is read only once on
purpose: every state() call resets the bridge's client watchdog, so a replay that kept polling
would keep an armed bridge alive after the console that armed it went quiet.

Phases: at 20 Hz a 60 Hz recording holds three interleaved 20 Hz sequences, starting 0, 1 and 2
frames (0, 16.7, 33.3 ms) in. --phase picks one. They are the same motion shifted by a frame, so for
training they are augmentation, not three independent demos: keep all phases of a demo in the same
train/validation split.

The demo is converted to the grip frame with the handheld's camera mount (yam_console/handheld.py):
ARKit's camera axes (x right, y up, z back) -> OpenCV's (x right, y down, z forward) -> grip frame.
The recording holds no finger width, so the gripper holds its opening.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np

from yam_console import decode as dc
from yam_console import handheld as hh
from yam_console import kinematics_core as kc

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "bridge"))
from telemetry_client import Telemetry  # noqa: E402

ARKIT_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])  # ARKit camera axes -> OpenCV camera axes
FRAME_WIDTH = 480
FRAME_CACHE = REPO / "runs" / "frames"
LEROBOT_PY = REPO / ".venv-lerobot" / "bin" / "python"  # has OpenCV, which this venv lacks


@dataclass
class Demo:
    name: str
    times: np.ndarray  # [N] seconds from the first pose
    T_world_cam: np.ndarray  # [N,4,4] OpenCV-axis camera poses in the ARKit session frame
    video: Optional[str]  # the main camera's rgb.mp4, one frame per pose
    meta: dict


def load_demo(path: str) -> Demo:
    """An IphUMI recording: its folder or its .json."""
    path = os.path.expanduser(path)
    js = path if path.endswith(".json") else (glob.glob(os.path.join(path, "*.json")) or [""])[0]
    if not os.path.isfile(js):
        raise FileNotFoundError(f"no IphUMI recording .json in {path}")
    meta = json.load(open(js))
    P = np.asarray(meta["poseTransforms"], dtype=float).reshape(-1, 4, 4)
    stamps = [datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() for s in meta["poseTimes"]]
    video = js[: -len(".json")] + "_rgb.mp4"
    return Demo(
        name=Path(js).stem, times=np.asarray(stamps) - stamps[0], T_world_cam=P @ ARKIT_TO_CV,
        video=video if os.path.isfile(video) else None,
        meta={k: v for k, v in meta.items() if not isinstance(v, list)},
    )


def grip_poses(demo: Demo, handheld_urdf: str) -> np.ndarray:
    """[N,4,4] the handheld's grip frame in the session frame: T_world_cam @ inv(T_grip_cam)."""
    poses = hh.load(handheld_urdf).link_poses(0.0)
    T_grip_cam = np.linalg.inv(poses["grip_frame"]) @ poses["iphone_main_camera"]
    return demo.T_world_cam @ np.linalg.inv(T_grip_cam)


def phase_offsets(times: np.ndarray, hz: float) -> np.ndarray:
    """Start times (s) of the interleaved hz sequences a recording holds: one per source frame within a
    step (0, 1/60, 2/60 s for 60 Hz poses at 20 Hz)."""
    frame = float(np.median(np.diff(times)))
    n = max(1, int(round(1.0 / (hz * frame))))
    return np.asarray(times[:n], dtype=float) - times[0]  # each phase starts on a real frame


def resample(times: np.ndarray, T: np.ndarray, hz: float, offset: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Poses at a uniform hz from offset s in: positions linearly, rotations by slerp. Returns (times, poses)."""
    from scipy.spatial.transform import Rotation, Slerp

    t = np.arange(offset, times[-1] + 1e-9, 1.0 / hz)
    out = np.tile(np.eye(4), (len(t), 1, 1))
    out[:, :3, :3] = Slerp(times, Rotation.from_matrix(T[:, :3, :3]))(t).as_matrix()
    for a in range(3):
        out[:, a, 3] = np.interp(t, times, T[:, a, 3])
    return t, out


def windows(T: np.ndarray, H: int, s: int) -> Iterator[Tuple[int, np.ndarray]]:
    """(k, T_rel [H,4,4]) every s steps; past the demo's end the last pose repeats (the hand stopped)."""
    for k in range(0, len(T) - 1, s):
        yield k, window_at(T, k, H)


def window_at(T: np.ndarray, k: int, H: int) -> np.ndarray:
    idx = np.minimum(np.arange(k, k + H), len(T) - 1)
    return dc.relative_to_first(T[idx])


# ------------------------------------------------------------------ camera frames


def frame_dir(demo: Demo) -> Path:
    return FRAME_CACHE / demo.name


def extract_frames(demo: Demo, width: int = FRAME_WIDTH) -> Optional[Path]:
    """The recording's frames as JPEGs (cached under runs/frames/). OpenCV runs in .venv-lerobot."""
    out = frame_dir(demo)
    if out.is_dir() and any(out.glob("*.jpg")):
        return out
    if demo.video is None:
        return None
    if not LEROBOT_PY.exists():
        print(f"no {LEROBOT_PY} to decode the video with: replaying without camera frames")
        return None
    out.mkdir(parents=True, exist_ok=True)
    code = (
        "import cv2, sys\n"
        "cap = cv2.VideoCapture(sys.argv[1]); i = 0\n"
        "while True:\n"
        "    ok, f = cap.read()\n"
        "    if not ok: break\n"
        "    h, w = f.shape[:2]; f = cv2.resize(f, (int(sys.argv[3]), int(h * int(sys.argv[3]) / w)), interpolation=cv2.INTER_AREA)\n"
        "    cv2.imwrite(f'{sys.argv[2]}/{i:05d}.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 80]); i += 1\n"
        "print(i)\n"
    )
    print(f"extracting {demo.name} frames to {out} ...", flush=True)
    r = subprocess.run([str(LEROBOT_PY), "-c", code, demo.video, str(out), str(width)], capture_output=True, text=True)
    if r.returncode != 0:
        print("frame extraction failed:", r.stderr.strip().splitlines()[-1:] or r.stderr)
        return None
    print(f"  {r.stdout.strip()} frames")
    return out


def load_frames(folder: Optional[Path]) -> List[bytes]:
    return [p.read_bytes() for p in sorted(folder.glob("*.jpg"))] if folder else []


# ------------------------------------------------------------------ replay


@dataclass
class ChunkReport:
    k: int
    ok: int
    H: int
    first_fail: Optional[int]
    why: str
    max_pos_mm: float
    ms: float
    max_speed: float  # fastest joint, rad/s, over the steps that decoded (the bridge limits it to 1 rad/s)


def decode_demo(arm: kc.Arm, T: np.ndarray, q_start: np.ndarray, H: int, s: int):
    """Decode every window of a resampled demo, each observed where the last one had the arm at step s.
    Yields (k, q_obs, Decoded)."""
    X = dc.grip_in_site(arm)
    q_obs = np.asarray(q_start, dtype=float)
    for k, T_rel in windows(T, H, s):
        d = dc.decode(arm, q_obs, T_rel, X=X)
        yield k, q_obs, d
        q_obs = d.joints[min(s, H - 1)]


def report(k: int, d: dc.Decoded, hz: float = 20.0) -> ChunkReport:
    ok = int(d.ik_ok.sum())
    ff = d.first_fail
    speed = float(np.abs(np.diff(d.joints[:ok, :-1], axis=0)).max() * hz) if ok > 1 else 0.0
    return ChunkReport(k, ok, len(d.ik_ok), ff, "" if ff is None else d.status[ff],
                       float(d.pos_err[d.ik_ok].max() * 1000) if ok else float("nan"), d.solve_ms, speed)


def print_report(r: ChunkReport, hz: float) -> None:
    fail = "" if r.first_fail is None else f"  cut at step {r.first_fail} ({r.why}), held after"
    print(f"  step {r.k:4d} (t {r.k / hz:5.2f} s): {r.ok:2d}/{r.H} ok, IK err {r.max_pos_mm:.2f} mm, "
          f"fastest joint {r.max_speed:.2f} rad/s, decode {r.ms:3.0f} ms{fail}")


# ARKit's session frame has +Y up; the arm's base frame has +Z up.
ARKIT_TO_BASE = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def place_demo(T: np.ndarray, yaw: float, origin: np.ndarray) -> np.ndarray:
    """The demo's grip poses set down rigidly in the arm's base frame: up stays up, the first pose's fingers
    point along yaw (0 = straight out from the base), and the first pose sits at origin."""
    B = np.einsum("ij,njk->nik", ARKIT_TO_BASE, T)
    f = B[0, :3, 1]  # first pose's finger direction
    turn = np.eye(4)
    turn[:3, :3] = kc.axis_angle_R(np.array([0.0, 0.0, 1.0]), yaw - np.arctan2(f[1], f[0]))
    B = np.einsum("ij,njk->nik", turn, B)
    B[:, :3, 3] += np.asarray(origin, dtype=float) - B[0, :3, 3]
    return B


def reachable_prefix(arm: kc.Arm, T_site: np.ndarray, q_seed: np.ndarray, every: int = 5) -> Tuple[int, np.ndarray]:
    """Follow absolute site poses with seeded IK (every n-th): (steps followed before the first failure, q at step 0)."""
    q, q_first = np.asarray(q_seed, dtype=float), None
    for i in range(0, len(T_site), every):
        tr = kc.solve_ik_trace(arm, T_site[i], q, max_iters=100)
        Tq = kc.fk(arm, tr.q_final)
        bad = (np.linalg.norm(Tq[:3, 3] - T_site[i][:3, 3]) > dc.POS_TOL_M
               or dc._rot_angle(Tq[:3, :3].T @ T_site[i][:3, :3]) > dc.ROT_TOL_RAD
               or (q_first is not None and np.max(np.abs(tr.q_final - q)) > dc.MAX_JUMP_RAD * every))
        if bad:
            return i, q_first
        q = tr.q_final
        if q_first is None:
            q_first = q
    return len(T_site), q_first


def auto_start(arm: kc.Arm, T: np.ndarray, verbose: bool = True) -> Tuple[np.ndarray, int]:
    """Where to start the arm so the whole demo stays reachable: search where to set the demo down (gravity kept,
    first finger direction pointing straight out). Returns (arm joints at the first pose, steps reachable)."""
    X = dc.grip_in_site(arm)
    Xi = np.linalg.inv(X)
    home = kc.home_q(arm)
    best = (-1, 0.0, None, None)
    for x in (0.25, 0.3, 0.35, 0.4, 0.2, 0.45):
        for z in (0.25, 0.15, 0.35, 0.05, 0.45):
            for y in (0.0, -0.1, 0.1):
                for yaw in (0.0,):
                    T_site = place_demo(T, yaw, (x, y, z)) @ Xi
                    n, q0 = reachable_prefix(arm, T_site, home)
                    score = (n, -np.linalg.norm(q0 - home) if q0 is not None else -np.inf)
                    if score > best[:2]:
                        best = (n, score[1], q0, (x, y, z))
                    if n == len(T):
                        break
                if best[0] == len(T):
                    break
            if best[0] == len(T):
                break
        if best[0] == len(T):
            break
    n, _, q0, origin = best
    if verbose:
        print(f"auto start: demo's first grip pose at {np.round(origin, 2).tolist()} m (fingers straight out), "
              f"{n}/{len(T)} steps reachable, arm joints {np.round(np.degrees(q0), 0).tolist()} deg")
    return (q0 if q0 is not None else home), n


def read_bridge_once(addr: str) -> Tuple[np.ndarray, int, float]:
    """(arm joints, step, hz) from one state() call, then disconnect (see the module docstring)."""
    from yam_bridge_client import YamBridge

    host, _, port = addr.partition(":")
    b = YamBridge(host, int(port or 11400))
    try:
        st, hz = b.state(), float(b.info()["hz"])
    finally:
        b.close()
    return np.asarray(st["joint_pos"], dtype=float), int(st["step"]), hz


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("demo", help="IphUMI recording folder (or its .json)")
    p.add_argument("--end-effector", default="umi_phone_plate_20deg")
    p.add_argument("--handheld", default="", help="handheld URDF the demo was recorded with (default: the one "
                                                  "matching --end-effector)")
    p.add_argument("--hz", type=float, default=0.0, help="action rate the chunk is indexed at (default: the "
                                                          "bridge's with --bridge, else 20)")
    p.add_argument("--phase", type=int, default=0, help="which interleaved --hz sequence of the recording (0, 1, 2 "
                                                       "for 60 Hz poses at 20 Hz)")
    p.add_argument("--chunk", type=int, default=50, help="H, actions per chunk")
    p.add_argument("--exec-horizon", type=int, default=25, help="s, steps between chunks")
    p.add_argument("--bridge", default="", help="host:port of the bridge your console is connected to: read once "
                                               "for its step clock (and the arm's joints with --start-q arm)")
    p.add_argument("--start-q", default="auto", help="'auto' (place the demo where the arm can follow all of it), "
                                                    "'arm' (the real arm's joints, via --bridge), 'home', or "
                                                    "comma-separated arm joints in rad")
    p.add_argument("--telemetry", default="127.0.0.1:11500", help="the console's telemetry feed")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed")
    p.add_argument("--loop", action="store_true", help="replay until Ctrl+C")
    p.add_argument("--no-frames", action="store_true", help="don't send the recorded camera frames")
    p.add_argument("--dry", action="store_true", help="decode the whole demo, print the report, send nothing")
    a = p.parse_args()

    demo = load_demo(a.demo)
    handheld = a.handheld or hh.HANDHELD_FOR[a.end_effector]
    arm = kc.load_arm(end_effector=a.end_effector)

    q_arm, step_at_start, t_step0 = None, 0, time.monotonic()
    if a.bridge:
        q_arm, step_at_start, bridge_hz = read_bridge_once(a.bridge)
        t_step0 = time.monotonic()
        if a.hz and abs(bridge_hz - a.hz) > 1e-6:
            print(f"note: the bridge's step clock runs at {bridge_hz:g} Hz, not --hz {a.hz:g}")
        a.hz = a.hz or bridge_hz
    a.hz = a.hz or 20.0

    offsets = phase_offsets(demo.times, a.hz)
    if not 0 <= a.phase < len(offsets):
        sys.exit(f"--phase must be 0..{len(offsets) - 1} for {a.hz:g} Hz")
    t, T = resample(demo.times, grip_poses(demo, handheld), a.hz, offsets[a.phase])
    H, s = a.chunk, a.exec_horizon
    print(f"{demo.name}: {len(demo.times)} poses over {demo.times[-1]:.2f} s -> {len(T)} steps at {a.hz:g} Hz "
          f"(phase {a.phase} of {len(offsets)}, from {offsets[a.phase] * 1000:.1f} ms); handheld {handheld}, "
          f"arm {a.end_effector}, H {H} ({H / a.hz:.2f} s), s {s} ({s / a.hz:.2f} s)")
    if a.start_q == "arm":
        if q_arm is None:
            sys.exit("--start-q arm needs --bridge")
        q_start = q_arm
        print(f"start from the arm's joints: {np.round(np.degrees(q_start[:arm.n]), 1).tolist()} deg")
    elif a.start_q == "auto":
        q_start = np.append(auto_start(arm, T)[0], arm.opening)
    elif a.start_q == "home":
        q_start = np.append(kc.home_q(arm), arm.opening)
    else:
        q_start = np.array([float(x) for x in a.start_q.split(",")])

    if a.dry:
        reports = [report(k, d, a.hz) for k, _, d in decode_demo(arm, T, q_start, H, s)]
        for r in reports:
            print_report(r, a.hz)
        cut = [r for r in reports if r.first_fail is not None]
        print(f"{len(reports)} chunks, {len(cut)} cut short; decode {np.median([r.ms for r in reports]):.0f} ms median")
        return

    frames = [] if a.no_frames else load_frames(extract_frames(demo))
    tel = Telemetry(a.telemetry, source="replay")
    playhead = {"k": 0, "obs_step": 0}
    stop = threading.Event()

    def stream() -> None:  # the recorded frame for the step playing now, ~15 fps
        while frames and not stop.is_set():
            k = playhead["k"]
            idx = int(np.clip(np.searchsorted(demo.times, t[min(k, len(t) - 1)]), 0, len(frames) - 1))
            tel.frame("demo", playhead["obs_step"], frames[idx], t_capture=time.monotonic())
            time.sleep(1 / 15)

    threading.Thread(target=stream, daemon=True).start()
    print(f"streaming to the console at {tel.addr} ({len(frames)} frames); Ctrl+C to stop")
    chunk_id = 0
    plan = list(decode_demo(arm, T, q_start, H, s))  # decode up front, so playback timing is steady
    try:
        while True:
            for k, q_obs, d in plan:
                t_obs = time.monotonic()
                # The bridge's step clock, extrapolated from the one reading (it counts at a.hz).
                obs_step = step_at_start + int(round((t_obs - t_step0) * a.hz))
                chunk_id += 1
                tel.chunk(chunk_id, obs_step, t_obs, t_obs, t_obs + d.solve_ms / 1000, a.hz, s, d.joints,
                          poses=d.poses, actions=d.actions, ik_ok=d.ik_ok,
                          prev_id=chunk_id - 1 if chunk_id > 1 else None)
                print_report(report(k, d, a.hz), a.hz)
                # Play s steps of this chunk: move the frame playhead through them in real time.
                t_next = t_obs
                for j in range(s):
                    playhead.update(k=k + j, obs_step=obs_step + j)
                    t_next += 1.0 / (a.hz * a.speed)
                    time.sleep(max(0.0, t_next - time.monotonic()))
            if not a.loop:
                break
            print("-- loop --")
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        time.sleep(0.1)
        print(f"telemetry: {tel.sent} sent, {tel.dropped} dropped")
        tel.close()



if __name__ == "__main__":
    main()
