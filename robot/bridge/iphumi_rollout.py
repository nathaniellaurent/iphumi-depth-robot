"""Run an iPhUMI policy (training/scripts/06_deploy_client.py) on the YAM through the bridge.

    python bridge/iphumi_rollout.py --policy scripted --camera synthetic      # no model: 5 cm out and back, a frame check
    python bridge/iphumi_rollout.py --checkpoint <.../pretrained_model> --dry-run          # the model, arm never armed
    python bridge/iphumi_rollout.py --checkpoint <.../pretrained_model> --duration 30      # the rollout

The policy speaks in gripper poses RELATIVE to the pose at its observation; the bridge wants ABSOLUTE joint targets.
PolicyClient.infer() already hides the relative part: it takes and returns absolute 4x4 TCP poses in whatever fixed
frame the caller uses. So this file only has to do three conversions, and get each one exactly right:

  1. Frame.  The policy's TCP is the dataset's TCP (iPhUMI "tcp_pose_in_arkit_frame": x right, y down, z forward out
     of the gripper, origin between the fingertips). The arm's IK site is grasp_site. X = grasp_site <- dataset TCP
     is fixed by the end effector and computed from the model (tcp_in_site):
         T_tcp(q)   = FK(q) @ X                  what the policy is told the gripper pose is (arm base frame)
         site goal  = T_tcp_target @ inv(X)      what IK is asked for
     Relative actions do not care where the base frame is (A = inv(T_0) T_k is unchanged by any fixed world
     transform), so no ARKit-world-to-base calibration exists or is needed. They DO care which body frame T is:
     a wrong X turns every action into inv(X_err) A X_err.
  2. Width.  The dataset's width is not the true finger gap and neither is the bridge's gripper command (0..1).
     WidthMap converts both ways: commands out, and the measured opening back into the policy's state.
  3. Time.   One bridge step = one policy tick (20 Hz). The observation is taken at step k0, and row i of the
     returned chunk is the target for step k0 + i, which is exactly submit_chunk(k0, rows): the bridge drops the
     rows that went stale during inference. For real-time chunking the policy is also given what the previous
     chunk still holds for steps k0, k0+1, ... (as absolute TCP poses; infer() re-anchors them) and the delay d.

Each cycle:
    frame, (k0, q_now, q_prev)  <- camera, bridge.log(2)          measured joints at steps k0 and k0 - 1
    T_now, T_prev               = FK(q) @ X
    poses, widths               = client.infer(rgb, T_now, T_prev, width, leftover poses, leftover widths, d)
    poses, widths               = smooth_chunk(...)      row-to-row noise out; the committed rows kept exactly
    joints[H, 7]                = IK(poses @ inv(X)), gripper = WidthMap(widths)      (yam_console.decode)
    joints                      = fit_to_speed(...)      time stretched where a joint would exceed the bridge's limit
    limits                      the chunk stops at the first row that breaks one, and holds the row before it:
                                the rows before it are still sent and played (a partial chunk)
    bridge.submit_chunk(k0, joints)
then wait until the arm has played the first --replan-steps rows of the policy's own chunk. When the chunk was
slowed to fit the bridge's speed limit that takes more than --replan-steps bridge steps (--replan-on progress, the
default); --replan-on clock looks again after --replan-steps bridge steps whatever the arm has got through.

Limits (this script's own: the bridge has none in Cartesian space, and other clients are not covered):
  table   no part of the arm, gripper, fingers, phone mount or phone is commanded closer to the table than
          --table-clearance (TableGuard: the model's meshes against the plane z = --table-z). On by default.
  reach   the TCP stays within --max-reach of where it was at the start.
  ik      IK could not reach a row, or only by flipping the arm's configuration (yam_console.decode).
Whichever stops a chunk is printed here, sent to the console with the chunk (--telemetry) and shown there as a
banner under the status bar, a pill in it and a line in the Terminal tab: red for the table, amber for the others.

--step-mode: you choose how many actions play, typed in this terminal (N + Enter, Enter repeats, c continues at full
speed, q stops as Ctrl-C does). Every step the loop sees is then a policy step that advances only while a batch plays
(StepBridge), so observations, inference and hand-overs fall on the same policy steps as at full speed.

The console's chunk view: every armed run is written as it goes to runs/rollouts/<id>.json and its observation frames
to runs/frames/<id>/ (yam_console/policy_run.py; --rollout-runs), and stays in the Rollouts list afterwards.

Stopping: Ctrl-C (q in --step-mode) ends an armed run with the arm holding, and the log (--out), the video (--record)
and their copies (--keep) are written before the script exits. Ctrl-C again while they are being written waits
instead of cutting the saving short (ShutdownGuard). A run that stops on an error saves the same way, then raises it.
With a depth policy the log also holds every observation's depth map as the policy got it (chunk_depth: metres,
float16, at the policy's depth size) and its intrinsics (chunk_depth_K: fx, fy, cx, cy at that size).

--policy-server: the model is the one bridge/policy_server.py keeps loaded in another terminal, so a run starts
without loading weights. Flags about the model (--checkpoint, --deploy-client, --device, --denoise-steps,
--execution-horizon, --no-rtc, --task) are then checked against the server's: a different value refuses the run, a
flag left out takes the server's value, and the log has the server's settings (run_policy_server).

Needs one environment that has both sides: LeRobot + the policy plugin + iphumi_vla (the policy), and mujoco +
mink + i2rt + trimesh + portal (this repo's kinematics). --policy scripted needs only the second half.

NEVER RUN ON THE ARM. Run against the --sim bridge with --policy scripted (the arm's measured TCP follows the
scripted path on each axis) and with an untrained checkpoint (the calls go through). Not checked on hardware: that
the model's phone and finger geometry match the real mount, the gripper's direction and width map, the camera's
field of view and delay, and how far the real arm lags its targets.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import savgol_filter  # imported here, not on first use: the first import takes about a second,
from scipy.spatial import ConvexHull  # and a client that is silent for a second mid-rollout gets disarmed
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from iphumi_usb_camera import IphumiUsbCamera, IphumiUsbDepth  # noqa: E402
from yam_bridge_client import DEFAULT_PORT, YamBridge  # noqa: E402
from yam_console import decode as dc  # noqa: E402
from yam_console import kinematics_core as kc  # noqa: E402
from yam_console.handheld import arm_site_pose  # noqa: E402

IPHUMI = REPO.parent / "training"  # the training code (training/ in this repository)
CAMERA_SITE = "iphone_main_camera"  # OpenCV axes: x right, y down, z forward
# ARKit's camera frame is x right, y up, z towards the viewer: the same camera, turned half a turn about x.
CV_TO_ARKIT = np.diag([1.0, -1.0, -1.0, 1.0])


# ------------------------------------------------------------------ 1. frame


def tcp_in_site(arm: kc.Arm, tcp_in_arkit_camera: np.ndarray) -> np.ndarray:
    """X = inv(T_site) @ T_tcp: the dataset's TCP frame seen from the arm's IK site. Fixed by the end effector.

    tcp_in_arkit_camera is the dataset's "tcp_pose_in_arkit_frame" (ARKit camera <- TCP), so the TCP is placed
    where the handheld gripper had it RELATIVE TO THE CAMERA: the wrist image and the pose stay consistent.
    For umi_phone_plate_20deg this comes out as a quarter turn about z plus 2.1 mm along the fingers.
    """
    q = kc.home_q(arm)
    arm.set_q(q)
    T_cam = arm_site_pose(arm, CAMERA_SITE)
    if T_cam is None:
        raise ValueError(f"the {arm.end_effector!r} end effector has no {CAMERA_SITE} site: load a phone end effector")
    X = np.linalg.inv(kc.fk_mujoco(arm, q)) @ T_cam @ CV_TO_ARKIT @ np.asarray(tcp_in_arkit_camera, dtype=float)
    U, _, Vt = np.linalg.svd(X[:3, :3])  # the calibration is written to 4 decimals: snap back to a rotation
    X[:3, :3] = U @ Vt
    return X


def tcp_poses(arm: kc.Arm, X: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Joint rows [N, >=n] -> the dataset-TCP pose each one puts the arm at, [N,4,4] in the arm base frame."""
    return np.stack([kc.fk(arm, np.asarray(q, dtype=float)[: arm.n]) for q in joints]) @ X


# ------------------------------------------------------------------ the table


class TableGuard:
    """How far the lowest point of the arm is above the table, for any joint pose.

    Every moving part from the upper arm out is checked: both long links, the wrist, the gripper body, the rack
    sliders, adapters and TPU fingers, the phone mount and the phone (the base and the first link never move in z).
    The lowest point of a solid in any orientation is a vertex of its convex hull, so each mesh is reduced to its
    hull once and a pose costs one forward kinematics plus a few hundred dot products.

    table_z: height of the table surface in the arm base frame, metres. The model's base sits on z = 0, so 0 is
    right when the arm stands on the table it works over. clearance: the smallest height any part may be COMMANDED
    to. It is the margin for everything this check cannot see: the real arm overshooting when a descent is stopped
    dead (1.5 mm in the sim at 3.5 cm/s), sag under gravity, a zero offset in a joint, a table that is not level,
    and anything held in the fingers. The geometry is the model's, not a measurement.
    """

    SKIP = ("world", "base", "link1")
    TOL = 2e-4  # m under its floor a part may read before the row is refused: the meshes are faceted, so a round
    # part turning in place wobbles by microns. The floors are fixed, so this is 0.2 mm in total, not per chunk.

    def __init__(self, arm: kc.Arm, table_z: float = 0.0, clearance: float = 0.010):
        import mujoco

        self.arm, self.table_z, self.clearance = arm, float(table_z), float(clearance)
        self.floor: Optional[np.ndarray] = None  # [parts] the lowest each part may be commanded to; only ever rises
        self.floor_meas: Optional[np.ndarray] = None  # the same for where the arm is measured (first_bad's q_meas)
        self._mj = mujoco
        m = arm.model
        self.parts = []  # (geom id, name, hull vertices [K,3] in the geom's frame)
        for g in range(m.ngeom):
            body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
            if body in self.SKIP or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = m.geom_dataid[g]
            v = np.asarray(m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]], dtype=float)
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or body
            self.parts.append((g, name.replace("_", " "), v[ConvexHull(v).vertices]))
        if not self.parts:
            raise ValueError("the arm model has no meshes to check against the table")
        # link2 turns about the shoulder, so its shoulder end stays 8 cm up and would always read as "the lowest part".
        self.link2 = [i for i, (_, name, _) in enumerate(self.parts) if name == "link2"]

    def heights(self, q: np.ndarray) -> np.ndarray:
        """Height above the table of each part's lowest point, metres, [parts], at joints q (n, or n+1 with the
        gripper opening 0..1 last: the fingers slide sideways, which matters once the gripper is tilted)."""
        arm, d = self.arm, self.arm.data
        q = np.asarray(q, dtype=float)
        saved = arm.opening
        if len(q) > arm.n:
            arm.set_opening(q[arm.n])
        d.qpos[:] = arm.full_q(q[: arm.n])
        arm.set_opening(saved)
        self._mj.mj_kinematics(arm.model, d)
        # World z of each hull vertex = (third row of the geom's rotation) . vertex + the geom's z. Written as a plain
        # multiply-and-sum, not "@": on Apple silicon numpy's matmul (Accelerate) raises divide-by-zero / overflow
        # warnings on arrays of this shape, and a safety check should not sit on a call that does that.
        z = [d.geom_xpos[g][2] + (v * d.geom_xmat[g].reshape(3, 3)[2]).sum(axis=1).min() for g, _, v in self.parts]
        h = np.array(z) - self.table_z
        if not np.all(np.isfinite(h)):
            raise FloatingPointError(f"table check: non-finite height at joints {np.round(q, 4).tolist()}")
        return h

    def lowest(self, q: np.ndarray) -> tuple:
        """(height above the table in metres, name) of the lowest part at joints q."""
        h = self.heights(q)
        i = int(np.argmin(h))
        return float(h[i]), self.parts[i][1]

    def first_bad(self, joints: np.ndarray, q_cmd: np.ndarray, q_meas: Optional[np.ndarray] = None) -> tuple:
        """(index of the first row that may not be commanded, the part, its height there), or (None, "", inf).

        q_meas: the joints the arm is MEASURED at right now. The real arm does not sit on its command: on the first
        hardware run the elbow rested 0.04 rad short of it and the fingers 19 mm lower. So each row is checked twice:
        as commanded, and with the arm's present error (q_meas - q_cmd) added, which is where the arm would be if it
        went on missing its command by as much as it does now. The second check has floors of its own, from the
        measured pose, by the same rule as below. Either check refuses the row. The error changes as the arm moves,
        so this narrows the gap between command and arm; the clearance still has to cover the rest.

        With tracking compensation (track_comp) the rows sent run ahead of the plan. ``joints`` and ``q_cmd`` are
        then the PLAN (where the arm is meant to be, now and at each row), not the pushed targets.

        q_cmd: the joints the arm is commanded to right now. Each part has a floor: the clearance, or, for a part
        that is already under the clearance (the arm was started there), where it is commanded now. A row is refused
        when it puts any part under its floor. Floors only ever rise, up to the clearance, as the arm moves out, so
        an arm inside the clearance can go up and never further in, and nothing can creep down a little per chunk.
        Judged part by part, so a part that sits low all the time (the upper arm's shoulder end is always 8 cm
        up) cannot hide another one that is coming down.
        """
        start = np.minimum(self.clearance, self.heights(q_cmd))
        self.floor = start if self.floor is None else np.maximum(self.floor, start)
        off = None
        if q_meas is not None:
            off = np.asarray(q_meas, dtype=float) - np.asarray(q_cmd, dtype=float)
            off[self.arm.n:] = 0.0  # the arm joints only: the fingers' own error is sideways
            start = np.minimum(self.clearance, self.heights(q_meas))
            self.floor_meas = start if self.floor_meas is None else np.maximum(self.floor_meas, start)
        for i, q in enumerate(joints):
            h = self.heights(q)
            bad = ~(h >= self.floor - self.TOL)  # written so that anything that is not a clear pass is refused
            if bad.any():
                j = int(np.argmin(np.where(bad, h, np.inf)))
                return i, self.parts[j][1], float(h[j])
            if off is not None:
                h = self.heights(np.asarray(q, dtype=float) + off)
                bad = ~(h >= self.floor_meas - self.TOL)
                if bad.any():
                    j = int(np.argmin(np.where(bad, h, np.inf)))
                    return i, self.parts[j][1] + " (as the arm really sits)", float(h[j])
        return None, "", float("inf")


# ------------------------------------------------------------------ smoothing and speed


def smooth_chunk(T_rel: np.ndarray, widths: np.ndarray, pinned_T: Optional[np.ndarray] = None,
                 pinned_w: Optional[np.ndarray] = None, window: int = 9) -> tuple:
    """A chunk with the row-to-row noise taken out: (relative poses [H,4,4], widths [H]).

    The policy's rows scatter around the path it means by 5 to 15 mm and a degree or two (measured on the tape-bowl
    checkpoint, the same at 10 and at 32 denoising steps). Left in, the arm is asked to zigzag: IK's jump guard and
    the bridge's speed limit both trip on it. Each row is replaced by a quadratic fitted over ``window`` rows around
    it (Savitzky-Golay), on position, on rotation (as a rotation vector from the pose at the observation) and on
    width. A quadratic follows a turn or a stop; it does not follow a wiggle that reverses every row.

    pinned_T, pinned_w: rows the arm is already committed to, as poses relative to the same observation. With a
    previous chunk playing these are its targets for the first d steps (real-time chunking froze them, and the
    bridge plays them whatever is sent), so they are put back exactly. With nothing playing, pass the one row
    "stay where you are" (the identity), so the path starts at the arm and not 6 mm away from it. The smoothed rows
    after the pinned ones are shifted, by an amount that fades over ``window`` rows, to join them without a step.
    """
    T_rel, widths = np.asarray(T_rel, dtype=float), np.asarray(widths, dtype=float)
    H = len(T_rel)
    n_pin = 0 if pinned_T is None else min(len(pinned_T), H)
    if window < 3 or H < 5:
        return T_rel.copy(), widths.copy()
    window = min(window | 1, H if H % 2 else H - 1)  # odd, and no longer than the chunk
    raw = np.concatenate([T_rel[:, :3, 3], Rotation.from_matrix(T_rel[:, :3, :3]).as_rotvec(), widths[:, None]], axis=1)
    if n_pin:
        pin = np.concatenate([pinned_T[:n_pin, :3, 3], Rotation.from_matrix(pinned_T[:n_pin, :3, :3]).as_rotvec(),
                              np.asarray(pinned_w, dtype=float)[:n_pin, None]], axis=1)
        raw[:n_pin] = pin  # smooth THROUGH the committed rows, so the rows after them continue their motion
    out = savgol_filter(raw, window, 2, axis=0, mode="interp")
    if n_pin:
        if n_pin < H:
            fade = np.clip(1.0 - np.arange(H - n_pin) / window, 0.0, 1.0)[:, None]
            out[n_pin:] += fade * (pin[-1] - out[n_pin - 1])
        out[:n_pin] = pin
    T = np.tile(np.eye(4), (H, 1, 1))
    T[:, :3, :3] = Rotation.from_rotvec(out[:, 3:6]).as_matrix()
    T[:, :3, 3] = out[:, :3]
    return T, out[:, 6]


def fit_to_speed(joints: np.ndarray, step_limit: np.ndarray, n: int) -> tuple:
    """Joint rows slowed down wherever they are too fast for the bridge: (rows [H, n+1], time of each old row).

    The bridge caps how far each joint may move per step. Sent a faster chunk, it clips each joint on its own, which
    bends the gripper's path. Here time is stretched instead: a segment between two rows that needs r times the
    allowed step (for its worst arm joint) is given r steps, and the rows are read off again one step apart. The
    gripper goes through the same points, later. Rows that no longer fit in the chunk are dropped; the next chunk
    plans them again from wherever the arm has got to. Segments that are slow enough keep their timing, so the rows
    a previous chunk committed to (already inside the limit) do not move.

    The gripper's own speed is left to the bridge: stretching the arm's motion to wait for the fingers would slow
    every grasp. Returns the new rows and t[i] = the step, counted from row 0, at which old row i is now reached.
    """
    joints = np.asarray(joints, dtype=float)
    H = len(joints)
    need = np.max(np.abs(np.diff(joints[:, :n], axis=0)) / np.asarray(step_limit, dtype=float)[:n], axis=1)
    t = np.concatenate([[0.0], np.cumsum(np.maximum(need, 1.0))])
    if t[-1] <= H - 1 + 1e-9:
        return joints.copy(), t
    k = np.arange(H, dtype=float)
    return np.stack([np.interp(k, t, joints[:, j]) for j in range(joints.shape[1])], axis=1), t


def track_comp(joints: np.ndarray, u0: np.ndarray, offset: np.ndarray, lead: np.ndarray, hz: float, n: int,
               travel: float = 0.01) -> tuple:
    """(rows to SEND, u): the plan with each arm joint's target pushed ahead in its direction of travel, so that
    the arm ends up on the rows planned.

    The bridge holds a joint with  torque = kp * (target - measured) + gravity feedforward.  Friction opposes the
    motion, so a joint follows its target friction / kp behind and stops that far short (0.02 rad at the YAM's
    elbow, about 1 cm at the fingers: high at the end of a descent, low at the end of a lift). So the target is
    pushed past the plan by ``offset`` (friction / kp, from bridge/gravity_check.py) on the side the joint is
    moving to, and STAYS pushed when the plan stops: the joint then comes to rest on the plan, and the push, being
    less than the friction, cannot move it further. Fading the push out as the joint slows would leave it short
    again. When the plan turns round, the push swings to the other side over ``travel`` rad of planned motion,
    which is what frees the joint from where it was resting.

        u[i] = clip(u[i-1] + (plan[i] - plan[i-1]) * offset / travel, -offset, +offset)      u[0] = u0
        sent[i] = plan[i] + u[i] + lead * v[i]                       v = the joint's planned speed, rad/s

    u0 is the push in force at this chunk's first row (the previous chunk's u at that step), so consecutive chunks
    agree. lead (s per joint) moves the target that much ahead in time, for the lag of a moving joint. The gripper
    is not touched. Everything that reasons about where the arm IS (the plan handed back to the policy, holds, the
    table check) keeps using the planned rows.
    """
    joints = np.asarray(joints, dtype=float)
    c = np.asarray(offset, dtype=float)[:n]
    u = np.zeros((len(joints), n))
    u[0] = np.clip(np.asarray(u0, dtype=float)[:n], -c, c)
    gain = c / float(travel)
    for i in range(1, len(joints)):
        u[i] = np.clip(u[i - 1] + (joints[i, :n] - joints[i - 1, :n]) * gain, -c, c)
    out = joints.copy()
    out[:, :n] += u
    if len(joints) >= 2:
        out[:, :n] += np.asarray(lead, dtype=float)[:n] * np.gradient(joints[:, :n], axis=0) * float(hz)
    return out, u


def load_track_comp(path: str, scale: float, n: int) -> np.ndarray:
    """Per-joint friction / kp (rad) from a bridge/gravity_check.py result file, times ``scale``."""
    z = np.load(path)
    fr = np.median(np.abs(z["friction"][-1]), axis=0)[:n]  # the last pass, median over its poses, N m
    return float(scale) * fr / np.asarray(z["kp"], float)[:n]


# ------------------------------------------------------------------ 2. width


@dataclass
class WidthMap:
    """Dataset width <-> true finger gap <-> gripper command.

    dataset width: iPhUMI's "opening from fully closed", metres, measured from the finger tags (not the true gap).
    true gap: metres between the finger faces. gripper command: 0 closed .. 1 open (the bridge's 7th number).
    width = offset + scale * gap. The defaults are estimates and must be measured (see main's arguments).
    """

    scale: float  # dataset width per metre of true gap
    offset: float  # dataset width at zero true gap
    gap_range: tuple  # (gap at command 0, gap at command 1), from the arm model

    def gap(self, width):
        return (np.asarray(width, dtype=float) - self.offset) / self.scale

    def command(self, width):
        return dc.opening_for_width(self.gap(width), self.gap_range)

    def width(self, command):
        closed, opened = self.gap_range
        return self.offset + self.scale * (closed + np.asarray(command, dtype=float) * (opened - closed))


# ------------------------------------------------------------------ 3. time


@dataclass
class Plan:
    """The chunk the bridge is playing: row i is the target for bridge step start + i."""

    start: int
    joints: np.ndarray  # [H, n+1] as submitted
    tcp: np.ndarray  # [H,4,4] dataset-TCP pose of each row (FK of the joints, so held rows are what the arm does)
    widths: np.ndarray  # [H] dataset width of each row's gripper command
    tau: Optional[np.ndarray] = None  # [H] the policy's clock at sent row i, from row 0 (i if nothing was slowed)
    p0: float = 0.0  # the policy's clock (its own 50 ms steps played since the rollout began) at this chunk's row 0
    push: Optional[np.ndarray] = None  # [H, n] track_comp's u per row (None: no tracking compensation)
    sent: Optional[np.ndarray] = None  # [H, n+1] the rows as sent, when they differ from ``joints``

    def at(self, step: int, what: str) -> Optional[np.ndarray]:
        """``push`` or (sent - joints) at a bridge step, held at the chunk's ends; None without compensation."""
        if self.push is None or self.sent is None:
            return None
        i = int(np.clip(step - self.start, 0, len(self.joints) - 1))
        return self.push[i] if what == "push" else (self.sent[i] - self.joints[i])

    def progress(self, step: int) -> float:
        """The policy's clock at a bridge step: how many of its own steps the arm has played by then. A chunk slowed
        to fit the speed limit, or holding at a limit, advances it by less than one per bridge step."""
        tau = np.arange(len(self.joints), dtype=float) if self.tau is None else self.tau
        return self.p0 + float(np.interp(step - self.start, np.arange(len(tau)), tau))

    def leftover(self, k0: int):
        """Everything not yet executed at step k0: the targets for steps k0, k0+1, ... (None if under 2 are left)."""
        i = k0 - self.start
        if i < 0 or len(self.joints) - i < 2:
            return None, None
        return self.tcp[i:], self.widths[i:]

    def row(self, step: int) -> Optional[np.ndarray]:
        i = step - self.start
        return self.joints[i] if 0 <= i < len(self.joints) else None


def observe(bridge: YamBridge, armed: bool):
    """(k0, q_now, q_prev, q_cmd): the bridge step, the MEASURED joints at that step and one step (50 ms) before,
    and the joints the bridge is COMMANDING at that step (its target: where a hold must stay)."""
    if armed:
        log = bridge.log(2)  # one row per step, written at the start of the step
        if len(log["step"]) >= 2:
            return (int(log["step"][-1]), np.asarray(log["measured"][-1], float), np.asarray(log["measured"][-2], float),
                    np.asarray(log["target"][-1], float))
    st = bridge.state()  # not armed (the log is empty) or just armed: the arm is holding still
    q = np.asarray(st["joint_pos"], dtype=float)
    return int(st["step"]), q, q.copy(), np.asarray(st["target"], dtype=float)


def hold_from(joints: np.ndarray, i: int, q_cmd: np.ndarray) -> np.ndarray:
    """Rows i.. replaced by row i-1: the chunk stops there and holds. If i is 0, by q_cmd, the joints the arm is
    commanded to now, NOT the measured ones: the real arm hangs a little under its target, and holding where it
    hangs would lower the target by that much on every chunk."""
    out = joints.copy()
    out[i:] = joints[i - 1] if i > 0 else q_cmd
    return out


class StepBridge:
    """--step-mode: the bridge as the loop sees it, on a POLICY-STEP clock that only moves while a batch you asked for
    plays. A policy step is one action played (1/20 s at full speed); every step number the loop sees (state, log,
    submit_chunk) is a policy step, so plan progress, the speed stretch, --duration and "the chunk ran out" all count
    policy steps and never paused time.

    This object owns the whole plan, row by policy step. A batch of N submits to the bridge only the rows for the
    next N steps (the target the arm holds now first, then one row per bridge step), so the bridge plays them with its
    usual interpolation, speed limit and velocity feedforward, and then holds the last one. While paused, every call
    the loop makes (it polls state() every 5 ms) is a state() call to the bridge, which keeps its client watchdog fed.

    Timing as at full speed: the loop observes at the step a normal run would, the moment that step begins, and
    infers at once. A chunk takes over at the step it would have reached at full speed: the observation's step plus
    the bridge steps that went by from the start of that step to the chunk being submitted, plus one, which is how the
    bridge counts ``delay``. The bridge's steps start on a fixed clock (step b at t0 + b / hz), so that count does not
    need the arm to be moving. Until then the old chunk's rows play as you step; a chunk that lands later than where
    you paused waits there for you.
    """

    def __init__(self, bridge: YamBridge, info: dict, describe=None, out=print, lines=None):
        self.b, self.hz = bridge, float(info["hz"])
        self.dt, self.max_jump, self.gi = 1.0 / self.hz, float(info["max_jump"]), int(info["gripper_index"])
        self.describe = describe or (lambda p, q_meas, q_cmd: "")
        self.out = (lambda text: print(text, flush=True)) if out is print else out  # shown at once, even into a pipe
        st = bridge.state()
        self.t0 = time.monotonic() - float(st["time"])  # bridge step b starts at t0 + b * dt
        self.hold0 = np.asarray(st["target"], dtype=float)  # what the arm holds before the first chunk
        self.P = 0  # the policy step the arm is at while paused
        self.map = {0: int(st["step"])}  # policy step -> the bridge step it began at
        self.batch = None  # {"p0", "b0", "n" (math.inf: continuing at full speed), "t"}
        self.continuous = False
        self.plans = []  # accepted chunks, oldest first: {"start", "rows", "land", "id"}
        self.batches = []  # (policy step at its start, N, wall time) for the log
        self.last_n = 1
        self.obs = (0, int(st["step"]))  # (policy step, bridge step) of the last observation
        self.chunk_id, self.next_obs = 0, None
        self.races = 0  # chunks the bridge took over one step later than counted (the step ticked mid-submit)
        self.on_batch = None  # called after every batch (the console's view is brought up to date)
        self._ended = False
        self._lines = queue.Queue()
        self._quit = threading.Event()  # q, or the end of input: honoured at once, even mid-batch
        self._prompted = False
        if lines is None:
            threading.Thread(target=self._read, args=(sys.stdin,), name="step-input", daemon=True).start()
        else:  # tests: an iterable of lines
            threading.Thread(target=self._read, args=(lines,), name="step-input", daemon=True).start()

    # ---- input

    def _read(self, stream) -> None:
        for line in stream:
            if line.strip().lower() == "q":
                break
            self._lines.put(line.strip())
        self._quit.set()  # q or the end of input: stop as Ctrl-C does

    def _prompt(self) -> None:
        if not self._prompted:
            self.out(f"  [step {self.P}] N + Enter plays N actions, Enter plays {self.last_n} again, c continues at "
                     "full speed, q stops")
            self._prompted = True

    def _command(self, b_now: int) -> None:
        while not self._lines.empty() and self.batch is None:
            cmd = self._lines.get().lower()
            if cmd == "c":
                self.continuous = True
                self._start(b_now, math.inf)
            elif cmd == "" or cmd.isdigit() and int(cmd) > 0:
                self.last_n = int(cmd) if cmd else self.last_n
                self._start(b_now, self.last_n)
            else:
                self.out(f"  '{cmd}'? a positive number, Enter, c or q")

    # ---- the plan

    def target(self, p: int) -> np.ndarray:
        """The target at the start of policy step p: the newest chunk that has landed by p, its row for p (held at
        its last row once it runs out)."""
        q = self.hold0
        for c in self.plans:
            if c["land"] <= p:
                q = c["rows"][int(np.clip(p - c["start"], 0, len(c["rows"]) - 1))]
        return q

    def _rows(self, p0: int, n) -> np.ndarray:
        end = max([c["start"] + len(c["rows"]) - 1 for c in self.plans] + [p0])
        last = p0 + int(min(n, max(end - p0, 1)))
        return np.array([self.target(p) for p in range(p0, last + 1)])

    def _start(self, b_now: int, n) -> None:
        b0 = b_now + 1
        res = self.b.submit_chunk(b0, self._rows(self.P, n))
        if not res["accepted"]:
            raise RuntimeError(f"the bridge refused the batch: {res}")
        self.batch = {"p0": self.P, "b0": b0, "n": n, "t": time.monotonic()}
        self.batches.append((self.P, -1 if n == math.inf else int(n), time.time()))
        self._prompted = False

    def _resubmit(self) -> int:
        """The batch playing now, again from its first row, with the new chunk in it: the bridge drops the rows
        already played. Returns the policy step the bridge's reply says the change took effect at."""
        bt = self.batch
        res = self.b.submit_chunk(bt["b0"], self._rows(bt["p0"], bt["n"]))
        if not res["accepted"]:
            if res.get("reason") == "stale":  # the batch played out during the submit: the next batch has it
                return -1
            raise RuntimeError(f"the bridge refused the batch with the new chunk in it: {res}")
        return bt["p0"] + int(res["step"]) + 1 - bt["b0"]

    def _advance(self, b_now: int) -> int:
        """The policy step now, given the bridge's step. Ends a batch that has played out."""
        bt = self.batch
        if bt is None:
            return self.P
        j = int(min(max(b_now - bt["b0"], 0), bt["n"]))
        for i in range(j + 1):
            self.map.setdefault(bt["p0"] + i, bt["b0"] + i)
        if j >= bt["n"]:
            self.P, self.batch = bt["p0"] + int(bt["n"]), None
            self._ended = True  # reported at the next state(), once the loop has booked any chunk it is submitting
            return self.P
        return bt["p0"] + j

    def _status(self) -> None:
        p = self.P
        cur = next((c for c in reversed(self.plans) if c["land"] <= p), None)
        row = f"chunk #{cur['id']} row {p - cur['start']}" if cur else "no chunk yet"
        if self.next_obs is None:
            left = ""
        elif self.next_obs > p:
            left = f"{self.next_obs - p} rows to the next observation (step {self.next_obs})"
        else:
            left = f"observed at step {self.next_obs}"
        wait = [c for c in self.plans if c["land"] > p]
        inf = f"chunk #{wait[-1]['id']} waits to land at step {wait[-1]['land']}" if wait else "no chunk waiting"
        q_cmd = self.target(p)
        self.out(f"  step {p} | {row} | {left} | {inf} | gripper {q_cmd[self.gi]:.2f} | "
                 + self.describe(p, self.measured_at(p), q_cmd))

    # ---- what the loop calls (YamBridge's interface, in policy steps)

    def info(self):
        return self.b.info()

    def arm(self):
        return self.b.arm()

    def disarm(self):
        return self.b.disarm()

    def stats(self, reset=False):
        return self.b.stats(reset)

    def close(self):
        self.b.close()

    def state(self) -> dict:
        if self._quit.is_set():
            raise KeyboardInterrupt
        st = dict(self.b.state())
        p = self._advance(int(st["step"]))
        if self._ended:
            self._ended = False
            self._status()
            if self.on_batch is not None:
                self.on_batch()
        if self.batch is None and st["armed"] and self.plans:  # nothing plays before the first chunk is in
            self._command(int(st["step"]))
            p = self._advance(int(st["step"]))
            if self.batch is None:
                self._prompt()
        st["bridge_step"], st["step"] = int(st["step"]), p
        return st

    def log(self, last_n=0):
        """last_n = 0: the bridge's own log (bridge steps). Otherwise the last two POLICY steps, for observe():
        the joints measured when each began, and the target commanded then."""
        if not last_n:
            return self.b.log()
        st = self.state()
        p = st["step"]
        if not self.plans and self.batch is None:  # before the first chunk the arm is at rest and the clock is the
            self.map[p] = int(st.get("bridge_step", 0)) or self._bridge_step()  # bridge's: observe now, as a run does
        b_p = self.map[p]
        b_q = self.map.get(p - 1, b_p)
        lg = self.b.log(int(min(max(self._bridge_step() - min(b_p, b_q) + 3, 3), 2000)))
        rows = {int(s): i for i, s in enumerate(lg["step"])}
        i_p = rows.get(b_p, len(lg["step"]) - 1)
        i_q = rows.get(b_q, max(i_p - 1, 0))
        self.obs = (p, b_p)
        return {"step": np.array([p - 1, p]), "measured": np.array([lg["measured"][i_q], lg["measured"][i_p]]),
                "target": np.array([lg["target"][i_q], lg["target"][i_p]])}

    def fresh_start(self) -> int:
        """Where a first chunk starts, as at full speed: the step after the one the bridge has reached when it is
        submitted, counted from the observation."""
        p, b = self.obs
        return p + int(math.floor((time.monotonic() - (self.t0 + b * self.dt)) / self.dt)) + 1

    def submit_chunk(self, start_step, actions):
        rows = np.asarray(actions, dtype=float)
        start = int(start_step)
        st = self.b.state()
        self._advance(int(st["step"]))  # a batch that has played out by now is over: the arm is holding
        p_obs, b_obs = self.obs
        land = p_obs + int(math.floor((time.monotonic() - (self.t0 + b_obs * self.dt)) / self.dt)) + 1
        land = max(land, start)
        delay = land - start
        if not st["armed"]:
            return {"accepted": False, "reason": "not_armed", "step": land - 1}
        if delay >= len(rows):
            return {"accepted": False, "reason": "stale", "step": land - 1, "delay": delay}
        jump = np.abs(rows[delay] - self.target(land - 1))
        jump[self.gi] = 0.0
        if jump.max() > self.max_jump:
            return {"accepted": False, "reason": "jump", "step": land - 1, "joint": int(jump.argmax()),
                    "rad": float(jump.max())}
        c = {"start": start, "rows": rows, "land": land, "id": self.chunk_id + 1}
        self.plans.append(c)
        bt = self.batch
        if bt is not None and land > bt["p0"] + bt["n"]:
            pass  # lands after this batch ends: the next batch has it
        elif bt is not None:  # lands inside the batch playing now: put it into what the bridge has, now
            took = self._resubmit()
            if took > land:  # the bridge's step ticked between the count and the submit
                self.races += 1
                c["land"] = land = max(took, land)
                delay = land - start
        elif len(self.plans) == 1 and land > self.P:
            # The first chunk: the arm held still while it was inferred, as it would at full speed. Those held steps
            # pass at once (nothing moves), and the run waits for you before row 0.
            b_now = int(self.b.state()["step"])
            for p in range(self.P, land + 1):
                self.map.setdefault(p, b_now)
            self.P = land
        return {"accepted": True, "step": land - 1, "delay": delay}

    def after_chunk(self, chunk_id: int, next_obs: int) -> None:
        self.chunk_id, self.next_obs = chunk_id, next_obs

    def _bridge_step(self) -> int:
        return int(math.floor((time.monotonic() - self.t0) / self.dt))

    def now(self) -> int:
        """The policy step now, from the clock alone (no call to the bridge): for the video's labels."""
        bt = self.batch
        if bt is None:
            return self.P
        return bt["p0"] + int(min(max(self._bridge_step() - bt["b0"], 0), bt["n"]))

    def measured_at(self, p: int) -> Optional[np.ndarray]:
        b = self.map.get(p)
        if b is None:
            return None
        lg = self.b.log(int(min(max(self._bridge_step() - b + 3, 3), 2000)))
        rows = {int(s): i for i, s in enumerate(lg["step"])}
        return np.asarray(lg["measured"][rows[b]], dtype=float) if b in rows else None

    def policy_log(self, log: Optional[dict] = None) -> dict:
        """The bridge's log by policy step: for each step that was played, its bridge step, and what the bridge
        measured and was asked for (desired) when it began."""
        log = self.b.log() if log is None else log
        rows = {int(s): i for i, s in enumerate(log["step"])}
        ps = [p for p in sorted(self.map) if self.map[p] in rows]
        idx = [rows[self.map[p]] for p in ps]
        return {"policy_step": np.array(ps, dtype=int), "bridge_step": np.array([self.map[p] for p in ps], dtype=int),
                "measured": np.asarray(log["measured"])[idx], "desired": np.asarray(log["desired"])[idx]}


DISARMED_BY_OTHER = ("Something other than this script disarmed it. If the console is open, look at its Terminal tab: "
                     "the console disarms an armed bridge after 5 minutes without input in the console. Press Arm in "
                     "the console (or move a joint slider there), then run this again within 5 minutes.")


def move_to(bridge: YamBridge, q_goal: np.ndarray, hz: float, speed: float = 0.4,
            table: Optional[TableGuard] = None, gripper: Optional[float] = None) -> None:
    """Ramp the arm joints to q_goal in joint space (minimum jerk, peak speed rad/s) and wait. The gripper stays
    where it is unless gripper (its command, 0 closed .. 1 open) is given. q_goal may be empty: gripper only.

    For starting every rollout from the pose the demonstrations start from. The bridge must be armed.
    Refused (nothing is sent) if any point of the ramp would break the table limit.
    """
    st = bridge.state()
    q0 = np.asarray(st["target"], dtype=float)
    delta = np.zeros_like(q0)
    delta[: len(q_goal)] = np.asarray(q_goal, dtype=float) - q0[: len(q_goal)]
    steps = max(2, math.ceil(1.875 * np.abs(delta).max() / speed * hz))  # minimum jerk peaks at 1.875 x its mean speed
    if gripper is not None:
        delta[-1] = float(np.clip(gripper, 0.0, 1.0)) - q0[-1]
        steps = max(steps, math.ceil(1.875 * abs(delta[-1]) / 1.0 * hz))  # the gripper at 1 full range per second
    tau = np.arange(1, steps + 1) / steps
    rows = q0 + (10 * tau**3 - 15 * tau**4 + 6 * tau**5)[:, None] * delta
    if table is not None:
        i, part, h = table.first_bad(rows, q0, np.asarray(st["joint_pos"], dtype=float))
        if i is not None:
            raise RuntimeError(f"the move to the start pose would bring the {part} to {h * 1000:+.1f} mm from "
                               f"the table (limit {table.clearance * 1000:.0f} mm): not sent")
    res = bridge.submit_chunk(st["step"] + 1, rows)
    if not res["accepted"]:
        raise RuntimeError(f"the move to the start pose was rejected: {res}")
    while True:  # a little extra for the arm to settle
        now = bridge.state()
        if not now["armed"]:
            raise RuntimeError("the bridge was disarmed during the move to the start pose. " + DISARMED_BY_OTHER)
        if now["step"] >= st["step"] + steps + 10:
            break
        time.sleep(0.02)


# ------------------------------------------------------------------ the policy


def load_policy_client(path: Path):
    """PolicyClient from training/scripts/06_deploy_client.py (a file name that cannot be imported by name)."""
    spec = importlib.util.spec_from_file_location("iphumi_deploy_client", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.PolicyClient


class ScriptedClient:
    """Stands in for PolicyClient with no model: slides the TCP out and back along one of ITS OWN axes.

    The first thing to run on a new setup. If "z" does not move the gripper straight out along the fingers, "x"
    to the right in the wrist image and "y" down in it, the frame mapping (X) is wrong and no policy will work.
    The path is fixed in the base frame from the first observation, so consecutive chunks agree exactly.
    """

    def __init__(self, axis="z", amplitude=0.05, period=6.0, latency=0.3, fps=20, horizon=32, execution_horizon=16):
        self.e = np.eye(3)["xyz".index(axis)]
        self.amplitude, self.period, self.latency = amplitude, period, latency
        self.dt, self.horizon, self.execution_horizon = 1.0 / fps, horizon, execution_horizon
        self.tick = 0  # the rollout loop sets this to the observation's bridge step
        self._T0 = self._k0 = self._w0 = None

    def started(self, step: int) -> None:
        """The loop's note that the first chunk starts playing at this bridge step: the path's clock starts there."""
        self._k0 = step

    def delay_steps(self, inference_seconds: float) -> int:
        return math.ceil(inference_seconds / self.dt)

    def offset(self, steps) -> np.ndarray:
        """Distance along the axis (m) at each tick counted from the first observation: 0 -> amplitude -> 0."""
        t = np.clip(np.asarray(steps, dtype=float) * self.dt, 0.0, self.period)
        return self.amplitude * np.sin(np.pi * t / self.period) ** 2

    def infer(self, rgb, T_now, T_prev, width, leftover_poses=None, leftover_widths=None, inference_delay=0):
        if self._T0 is None:
            self._T0, self._k0, self._w0 = np.asarray(T_now, dtype=float).copy(), self.tick, float(width)
        time.sleep(self.latency)
        s = self.offset(self.tick - self._k0 + np.arange(self.horizon))
        step = np.tile(np.eye(4), (self.horizon, 1, 1))
        step[:, :3, 3] = s[:, None] * self.e
        return self._T0 @ step, np.full(self.horizon, self._w0)


# ------------------------------------------------------------------ the camera


class SyntheticCamera:
    """A grey 4:3 test card, for the sim and for --policy scripted."""

    def read(self):
        return True, np.full((1440, 1920, 3), 96, np.uint8)

    def release(self):
        pass


class SyntheticDepth:
    """A flat wall ``metres`` in front of the camera, at the app's depth size (320 x 240), for a depth policy in the sim."""

    def __init__(self, metres: float = 0.6):
        self.metres = float(metres)

    def read(self):
        return True, np.full((240, 320), self.metres, np.float32)

    def age(self) -> float:
        return 0.0

    def release(self):
        pass


class ShutdownGuard:
    """Ctrl-C held off while a run that is ending saves its files. The first Ctrl-C ends the run (KeyboardInterrupt in
    the loop); a second one during the old shutdown landed in the middle of the saving and left a video that would not
    open and no log. enter(): from here on Ctrl-C prints one line and nothing else. leave(): Ctrl-C as before.
    Does nothing off the main thread (only it may set signal handlers)."""

    def __init__(self):
        self.on, self.old, self.presses = False, None, 0

    def _later(self, signum, frame):
        self.presses += 1
        print("  (still saving the log and the video: a moment)", flush=True)

    def enter(self) -> None:
        if self.on or threading.current_thread() is not threading.main_thread():
            return
        try:
            self.old = signal.signal(signal.SIGINT, self._later)
            self.on = True
        except (ValueError, OSError):
            pass

    def leave(self) -> None:
        if self.on:
            signal.signal(signal.SIGINT, self.old if self.old is not None else signal.default_int_handler)
            self.on = False


class CameraPreview:
    """The console's live camera view while this script holds the camera.

    With no policy running, bridge/camera_stream.py feeds the console's camera panel (its Start camera button): the
    camera named "iphone", 480 px wide, 15 frames a second, each tagged with the bridge's step. The iPhUMI app sends
    its stream to one program at a time, so that feed cannot run next to this script. This thread sends the very
    same frames instead, read from the camera the policy is looking at, so the panel shows the same view at the same
    rate during a rollout. Only for a camera whose read() a second thread may call (``shared``).

    record: a video file to write the same frames to, as the camera gave them, with a strip of text under the
    picture (the bridge step and ``note``, which the loop sets). ``steps`` has the bridge step of every frame
    written, so a frame can be matched to the bridge's log. tel may be None: record only.
    """

    def __init__(self, cam, tel, encode, hz: float, fps: float = 15.0, name: str = "iphone", width: int = 480,
                 record: str = "", clock=None):
        self.cam, self.tel, self.encode, self.hz = cam, tel, encode, float(hz)
        self.clock = clock  # step mode: the policy step now (paused time must not advance the labels)
        self.fps, self.name, self.width = float(fps), name, int(width)
        self.sent = 0
        self.record, self.note, self.steps, self._writer = record, "", [], None
        self._k, self._t = 0, time.monotonic()  # the last bridge step the loop saw, and when
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera-preview", daemon=True)
        self._thread.start()

    def step(self, k: int) -> None:
        """The loop's newest bridge step: frames are tagged with it, counted on from the time it was read."""
        self._k, self._t = int(k), time.monotonic()

    def _run(self) -> None:
        nxt = time.monotonic()
        while not self._stop.is_set():
            ok, bgr = self.cam.read()
            if ok and bgr is not None:
                now = time.monotonic()
                if self.clock is not None:
                    k = self.clock()
                else:
                    k = self._k + int((now - self._t) * self.hz) if self._k else 0
                if self.tel is not None:
                    self.tel.frame(self.name, k, self.encode(bgr[:, :, ::-1], max_width=self.width), t_capture=now)
                    self.sent += 1
                if self.record:
                    self._write(bgr, k)
            nxt = max(nxt + 1.0 / self.fps, time.monotonic() - 0.5 / self.fps)  # keep the average rate
            self._stop.wait(max(0.0, nxt - time.monotonic()))

    def _write(self, bgr: np.ndarray, k: int) -> None:
        import cv2

        h, w = bgr.shape[:2]
        if self._stop.is_set():  # stop() is closing the file: a late frame must not open (and so empty) it again
            return
        if self._writer is None:
            self._size = (w, h)
            self._writer = cv2.VideoWriter(self.record, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h + 24))
            if not self._writer.isOpened():
                print(f"  could not open {self.record} for writing: no video is recorded")
                self.record, self._writer = "", None
                return
        if (w, h) != self._size:
            bgr = cv2.resize(bgr, self._size)
        strip = np.zeros((24, self._size[0], 3), np.uint8)
        cv2.putText(strip, f"step {k}  {self.note}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1,
                    cv2.LINE_AA)
        self._writer.write(np.vstack([bgr, strip]))
        self.steps.append(k)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        if self._writer is not None:
            self._writer.release()
            self._writer = None


def other_phone_readers() -> list:
    """Process ids of a console camera feed reading the iPhUMI app (bridge/camera_stream.py --camera iphumi)."""
    import subprocess

    try:
        out = subprocess.run(["pgrep", "-f", "camera_stream.py .*--camera iphumi"], capture_output=True, text=True,
                             timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [int(x) for x in out.split() if x.isdigit()]


class EpisodeCamera:
    """A recorded demonstration's wrist frames in place of the camera: the policy sees what it was trained on.

    Frame i is shown from i * 50 ms after start(), or, once seek() has been called, when the arm has played i of the
    policy's own steps: an arm slowed to the bridge's speed limit then sees the frame for where it has got to, not
    the frame for the time on the clock (the scene is still, so the picture depends on the pose, not the time).
    The images do not react to what the arm does, so this is an open-loop test: it is exact for the first chunk
    (same image, arm at rest, as at the start of the demonstration) and stays meaningful only while the arm follows
    the demonstration. compare() measures how far a chunk is from what the demonstrator did next. Needs LeRobot and
    iphumi_vla (the environment the policy runs in).
    """

    def __init__(self, root: str, episode: int):
        from iphumi_vla.geometry import pose9_to_mat  # the dataset's own pose layout (6D rotation = ROWS)
        from lerobot.datasets import LeRobotDataset

        ds = LeRobotDataset(Path(root).name, root=root, episodes=[episode], depth_output_unit="m")
        rows = [ds[i] for i in range(len(ds))]
        key = next(k for k in rows[0] if k.startswith("observation.images"))
        self.rgb = [(r[key].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8) for r in rows]
        # The recorded depth (metres) and its intrinsics at the depth size: the recording's own when the dataset
        # names each episode's recording (meta/iphumi.json demo_by_episode), else the dataset's median.
        dkey = next((k for k in rows[0] if k.startswith("observation.depth")), None)
        self.depth = [r[dkey].numpy()[0].astype(np.float32) for r in rows] if dkey else None
        self.K = None
        meta = Path(root) / "meta" / "iphumi.json"
        if meta.is_file():
            side = json.loads(meta.read_text())
            K = side["K_depth"]
            if "demo_by_episode" in side and episode < len(side["demo_by_episode"]):
                K = side["K_depth_by_demo"][side["demo_by_episode"][episode]]
            self.K = np.array([K[0][0], K[1][1], K[0][2], K[1][2]], dtype=np.float32)
        action = np.stack([r["action"].numpy() for r in rows]).astype(float)  # absolute TCP pose + width per tick
        self.T, self.width = pose9_to_mat(action[:, :9]), action[:, 9]
        self.episode, self.t0, self.last, self.at = episode, None, 0, None

    def start(self) -> None:
        self.t0 = time.monotonic()

    def seek(self, steps: float) -> None:
        """Show the frame for this many of the policy's own steps played, from now on (not the wall clock)."""
        self.at = float(steps)

    def ended(self) -> bool:
        return self.last >= len(self.rgb) - 1

    def read(self):
        if self.at is not None:
            i = int(round(self.at))
        else:
            i = 0 if self.t0 is None else int((time.monotonic() - self.t0) * 20)
        self.last = max(0, min(i, len(self.rgb) - 1))
        return True, self.rgb[self.last][:, :, ::-1]

    def release(self):
        pass

    def read_depth(self):
        """The recorded depth map for the frame last shown by read(): (ok, metres)."""
        if self.depth is None:
            return False, None
        return True, self.depth[self.last]

    def compare(self, T_rel: np.ndarray, at=(8, 16, 31)) -> Optional[dict]:
        """A chunk (relative poses, row 0 = now) against the demonstration from the frame last shown:
        position error in cm at each row in ``at``, and how far the demonstrator moved by then ("still")."""
        i = self.last
        at = tuple(min(k, len(T_rel) - 1) for k in at)  # the Diffusion Policy's chunks have 31 rows, Evo-1's 32
        if i + max(at) >= len(self.T):
            return None  # the demonstration ends inside this chunk
        demo = np.linalg.inv(self.T[i]) @ self.T[i : i + len(T_rel)]
        return {"frame": i, "err_cm": [float(np.linalg.norm(T_rel[k, :3, 3] - demo[k, :3, 3]) * 100) for k in at],
                "still_cm": [float(np.linalg.norm(demo[k, :3, 3]) * 100) for k in at]}


def open_camera(kind: str, root: str = "", episode: int = 0):
    """An object whose read() returns (ok, BGR uint8) with the newest frame. The dataset's frames are 4:3."""
    if kind == "synthetic":
        return SyntheticCamera()
    if kind == "episode":
        return EpisodeCamera(root, episode)
    if kind == "iphumi":
        pids = other_phone_readers()
        if pids:
            sys.exit(f"The console's camera feed is reading the phone (bridge/camera_stream.py, pid "
                     f"{', '.join(map(str, pids))}). Stop it first (console, Teleop tab, Stop camera): the phone sends "
                     "to one program at a time. This script shows the same view in the console while it runs.")
        return IphumiUsbCamera()
    from phone_camera import PhoneCamera, find_phone  # needs Terminal.app's camera access

    return PhoneCamera(find_phone("iPhone"), 1920, 1440, 30)


# ------------------------------------------------------------------ the loop


def main():
    guard = ShutdownGuard()
    try:
        _run(guard)
    finally:
        guard.leave()


def _run(guard: ShutdownGuard):
    opened = []  # policy server connections of this run: closed however it ends (eval_assist runs many in one process)
    try:
        _rollout(guard, opened)
    finally:
        for c in opened:
            c.close()


def _rollout(guard: ShutdownGuard, opened: list):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--end-effector", default="umi_phone_plate_20deg")
    p.add_argument("--policy", default="iphumi", choices=["iphumi", "scripted"])
    p.add_argument("--checkpoint", default="", help=".../pretrained_model, for --policy iphumi")
    p.add_argument("--task", default="put the tape in the bowl")
    p.add_argument("--phone", default="", help="free text saved in the log: which phone, how it is mounted, ...")
    p.add_argument("--device", default="mps")
    p.add_argument("--denoise-steps", type=int, default=10)
    p.add_argument("--execution-horizon", type=int, default=16, help="RTC: the old chunk guides the new one up to this row")
    p.add_argument("--no-rtc", action="store_true")
    p.add_argument("--deploy-client", default=str(IPHUMI / "scripts" / "06_deploy_client.py"))
    p.add_argument("--policy-server", nargs="?", const="default", default="",
                   help="use the model a bridge/policy_server.py keeps loaded, at this socket (no value: its default "
                        "one) instead of loading it here. The model flags above are checked against the server's")
    p.add_argument("--policy-server-timeout", type=float, default=10.0,
                   help="s to wait for a plan from --policy-server before the run stops on an error")
    p.add_argument("--iphumi-meta", default=str(IPHUMI / "data/lerobot/tape-bowl-v2/meta/iphumi.json"),
                   help="the dataset's meta/iphumi.json: its tcp_pose_in_arkit_frame defines the TCP")
    p.add_argument("--camera", default="iphone", choices=["iphone", "iphumi", "synthetic", "episode"],
                   help="iphone: the phone as a Continuity Camera (needs the Mac's Apple account on it). iphumi: the "
                        "iPhUMI app's Deployment screen over USB (any account). synthetic: a grey card. episode: a "
                        "recorded demonstration's frames (--episode-root, --episode), no camera")
    p.add_argument("--episode-root", default=str(IPHUMI / "data/lerobot/tape-bowl-v2"), help="LeRobot dataset folder")
    p.add_argument("--episode", type=int, default=105, help="episode whose frames --camera episode shows")
    p.add_argument("--depth-intrinsics", default="",
                   help="depth policy: fx,fy,cx,cy of the depth map at the policy's depth size (256 x 192). The app does "
                        "not send them; default: the checkpoint's (the training data's median), or --camera episode's "
                        "own recording")
    p.add_argument("--synthetic-depth", type=float, default=0.6, help="m: the flat wall --camera synthetic shows a depth policy")
    p.add_argument("--save-first-frame", default="", help="write the first camera frame here, to compare with a dataset frame")
    p.add_argument("--record", default="iphumi_rollout.mp4",
                   help="video of what the camera saw during the rollout (15 frames a second, the bridge step and the "
                        "gripper under each picture; --camera iphumi only). '' for none")
    p.add_argument("--replan-steps", type=int, default=8, help="rows of each chunk to play before looking again")
    p.add_argument("--replan-on", default="progress", choices=["progress", "clock"],
                   help="progress: look again when the arm has played --replan-steps rows of the policy's own chunk, "
                        "however long the speed limit made that take. clock: after --replan-steps bridge steps")
    p.add_argument("--smooth-rows", type=int, default=9,
                   help="rows each action is smoothed over (9 = 0.45 s), to take the row-to-row noise out of a chunk; 0: off")
    p.add_argument("--track-comp", default="",
                   help="a bridge/gravity_check.py result file (gravity_check.npz): push each joint's target ahead in "
                        "its direction of travel by the friction measured there, so the arm lands on its plan "
                        "instead of stopping short. Off when empty")
    p.add_argument("--track-scale", type=float, default=0.8, help="share of the measured friction to compensate")
    p.add_argument("--track-lead", default="0,0.03,0.015,0.015,0,0",
                   help="seconds each arm joint's target is moved ahead in time, with --track-comp (0,0,0,0,0,0 for none)")
    p.add_argument("--speed-margin", type=float, default=0.95,
                   help="chunks are slowed (time stretched, path kept) until no arm joint needs more than this share of "
                        "the bridge's speed limit; 0: off, the bridge clips each joint on its own instead")
    p.add_argument("--duration", type=float, default=30.0, help="s")
    p.add_argument("--start-q", default="", help="six joint angles (rad, comma separated) to move to first, e.g. the "
                                                 "pose the demonstrations start from; empty: start where the arm is")
    p.add_argument("--start-gripper", type=float, default=None,
                   help="gripper command (0 closed .. 1 open) to move to first; default: leave it, or with "
                        "--camera episode the opening the demonstration starts with")
    p.add_argument("--start-speed", type=float, default=0.6,
                   help="rad/s: peak joint speed of the move to --start-q / --start-gripper (minimum jerk). No more "
                        "than the bridge's own joint speed limit")
    p.add_argument("--dry-run", action="store_true", help="never arm: run the cycle and print what would be sent")
    # Width calibration. ESTIMATES: the largest width in tape-bowl-v2, and the handheld's design opening.
    p.add_argument("--width-open", type=float, default=0.1027, help="dataset width with the handheld fully open, m")
    p.add_argument("--width-closed", type=float, default=0.0, help="dataset width with the handheld fully closed, m")
    p.add_argument("--hand-gap-open", type=float, default=0.080, help="true finger gap of the handheld fully open, m")
    # The bridge has no Cartesian limits. These are the only ones, and they only cover chunks sent by this script.
    # A chunk that breaks one stops at the row before and holds there, and the console shows which limit it was.
    p.add_argument("--table-z", type=float, default=0.0,
                   help="height of the table surface in the arm base frame, m (0: the surface the arm's base stands on)")
    p.add_argument("--table-clearance", type=float, default=0.010,
                   help="m: no part of the arm, gripper, fingers or phone is commanded closer to the table than this. "
                        "It is the margin for overshoot, sag and model error, so do not set it to 0")
    p.add_argument("--no-table-limit", action="store_true", help="turn the table limit off")
    p.add_argument("--max-reach", type=float, default=0.35, help="m the TCP may go from where it was at the start")
    p.add_argument("--script-axis", default="z", choices=["x", "y", "z"])
    p.add_argument("--script-amplitude", type=float, default=0.05, help="m")
    p.add_argument("--script-latency", type=float, default=0.3, help="s of pretend inference")
    p.add_argument("--telemetry", default="127.0.0.1:11500",
                   help="host:port of the console's telemetry feed: chunks, camera frames and any limit that was "
                        "reached (never waits for the console; '' turns it off)")
    p.add_argument("--step-mode", action="store_true",
                   help="play the policy a batch of actions at a time, typed in this terminal: N + Enter plays N, "
                        "Enter repeats, c continues at full speed, q stops. Nothing moves until you say so")
    p.add_argument("--rollout-runs", default=str(REPO / "runs"),
                   help="folder whose rollouts/ and frames/ get this run for the console's chunk view, written as it "
                        "runs ('' for none)")
    p.add_argument("--out", default="iphumi_rollout.npz")
    p.add_argument("--keep", default="runs",
                   help="folder that gets a time-stamped copy of the log and the video of every armed run ('' for none)")
    args = p.parse_args()
    if args.step_mode and args.dry_run:
        sys.exit("--step-mode plays actions on the arm; it has nothing to do with --dry-run")

    # ---- kinematics and the three conversions
    arm = kc.load_arm(end_effector=args.end_effector)
    n = arm.n
    meta = json.loads(Path(args.iphumi_meta).read_text())
    X = tcp_in_site(arm, np.array(meta["tcp_pose_in_arkit_frame"], dtype=float))
    gap_range = dc.arm_gap_range(arm)
    wm = WidthMap(scale=(args.width_open - args.width_closed) / args.hand_gap_open, offset=args.width_closed,
                  gap_range=gap_range)
    turn = math.degrees(math.acos(np.clip((np.trace(X[:3, :3]) - 1) / 2, -1, 1)))
    print(f"Dataset TCP seen from grasp_site: turned {turn:.1f} deg, "
          f"offset {np.round(X[:3, 3] * 1000, 1).tolist()} mm")
    print(f"Gripper: gap {gap_range[0] * 1000:.1f}..{gap_range[1] * 1000:.1f} mm over command 0..1 = dataset width "
          f"{float(wm.width(0)) * 1000:.1f}..{float(wm.width(1)) * 1000:.1f} mm (estimated width map)")
    table = None if args.no_table_limit else TableGuard(arm, args.table_z, args.table_clearance)
    # With tracking compensation the rows sent differ from the plan: they get a table check of their own.
    table_sent = None if table is None or not args.track_comp else TableGuard(arm, args.table_z, args.table_clearance)

    # ---- the policy
    if args.policy == "scripted":
        if args.policy_server:
            sys.exit("--policy-server is for --policy iphumi")
        client = ScriptedClient(args.script_axis, args.script_amplitude, latency=args.script_latency,
                                execution_horizon=args.execution_horizon)
    else:
        if args.policy_server:
            from policy_server import connect_for_rollout

            client = connect_for_rollout(args, p, sys.argv[1:])  # also sets args to what the server runs
            opened.append(client)
        else:
            if not args.checkpoint:
                sys.exit("--policy iphumi needs --checkpoint")
            PolicyClient = load_policy_client(Path(args.deploy_client))
            client = PolicyClient(args.checkpoint, args.task, args.device, denoise_steps=args.denoise_steps,
                                  execution_horizon=args.execution_horizon, rtc=not args.no_rtc)
    H = client.horizon

    # ---- the bridge and the camera
    bridge = YamBridge(args.host, args.port)
    info = bridge.info()
    hz, gi = info["hz"], info["gripper_index"]
    if abs(hz * client.dt - 1.0) > 1e-6:
        sys.exit(f"the bridge steps at {hz:g} Hz but the policy was trained at {1 / client.dt:g} Hz")
    if info["num_dofs"] != n + 1 or gi != n:
        sys.exit(f"expected {n} joints then the gripper, got {info['num_dofs']} DOF with the gripper at {gi}")
    cam = open_camera(args.camera, args.episode_root, args.episode)
    start_gripper = args.start_gripper
    if isinstance(cam, EpisodeCamera):
        print(f"Camera: episode {cam.episode} of {args.episode_root}, {len(cam.rgb)} frames; the demonstration starts "
              f"at width {cam.width[0] * 1000:.0f} mm = gripper command {float(wm.command(cam.width[0])):.2f}")
        if start_gripper is None:
            start_gripper = float(wm.command(cam.width[0]))
    tel = encode_jpeg = None
    if args.telemetry:
        from telemetry_client import Telemetry, encode_jpeg

        tel = Telemetry(args.telemetry, source="iphumi_rollout")
    # The console's chunk view: this run as a rollout file, rewritten as it goes (yam_console/policy_run.py).
    record = None
    if args.rollout_runs and not args.dry_run:
        from telemetry_client import encode_jpeg
        from yam_console.policy_run import PolicyRunRecord

        # Its own arm model: posing the shared one for the ghost arms would move the IK's starting state.
        record = PolicyRunRecord(kc.load_arm(end_effector=args.end_effector), hz, H, args.replan_steps,
                                 runs=Path(args.rollout_runs),
                                 note=("step mode, " if args.step_mode else "") + f"{args.policy} policy",
                                 source=Path(args.checkpoint).parent.parent.name if args.checkpoint else args.policy)
    # The console's camera panel, live, as its own camera feed would show it (that feed cannot share the phone).
    # The same thread records the view to --record.
    preview = None
    if getattr(cam, "shared", False) and (tel is not None or args.record):
        preview = CameraPreview(cam, tel, encode_jpeg, hz, record=args.record)
    elif args.record and args.camera != "synthetic":
        print(f"No video is recorded: --camera {args.camera} cannot be read by a second thread")

    # Tracking compensation: what is sent is the plan with each joint's target pushed ahead in its direction of
    # travel (track_comp). The plan itself stays what the arm is meant to do, for the policy and the table check.
    comp_offset = comp_lead = None
    if args.track_comp:
        comp_offset = load_track_comp(args.track_comp, args.track_scale, n)
        comp_lead = np.array([float(v) for v in args.track_lead.split(",")], dtype=float)
        if len(comp_lead) != n:
            sys.exit(f"--track-lead takes {n} comma-separated values, one per arm joint")
        if np.any(comp_offset > 0.05) or np.any(np.abs(comp_lead) > 0.1):
            sys.exit(f"Tracking compensation out of range (offsets {np.round(comp_offset, 3).tolist()} rad, leads "
                     f"{comp_lead.tolist()} s): the file or --track-lead is not what this expects")
        print(f"Tracking compensation: each joint's target runs ahead by {np.round(comp_offset, 4).tolist()} rad "
              f"(friction, x{args.track_scale:g}) and {comp_lead.tolist()} s in its direction of travel")

    def to_send(rows, u0):
        """(rows as sent, the push per row or None)."""
        if comp_offset is None:
            return rows, None
        return track_comp(rows, u0, comp_offset, comp_lead, hz, n)

    def look():
        ok, bgr = cam.read()
        if not ok:
            raise RuntimeError("the camera returned no frame")
        return np.ascontiguousarray(bgr[:, :, ::-1])  # BGR -> RGB, what the policy was trained on

    # A depth policy also gets, every inference, the depth map taken with the frame and its intrinsics.
    depth_src = K_depth = None
    if getattr(client, "depth_mode", "none") != "none":
        if args.camera == "iphumi":
            depth_src = IphumiUsbDepth()
        elif args.camera == "synthetic":
            depth_src = SyntheticDepth(args.synthetic_depth)
        elif args.camera == "episode" and cam.depth is not None:
            depth_src = cam
        else:
            sys.exit(f"--camera {args.camera} gives no depth, and this checkpoint is a depth policy "
                     f"({client.depth_mode}): use --camera iphumi (depth on in the app), episode or synthetic")
        live_K = getattr(depth_src, "frame", None) is not None  # ARKit capture: every depth map has its own
        if args.depth_intrinsics:
            K_depth, why = np.array([float(v) for v in args.depth_intrinsics.split(",")], np.float32), "--depth-intrinsics"
        elif live_K:
            K_depth = depth_src.intrinsics_at(client.depth_hw[1], client.depth_hw[0])
            why = "live from the phone with every depth map (ARKit), these are the first"
        elif depth_src is cam and cam.K is not None:
            K_depth, why = cam.K, f"episode {cam.episode}'s own recording"
        else:
            K_depth = np.array(client.policy.config.depth_intrinsics, np.float32)
            why = "the checkpoint's: the training data's median (the app does not send the live ones)"
        if K_depth.shape != (4,):
            sys.exit("--depth-intrinsics takes fx,fy,cx,cy")
        print(f"Depth policy ({client.depth_mode}): depth from --camera {args.camera}, resized to "
              f"{client.depth_hw[1]} x {client.depth_hw[0]}; intrinsics fx {K_depth[0]:.1f} fy {K_depth[1]:.1f} "
              f"cx {K_depth[2]:.1f} cy {K_depth[3]:.1f} px, {why}")

    def look_depth():
        """({"depth", "depth_intrinsics"} for infer(), and numbers for the log), or ({}, {}) for an RGB policy."""
        if depth_src is None:
            return {}, {}
        ok, dep = depth_src.read_depth() if depth_src is cam else depth_src.read()
        if not ok:
            raise RuntimeError("the depth stream returned no depth map")
        dep = np.asarray(dep, dtype=np.float32)
        K = K_depth
        if live_K and not args.depth_intrinsics:  # this map's own, for the policy's depth size
            K = depth_src.intrinsics_at(client.depth_hw[1], client.depth_hw[0])
        if dep.shape != tuple(client.depth_hw):  # the app's 320 x 240 to the training size; nearest: no blending
            import cv2  # across depth edges

            dep = cv2.resize(dep, (client.depth_hw[1], client.depth_hw[0]), interpolation=cv2.INTER_NEAREST)
        lo, hi = client.depth_range
        ok_px = np.isfinite(dep) & (dep > lo) & (dep < hi)
        stats = {"depth_age_ms": float(getattr(depth_src, "age", lambda: 0.0)()) * 1000, "depth_fx": float(K[0]),
                 "depth_valid": float(ok_px.mean()),
                 "depth_median_m": float(np.median(dep[ok_px])) if ok_px.any() else float("nan")}
        return {"depth": dep, "depth_intrinsics": K}, stats

    def warm_up():
        """Seconds per inference, measured before arming (the first call is slow, and a client silent for
        client_timeout is disarmed). The arm is holding still, so the pose one step ago is the pose now."""
        if isinstance(client, ScriptedClient):
            return client.latency
        q = observe(bridge, armed=False)[1]
        T = kc.fk(arm, q[:n]) @ X
        dep = look_depth()[0]
        client.infer(rgb, T, T, float(wm.width(q[gi])), **dep)
        t = time.monotonic()
        client.infer(rgb, T, T, float(wm.width(q[gi])), **dep)
        return time.monotonic() - t

    rgb = look()
    if args.camera in ("iphone", "iphumi"):
        print(f"Camera frame {rgb.shape[1]} x {rgb.shape[0]} (the dataset's frames are 4:3, main lens)")
        if abs(rgb.shape[1] / rgb.shape[0] - 4 / 3) > 0.02:
            print("warning: this frame is not 4:3, so the policy will see a picture shaped unlike its training frames")
    if table is None:
        print("Table limit OFF")
    else:
        q_seen = observe(bridge, armed=False)[1]
        h_parts = table.heights(q_seen)
        moving = [(h, name) for h, (_, name, _) in zip(h_parts, table.parts) if name != "link2"]  # link2's shoulder end never moves
        h, part = min(moving)
        print(f"Table limit: surface at z = {args.table_z * 1000:.0f} mm in the base frame, nothing closer than "
              f"{args.table_clearance * 1000:.0f} mm. Lowest part now: {part}, {h * 1000:.0f} mm above the table")
        inside = [f"{name} ({hh * 1000:+.0f} mm)" for hh, (_, name, _) in zip(h_parts, table.parts) if hh < table.clearance]
        if inside:
            print(f"warning: already closer to the table than the limit: {', '.join(inside)}. These may only move up. "
                  f"If the arm is nowhere near the table, --table-z is wrong")
        if h < 0:
            sys.exit("Part of the arm is UNDER the table surface according to --table-z: fix --table-z (or lift the arm) first")
    if args.save_first_frame:
        import cv2

        cv2.imwrite(args.save_first_frame, rgb[:, :, ::-1])

    warm = warm_up()
    # d = the rows RTC freezes. The bridge takes a chunk over at its row `delay` (its reply), blending from row
    # delay - 1, so both must be frozen: d = delay + 1. To start with: the measured inference, IK and the round trip.
    d = min(client.delay_steps(warm) + 2, H - 1)
    print(f"Inference about {warm * 1000:.0f} ms = {d} steps of delay to start with")
    if warm > 0.7 * info["client_timeout"]:
        print(f"warning: that is close to the bridge's {info['client_timeout']:g} s client timeout; it will disarm mid-rollout")
    if d >= args.execution_horizon:
        print("warning: the delay is as long as the RTC execution horizon; raise --execution-horizon or speed inference up")

    # Above the bridge's limit the bridge would clip each joint on its own and bend the ramp the table check passed.
    bridge_speed = float(np.min(np.asarray(info["step_limit"], dtype=float)[:n])) * hz
    if (args.start_q or start_gripper is not None) and not 0 < args.start_speed <= bridge_speed + 1e-9:
        sys.exit(f"--start-speed {args.start_speed:g} rad/s: give more than 0 and no more than the bridge's joint "
                 f"speed limit, {bridge_speed:g} rad/s")
    armed = False
    if not args.dry_run:
        res = bridge.arm()
        if res.get("refused"):
            sys.exit(f"The bridge refused to arm: {res['refused']}")
        armed = True

    plan: Optional[Plan] = None
    T_start, k_first, records, delays, chunk_id, last_kind = None, None, [], [], 0, None
    failure = None  # an error that ended the run: raised again once the run is saved
    pulled = {"step": -1}  # the newest step whose measured joints the record has

    def pull_measured(full: Optional[dict] = None):
        """The measured joints of the steps played since the last call, into the record (the console's view)."""
        if record is None or not armed:
            return
        if isinstance(bridge, StepBridge):
            todo = [p for p in bridge.map if p > pulled["step"]]
            if not todo:
                return
            if full is None:
                full = bridge.b.log(int(min(max(bridge._bridge_step() - bridge.map[min(todo)] + 3, 3), 2000)))
            lg = bridge.policy_log(full)
            steps, meas = lg["policy_step"], lg["measured"]
        else:
            lg = full if full is not None else bridge.log(120)
            steps, meas = lg["step"], lg["measured"]
        for k, q in zip(steps, meas):
            if int(k) > pulled["step"] and record.base is not None:
                record.add_measured(int(k), q)
        if len(steps) and record.base is not None:
            pulled["step"] = max(pulled["step"], int(max(steps)))
        if isinstance(bridge, StepBridge):
            record.batches = [{"step": record.rel(b[0]), "n": b[1], "wall": b[2]} for b in bridge.batches]
    try:
        if armed:
            if args.start_q or start_gripper is not None:
                try:
                    move_to(bridge, np.array([float(v) for v in args.start_q.split(",") if v != ""]), hz,
                            speed=args.start_speed, table=table, gripper=start_gripper)
                except RuntimeError as e:
                    sys.exit(f"Not started: {e}")
            bridge.stats(reset=True)
            while len(bridge.log(2)["step"]) < 2:  # two logged steps, so the first observation has a "one step before"
                time.sleep(0.01)
            if not bridge.state()["armed"]:  # the log would be stale: the first chunk would be planned from an old pose
                sys.exit("Not started: the bridge is no longer armed. " + DISARMED_BY_OTHER)
            if args.step_mode:
                def describe(p, q_meas, q_cmd):
                    if q_meas is None:
                        return ""
                    z = (kc.fk(arm, np.asarray(q_meas, float)[:n]) @ X)[2, 3] - args.table_z
                    return f"fingertips {z * 1000:.0f} mm above the table"

                bridge = StepBridge(bridge, info, describe)
                if preview is not None:
                    preview.clock = bridge.now
                if record is not None:
                    bridge.on_batch = lambda: pull_measured()
                print("Step mode: the first chunk is inferred, then nothing moves until you type a number and Enter")
        if record is not None:
            record.start()
        getattr(cam, "start", lambda: None)()  # a recorded episode starts playing now
        # Recorded frames follow the arm's progress (not the wall clock) when observations do.
        follow = args.replan_on == "progress" and isinstance(cam, EpisodeCamera) and armed
        while True:
            # ---- observe: image, then the step and joints it belongs to
            t_obs = time.monotonic()
            if follow:  # recorded frames: the frame for how far the arm has got, so the step first
                k0, q_now, q_prev, q_cmd = observe(bridge, armed)
                p_now = plan.progress(k0) if plan is not None else 0.0
                cam.seek(p_now)
                rgb = look()
            else:  # a live camera: the image, then the step and joints it belongs to
                rgb = look()
                k0, q_now, q_prev, q_cmd = observe(bridge, armed)
                p_now = plan.progress(k0) if plan is not None else 0.0
            q_target = q_cmd  # what the bridge is commanding
            if plan is not None:  # with tracking compensation the bridge's target runs ahead of the plan:
                ahead = plan.at(k0, "ahead")  # holds, pins and the table check reason from the plan
                if ahead is not None:
                    q_cmd = q_cmd.copy()
                    q_cmd[:n] = q_cmd[:n] - ahead[:n]
            if preview is not None:
                preview.step(k0)
            if k_first is None:
                k_first = k0
            if (k0 - k_first) / hz >= args.duration:
                break
            if follow and cam.ended():
                print(f"  step {k0}: the demonstration's last frame has been shown; stopping")
                break
            T_now, T_prev = kc.fk(arm, q_now[:n]) @ X, kc.fk(arm, q_prev[:n]) @ X
            if preview is not None:  # under the recorded picture: the gripper as commanded and as the motor reads it
                preview.note = (f"gripper cmd {q_cmd[gi]:.2f} = gap {float(wm.gap(wm.width(q_cmd[gi]))) * 1000:.0f} mm, "
                                f"motor {q_now[gi]:.2f} | fingertips {(T_now[2, 3] - args.table_z) * 1000:.0f} mm up")
            if T_start is None:
                T_start = T_now.copy()
            width = float(wm.width(q_now[gi]))
            left_T, left_w = plan.leftover(k0) if plan is not None else (None, None)
            jpg = encode_jpeg(rgb) if (tel is not None or record is not None) else None
            if tel is not None:
                tel.frame("iphone", k0, jpg, t_capture=t_obs)

            # ---- infer: absolute TCP poses in, absolute TCP poses out
            if isinstance(client, ScriptedClient):  # its path runs on the policy's clock when observations do
                on_clock = args.replan_on == "clock" or client._k0 is None or not armed
                client.tick = k0 if on_clock else client._k0 + p_now
            t0 = time.monotonic()
            d_used = d  # what RTC is given for this chunk (d is re-planned below from the bridge's reply)
            dep, dep_stats = look_depth()  # paired with the frame by arrival time: the app sends no timestamps
            poses, widths = client.infer(rgb, T_now, T_prev, width, left_T, left_w, inference_delay=d, **dep)
            t1 = time.monotonic()
            if not (np.all(np.isfinite(poses)) and np.all(np.isfinite(widths))):
                print(f"  chunk at step {k0}: the policy returned NaN or inf; stopping")
                break

            # ---- smooth: take the row-to-row noise out, keeping the rows the arm is already committed to
            T_raw = np.einsum("ij,njk->nik", np.linalg.inv(T_now), poses)  # what the policy asked for, as it came
            widths_raw = np.asarray(widths, dtype=float)
            if args.smooth_rows >= 3:
                if left_T is not None:  # the old chunk's targets for the next d steps, seen from the pose now
                    pin_T = np.einsum("ij,njk->nik", np.linalg.inv(T_now), left_T[:d])
                    pin_w = left_w[:d]
                else:  # nothing playing: the path starts where the arm is commanded to be
                    pin_T = (np.linalg.inv(T_now) @ kc.fk(arm, q_cmd[:n]) @ X)[None]
                    pin_w = np.array([float(wm.width(q_cmd[gi]))])
                T_rel, widths = smooth_chunk(T_raw, widths_raw, pin_T, pin_w, args.smooth_rows)
                poses = np.einsum("ij,njk->nik", T_now, T_rel)
            else:
                T_rel = T_raw

            # ---- decode: decode() anchors at FK(q_obs) @ X and asks IK for T_rel-moved poses @ inv(X), so giving it
            #      our X and T_rel = inv(T_now) @ poses makes it solve exactly poses @ inv(X). Cut and held at the
            #      first row IK cannot reach.
            # What the policy asked for, as it came (before smoothing): logged, and the first chunk printed.
            rel_deg = np.degrees(np.arccos(np.clip((np.trace(T_raw[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)))
            vs_demo = cam.compare(T_raw) if isinstance(cam, EpisodeCamera) else None
            if not records:  # the first chunk, from rest: row 0 should be "stay where you are"
                print(f"  first chunk as the policy gave it: row 0 is {np.linalg.norm(T_raw[0, :3, 3]) * 1000:.1f} mm and "
                      f"{rel_deg[0]:.1f} deg from the pose now; the last row is {np.linalg.norm(T_raw[-1, :3, 3]) * 100:.1f} cm "
                      f"and {rel_deg[-1]:.0f} deg away; width {widths_raw[0] * 1000:.0f} -> {widths_raw[-1] * 1000:.0f} mm")
                if vs_demo is not None:
                    print("  first chunk vs the demonstration, position error at 0.4 / 0.8 / 1.55 s: "
                          + " / ".join(f"{e:.1f}" for e in vs_demo["err_cm"]) + " cm (demonstrator moved "
                          + " / ".join(f"{e:.1f}" for e in vs_demo["still_cm"]) + " cm)")
            dec = dc.decode(arm, q_now, T_rel, widths=wm.gap(widths), X=X, gap_range=gap_range)
            joints = dec.joints

            # ---- speed: stretch time where the chunk is faster than the bridge allows (the path is kept)
            ik_cut, slow = dec.first_fail, 1.0
            t_row = np.arange(H, dtype=float)  # the bridge step, from row 0, at which each row of the chunk is reached
            if args.speed_margin > 0:
                joints, t_row = fit_to_speed(joints, np.asarray(info["step_limit"], dtype=float) * args.speed_margin, n)
                slow = float(t_row[-1] / (H - 1))  # how many times longer the whole chunk now takes
                if ik_cut is not None:  # the row IK gave up at has moved later, perhaps out of this chunk
                    ik_cut = int(math.ceil(t_row[ik_cut] - 1e-9)) if t_row[ik_cut] <= H - 1 else None
            tcp = tcp_poses(arm, X, joints)

            # ---- limits: the earliest row that IK could not reach, that leaves the reach sphere, or that brings
            #      any part of the arm or gripper to the table. The chunk holds the row before it from there on.
            stops = []  # (row, kind, sentence)
            if ik_cut is not None:
                i = ik_cut
                z_tip = poses[dec.first_fail, 2, 3] - args.table_z  # the TCP is the point between the fingertips
                if table is not None and z_tip < table.clearance:
                    # IK gave up on a pose that is itself at or under the table: say so, not "IK".
                    stops.append((i, "table", f"Table limit: row {i} of the chunk asks for the fingertips at "
                                              f"{z_tip * 1000:+.0f} mm from the table (limit {table.clearance * 1000:.0f} mm)."))
                else:
                    stops.append((i, "ik", f"IK could not follow the policy from row {i} of its chunk "
                                           f"({dec.status[dec.first_fail]})."))
            far = np.linalg.norm(tcp[:, :3, 3] - T_start[:3, 3], axis=1)
            if np.any(far > args.max_reach):
                i = int(np.argmax(far > args.max_reach))
                stops.append((i, "reach", f"Reach limit: row {i} of the chunk is {far[i] * 100:.0f} cm from the start "
                                          f"pose (limit {args.max_reach * 100:.0f} cm)."))
            if table is not None:
                i, part, h = table.first_bad(joints, q_cmd, q_now)
                if i is not None:
                    stops.append((i, "table", f"Table limit: row {i} of the chunk would bring the {part} to "
                                              f"{h * 1000:+.1f} mm from the table (limit {table.clearance * 1000:.0f} mm)."))
            if table_sent is not None:  # the targets as they would be sent, pushed ahead of the plan
                u0 = plan.at(k0, "push") if plan is not None else None
                i, part, h = table_sent.first_bad(to_send(joints, np.zeros(n) if u0 is None else u0)[0], q_target)
                if i is not None:
                    stops.append((i, "table", f"Table limit: the target sent for row {i} of the chunk (the plan pushed "
                                              f"ahead for friction) would put the {part} {h * 1000:+.1f} mm from the "
                                              f"table (limit {table.clearance * 1000:.0f} mm)."))
            limit = None
            # The policy's clock at each row of its chunk, counted from this observation: one step per row at the
            # policy's own pace. The first rows are the old chunk's (RTC keeps them), and those were already slowed,
            # so they count for what the old chunk says they are worth.
            P = np.arange(H, dtype=float)
            if left_T is not None and plan is not None:
                m = min(d, len(left_T) - 1, H - 2)
                P[: m + 1] = [plan.progress(k0 + i) - p_now for i in range(m + 1)]
                P[m + 1:] = P[m] + np.arange(1, H - m)
                P = np.maximum.accumulate(P)
            tau = np.interp(np.arange(H, dtype=float), t_row, P)  # the policy's clock at each row as sent
            # Look again when the arm has played --replan-steps steps of the policy's motion. Not later than the
            # chunk can cover the next inference, and not past a row the arm will only be holding at.
            wait = args.replan_steps
            if args.replan_on == "progress":
                wait = int(math.ceil(float(np.interp(args.replan_steps, P, t_row)) - 1e-9))
                wait = max(args.replan_steps, min(wait, H - d - 2))
            if stops:
                cut, kind, text = min(stops, key=lambda x: (x[0], ("table", "reach", "ik").index(x[1])))
                tau[cut:] = tau[cut - 1] if cut > 0 else 0.0  # holding: no further progress through the chunk
                wait = max(args.replan_steps, min(wait, cut))
                joints = hold_from(joints, cut, q_cmd)
                tcp = tcp_poses(arm, X, joints)
                limit = {"kind": kind, "row": cut, "text": text + " The arm holds the row before it."}
                if table is not None:
                    limit["held_mm"] = round(float(np.delete(table.heights(joints[cut]), table.link2).min()) * 1000, 1)
                    limit["text"] += f" Lowest part there: {limit['held_mm']:.0f} mm above the table."
            if (limit or {}).get("kind") != last_kind:  # say it once when a limit starts and once when it ends
                print(f"  step {k0}: {limit['text']}" if limit else f"  step {k0}: {last_kind} limit no longer reached")
                last_kind = (limit or {}).get("kind")

            # ---- submit. With a previous chunk still playing, row i belongs to step k0 + i and the bridge drops
            #      the rows that are already in the past. With nothing playing the arm stood still during
            #      inference, so the chunk starts when it arrives: nothing is skipped.
            fresh = left_T is None
            if args.step_mode and fresh:
                start = bridge.fresh_start()
            else:
                start = k0 if not fresh else (bridge.state()["step"] + 1 if armed else k0)
            res = {"accepted": False, "reason": "dry_run", "delay": 0}
            if armed:
                u0 = plan.at(start, "push") if plan is not None else None
                sent, push = to_send(joints, np.zeros(n) if u0 is None else u0)
                res = bridge.submit_chunk(start, sent)
            accepted, delay = bool(res["accepted"]), int(res.get("delay", 0))  # the reply's values are numpy scalars
            chunk_id += 1
            # Rows of this chunk's own the bridge plays before it holds: from the row it takes over at to the cut.
            # Rows before the take-over row were the previous chunk's, already played.
            new_rows = (min(limit["row"] if limit else H, H) - delay) if accepted else 0
            if limit and accepted:
                cut = limit["row"]
                limit["kept"], limit["new_rows"] = cut, max(new_rows, 0)
                if cut == 0:
                    limit["text"] += " Nothing of it is kept: the arm holds where it was commanded at the observation."
                elif new_rows > 0:
                    limit["text"] += (f" Rows 0-{cut - 1} are kept: {new_rows} of them new to the arm (from row "
                                      f"{delay}, where it takes over), played before the hold.")
                elif cut == delay:
                    limit["text"] += (f" Row {cut} is the row it takes over at, so it adds nothing new: the arm holds "
                                      f"row {cut - 1}, where it is commanded now.")
                else:
                    limit["text"] += (f" Row {cut} comes before row {delay}, where this chunk takes over, so it adds "
                                      f"nothing new: the arm goes back to row {cut - 1}, the last that passed, and holds.")
            seam = np.nan
            if accepted:
                old = None if plan is None else plan.row(start + delay)
                if old is not None:  # the step the new chunk takes over at: old target vs new target, arm joints
                    seam = float(np.max(np.abs(joints[delay, :n] - old[:n])))
                plan = Plan(start, joints, tcp, wm.width(joints[:, gi]), tau, p_now, push,
                            sent if push is not None else None)
                if fresh:
                    getattr(client, "started", lambda step: None)(start)
                else:  # the bridge reports the delay it really saw: plan the next chunk for the worst recent one
                    delays.append(delay)
                    d = min(max(delays[-4:]) + 1, H - 1)
            else:
                print(f"  chunk at step {k0} not sent: {res}" if armed else
                      f"  step {k0}: would send {np.round(joints[0], 3).tolist()} .. {np.round(joints[-1], 3).tolist()}")
            records.append({"k0": k0, "start": start, "delay": delay, "land": start + delay, "fresh": fresh,
                            "accepted": accepted, "infer_s": t1 - t0, "ik_ms": dec.solve_ms,
                            "cut": limit["row"] if limit else -1, "limit": limit["kind"] if limit else "none",
                            "kept": limit["row"] if limit else H, "new_rows": max(new_rows, 0),
                            "why": dec.status[dec.first_fail] if dec.first_fail is not None else "ok", "seam": seam,
                            "d": d, "rel_pos": T_raw[:, :3, 3].copy(), "rel_deg": rel_deg, "width_asked": widths_raw,
                            "sent_pos": T_rel[:, :3, 3].copy(), "slow": slow, "wait": wait, "clock": p_now,
                            "demo_err_cm": vs_demo["err_cm"][1] if vs_demo else np.nan,
                            "demo_still_cm": vs_demo["still_cm"][1] if vs_demo else np.nan, **dep_stats,
                            # --policy-server: the server's own time for this plan (infer_s adds the socket's)
                            **({"server_s": client.last_server_s} if args.policy_server else {}),
                            # a depth policy: the map as the policy got it, and its intrinsics (log: chunk_depth, _K)
                            **({"depth": np.asarray(dep["depth"]).astype(np.float16),
                                "depth_K": np.asarray(dep["depth_intrinsics"], dtype=np.float32).copy()} if dep else {})})
            if dep_stats and len(records) == 1:
                print(f"  depth at the first observation: {dep_stats['depth_valid'] * 100:.0f}% of pixels usable, "
                      f"median {dep_stats['depth_median_m']:.2f} m, {dep_stats['depth_age_ms']:.0f} ms old")
            if armed and res.get("reason") in ("not_armed", "robot_stopped", "teleop"):
                print("  the bridge is no longer taking chunks (disarmed, stopped or in teleop); stopping")
                if res.get("reason") == "not_armed":
                    print("  " + DISARMED_BY_OTHER)
                break
            if tel is not None:
                tel.chunk(chunk_id, start, t_obs, t0, t1, hz, wait, joints, poses=dec.poses,
                          actions=dec.actions, ik_ok=dec.ik_ok, submit=res if armed else None,
                          prev_id=chunk_id - 1 if chunk_id > 1 else None, limit=limit)
            if args.step_mode:
                bridge.after_chunk(chunk_id, start + wait)
            if record is not None:
                record.add_chunk(chunk_id, k0, start, accepted, delay, t1 - t0, sent if armed else joints, joints,
                                 T_raw, widths_raw,
                                 {"inference_delay": int(d_used), "execution_horizon": int(args.execution_horizon),
                                  "guided": bool(left_T is not None and not args.no_rtc)},
                                 limit, jpg[0] if jpg is not None else None, wait, res if armed else None)
                pull_measured()

            # ---- wait until the arm has played what this observation asked for (state() also tells the bridge
            #      we are alive)
            while bridge.state()["step"] < start + wait:
                time.sleep(0.005)
    except KeyboardInterrupt:
        print("interrupted")
    except Exception as e:  # the run ends here; what it did is saved below, then the error is raised again
        failure = e
        print(f"stopped by an error ({type(e).__name__}: {e}); saving what the run did")
    finally:
        guard.enter()  # Ctrl-C waits from here on: a second one used to cut the saving short

        def quietly(what, fn):  # one step failing while stopping must not cost the steps after it
            try:
                fn()
            except Exception as e:
                print(f"  {what} failed while stopping: {e}")

        if armed:  # the arm holds where it is (unreachable bridge: it disarms itself after its client timeout)
            quietly("disarming", bridge.disarm)
        if record is not None and records:
            # marked ended even when the run stopped on an error: the console stops following it
            quietly("finishing the rollout file", record.finish)
        if preview is not None:
            quietly("closing the video", preview.stop)
        quietly("closing the camera", cam.release)
        if depth_src is not None and depth_src is not cam:
            quietly("closing the depth stream", depth_src.release)
        if tel is not None:
            quietly("closing the console's feed", tel.close)

    # ---- save first: the log, then the copies. Nothing in the summary below can cost them, and Ctrl-C is held
    #      off until the script ends (ShutdownGuard).
    s, log, step_log = None, {}, {}
    if armed:
        try:
            s, log = bridge.stats(), bridge.log()
        except Exception as e:
            s, log = None, {}
            print(f"  the bridge's log could not be read ({e}): the log file has the chunks without it")
        if log and record is not None and records:
            try:
                pull_measured(log)
                print(f"Saved the rollout for the console's chunk view: {record.finish()}")
            except Exception as e:
                print(f"  the rollout file could not be finished: {e}")
        if log and isinstance(bridge, StepBridge):
            pl = bridge.policy_log(log)
            step_log = {"step_policy_step": pl["policy_step"], "step_bridge_step": pl["bridge_step"],
                        "batch_step": np.array([b[0] for b in bridge.batches], dtype=int),
                        "batch_n": np.array([b[1] for b in bridge.batches], dtype=int),
                        "batch_wall": np.array([b[2] for b in bridge.batches], dtype=float)}
            if bridge.races:
                print(f"Step mode: {bridge.races} chunk(s) took over one step later than counted (the bridge's step "
                      "ticked during the submit); the log has the step each really took over at")
        if records:
            cols = {f"chunk_{k}": np.array([r[k] for r in records]) for k in records[0]}
            video = {"video_step": np.array(preview.steps)} if preview is not None and preview.steps else {}
            settings = {"run_checkpoint": np.array(args.checkpoint), "run_denoise_steps": np.array(args.denoise_steps),
                        "run_smooth_rows": np.array(args.smooth_rows),
                        "run_execution_horizon": np.array(args.execution_horizon),
                        "run_rtc": np.array(not args.no_rtc), "run_phone": np.array(args.phone),
                        "run_start_speed": np.array(args.start_speed),
                        "run_args": np.array(json.dumps(vars(args), default=str))}
            if args.policy_server:  # everything the server says about itself: the model that really ran
                settings["run_policy_server"] = np.array(json.dumps(client.server_info))
            np.savez(args.out, X=X, T_start=T_start, **cols, **log, **video, **step_log, **settings)
            print(f"Saved the log to {args.out}")
    if preview is not None and preview.steps:
        print(f"Saved the video to {args.record} ({len(preview.steps)} frames)")
    if armed and records and args.keep:  # the next run overwrites both files: keep a copy of each under a name of its own
        import shutil

        stamp = time.strftime("%Y%m%d-%H%M%S")
        kept = []
        for f in (args.out, args.record if preview is not None and preview.steps else ""):
            if f and Path(f).exists():
                dst = Path(args.keep) / f"{Path(f).stem}-{stamp}{Path(f).suffix}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                kept.append(str(dst))
        if kept:
            print("Kept copies: " + ", ".join(kept))

    # ---- what happened
    acc = [r for r in records if r["accepted"]]
    infer = np.array([r["infer_s"] for r in records]) * 1000
    ik = np.array([r["ik_ms"] for r in records])
    kinds = [r["limit"] for r in records]
    print(f"\nChunks: {len(acc)} accepted of {len(records)}; stopped by a limit: "
          + ", ".join(f"{kinds.count(k)} {k}" for k in ("table", "reach", "ik")))
    cut_acc = [r for r in acc if r["limit"] != "none"]
    if cut_acc:  # a limit never drops a chunk: the rows before the failing one are sent, then the arm holds
        part = [r for r in cut_acc if r["new_rows"] > 0]
        print(f"Partial chunks (rows before the failing one played, then a hold): {len(part)} of the {len(cut_acc)} "
              f"chunks a limit stopped"
              + (f", {np.median([r['new_rows'] for r in part]):.0f} new rows played median" if part else "")
              + (f"; {len(cut_acc) - len(part)} failed at or before the row they take over at, so they added nothing "
                 "new and the arm held at the last row that passed" if len(part) < len(cut_acc) else ""))
    print(f"Settings: checkpoint {args.checkpoint or '(none)'}, {args.denoise_steps} denoise steps, smoothing over "
          f"{args.smooth_rows} rows, execution horizon {args.execution_horizon}, RTC {'off' if args.no_rtc else 'on'}, "
          f"phone {args.phone or '(not given)'}")
    if len(records):
        print(f"Inference {np.median(infer):.0f} ms median, {infer.max():.0f} max; IK {np.median(ik):.0f} ms median")
    row0 = np.array([np.linalg.norm(r["rel_pos"][0]) * 1000 for r in records if r["fresh"]])
    if len(row0):
        print(f"Row 0 of chunks started from rest: {np.median(row0):.1f} mm from the pose at the observation (median)")
    if records:
        going = [r for r in records if np.linalg.norm(r["rel_pos"][-1] - r["rel_pos"][0]) > 0.03]  # chunks that go somewhere

        def wander(key):  # path length over straight-line distance: 1 is a straight move, 3 is mostly zigzag
            P = np.array([r[key] for r in going])
            return float(np.median(np.linalg.norm(np.diff(P, axis=1), axis=2).sum(axis=1)
                                   / np.linalg.norm(P[:, -1] - P[:, 0], axis=1)))
        if going:
            print(f"Chunk path length / straight-line distance: {wander('rel_pos'):.1f}x as the policy gave it, "
                  f"{wander('sent_pos'):.1f}x after smoothing over {args.smooth_rows} rows" if args.smooth_rows >= 3 else
                  f"Chunk path length / straight-line distance: {wander('rel_pos'):.1f}x (smoothing off)")
        slows = np.array([r["slow"] for r in records])
        if args.speed_margin > 0:
            print(f"Slowed to fit the bridge's speed limit: {int((slows > 1.001).sum())} of {len(slows)} chunks, "
                  f"median x{np.median(slows):.2f}, most x{slows.max():.2f} (x1 = at the policy's own speed)")
        waits = np.array([r["wait"] for r in records])
        span = (records[-1]["k0"] - records[0]["k0"]) / hz
        if span > 0:
            print(f"Looked again every {np.median(waits):.0f} steps median, {waits.max()} at most (--replan-on "
                  f"{args.replan_on}); the arm played {records[-1]['clock'] / hz:.1f} s of the policy's motion in {span:.1f} s")
    vs = np.array([[r["demo_err_cm"], r["demo_still_cm"]] for r in records if np.isfinite(r["demo_err_cm"])])
    if len(vs):
        print(f"Against the demonstration, 0.8 s ahead: {np.median(vs[:, 0]):.1f} cm median over {len(vs)} chunks "
              f"(the demonstrator moved {np.median(vs[:, 1]):.1f} cm); "
              + ("the frames follow the arm's progress, so this holds while the arm stays near the demonstration's path"
                 if args.replan_on == "progress" and isinstance(cam, EpisodeCamera) and armed else
                 "only the first chunk is a clean comparison"))
    handed = [r for r in acc if not r["fresh"]]
    if handed:
        fl = np.array([r["delay"] for r in handed])
        seams = np.array([r["seam"] for r in handed])
        print(f"Hand-over: delay {np.median(fl):.0f} steps median, {fl.max()} max; "
              f"old vs new target at the hand-over step {np.nanmean(seams):.4f} rad mean, {np.nanmax(seams):.4f} max")
    if s is not None:
        per_step = info["servo_hz"] / hz  # the bridge counts servo ticks
        print(f"Bridge: {s['dry_ticks'] / per_step:.0f} steps with nothing queued, "
              f"{s['rate_limited_ticks'] / per_step:.0f} rate-limited, "
              f"tracking error max {np.round(s['err_max'], 3).tolist()} rad")
    bridge.close()
    if failure is not None:
        raise failure


if __name__ == "__main__":
    main()
