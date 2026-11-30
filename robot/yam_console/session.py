"""The console's state and behaviour, with no UI in it.

One ``Session`` is shared by every open browser tab, as the viser explorer's state was. The browser sends
intents (``{"type": "set_joint", "i": 2, "deg": 41.5}``); ``tick()`` applies them on the session's own thread
and returns the view keys that changed, which the server pushes to every tab. All the numbers come from
``kinematics_core.py`` through ``views.py``; this file decides when to compute them.

View keys: ``meta`` (model, joints, end effectors), ``settings`` (toggles and sliders), ``pose`` (joint angles
and gripper), ``fk``, ``ik``, ``jac``, ``dyn``, ``handheld``, ``code``, ``scene`` (what the 3D view draws and
where), and at 10 Hz ``arm``, ``control``, ``rerun`` (re-running a recorded rollout on the arm), ``camera`` (live
cameras on the telemetry hub), ``bridgectl`` (the Bridge tab: the bridge process on this Mac) and ``gravcal`` (the
Arm tab's gravity calibration, gravity_calibration.py).

The real arm: the session is a client of ``bridge/yam_bridge_server.py`` through ``ArmLink`` and never opens CAN.
Connected, the solid arm shows the measured joints and the pose being edited is the ghost; Send moves the real arm
to the ghost through the bridge's limits. Stop does not come through here: the server calls ``stop()`` the moment
the message arrives, without waiting for a tick.
"""

from __future__ import annotations

import inspect
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np

from yam_console import handheld as hh
from yam_console import kinematics_core as kc
from yam_console import eventlog, meshes, rerun, umi_model, views
from yam_console.arm_link import ArmLink
from yam_console.camera_launcher import CameraLauncher
from yam_console.demo_recorder import DemoRecorder
from yam_console.gravity_calibration import GravityCalibration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bridge"))
import gravity_model as gm  # noqa: E402

TICK_HZ = 30  # the server ticks the session this often
JOINT_AXIS_HALF_M = 0.06  # joint axis lines reach this far either side of the joint
JACOBIAN_ARROW_S = 0.25  # arrow length per (m/s) of grasp-point speed at 1 rad/s
PLAYBACK_SECONDS = 3.0  # a full IK replay takes about this long, whatever the iteration count
MIN_PLAY_RATE = 1.0 / 15.0  # iterations per tick: short traces still show each step for half a second
MIN_STEP_SIZE = 0.05
I2RT_MAX_ITERS = 200  # i2rt's iteration budget at step size 1
MAX_ITERS_CAP = 1000  # enough for the smallest step size; keeps an unreachable goal from stalling the UI
HANDHELD_MODES = ("hidden", "overlay", "beside")
HANDHELD_BESIDE_M = 0.28  # sideways offset of the "beside" view, along the grip frame's x
PAYLOAD_MAX_KG = 2.0
DEFAULT_BRIDGE = "127.0.0.1:11400"
# What a running gravity calibration refuses: everything else that moves the arm, or changes what the bridge holds up.
GRAVCAL_HOLDS = ("arm", "hold", "send", "teleop", "rerun", "sim_button", "record")
SPEED_DEFAULT, SPEED_MIN, SPEED_MAX = 0.25, 0.05, 0.6  # rad/s, peak joint speed of a Send
SLOW_EVERY = 3  # ticks: the Arm, Control and Bridge panels refresh at TICK_HZ / SLOW_EVERY
LIMIT_SHOW_S = 5.0  # a limit a policy runner reported stays on screen this long after the last chunk that hit it
MIRROR_EPS = 1e-4  # rad: a measured change smaller than this does not redraw the arm

CODE_SOURCES = {
    "Forward kinematics: fk_chain": kc.fk_chain,
    "Jacobian: jacobian_by_hand": kc.jacobian_by_hand,
    "Inverse kinematics: solve_ik_trace": kc.solve_ik_trace,
    "Gravity torques: gravity_torques": kc.gravity_torques,
    "Mass matrix: mass_matrix": kc.mass_matrix,
}


_CODE_DIRS = (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1] / "bridge")
WEB_INDEX = Path(__file__).resolve().parent / "web" / "dist" / "index.html"
LEADER_BODIES = {"base", "link1", "link2", "link3", "link4", "link5"}  # the leader ghost: arm links, no end effector


def _code_mtimes() -> Dict[Path, float]:
    """Modification time of every Python file this server runs (the console and the bridge tools it imports)."""
    out = {}
    for d in _CODE_DIRS:
        for p in d.glob("*.py"):
            if not p.name.startswith("test_"):
                try:
                    out[p] = p.stat().st_mtime
                except OSError:
                    pass
    return out


class Session:
    def __init__(
        self,
        arm: str = "yam",
        gripper: str = "linear_4310",
        site: str = "grasp_site",
        end_effector: str = "stock",
        loader: Optional[Callable[[str], kc.Arm]] = None,
        bridge: str = DEFAULT_BRIDGE,
        link: Optional[ArmLink] = None,
        bridge_ctl=None,
        telemetry=None,
    ) -> None:
        """``link``: an ``ArmLink`` (made from ``bridge`` if None). ``bridge_ctl``: a ``bridge_panel.BridgePanel`` or None
        for no Bridge tab (tests). ``telemetry``: a ``telemetry.TelemetryHub`` receiving camera frames, or None."""
        self.telemetry = telemetry
        self._started = time.time()
        self._code = _code_mtimes()  # the code this server loaded, to notice when the files on disk are newer
        self._server_view: dict = {}
        self._server_checked = 0.0
        self._policy_limit_kind: Optional[str] = None  # the limit the banner shows now, to log it once
        self.camera_launcher = CameraLauncher(telemetry.port if (telemetry is not None and telemetry.listening) else 0)
        self._load = loader or (lambda key: kc.load_arm(arm, gripper, site, key))
        # The UMI parts are built for the yam arm with the linear_4310 gripper only.
        keys = list(umi_model.VARIANTS) if (arm, gripper) == ("yam", "linear_4310") else ["stock"]
        self.end_effectors = [{"key": k, "label": umi_model.VARIANTS[k][0]} for k in keys]
        self._arms: Dict[str, kc.Arm] = {}
        self._payloads: Dict[int, gm.Payload] = {}
        self._glb: Dict[str, bytes] = {}
        self._geoms: Dict[str, list] = {}
        self._handheld_glb: Dict[str, bytes] = {}

        self.settings = {
            "end_effector": end_effector if end_effector in keys else keys[0],
            "explain": False,
            "link": "Whole chain",
            "show_frames": False,
            "show_axes": False,
            "phone_on": True,
            # IK
            "gain": 1.0,
            "live_solve": False,
            "show_path": False,  # the IK solver's path in 3D: off until asked for
            "show_goal": False,  # the IK goal gizmo: off until asked for
            # Jacobian, Dynamics, Handheld, Code
            "show_jac": False,
            "payload_kg": 0.0,
            "handheld": "hidden",
            "handheld_opacity": 0.5,
            "code": next(iter(CODE_SOURCES)),
            # Arm
            "bridge": bridge,
            "speed": SPEED_DEFAULT,
            "send_gripper": True,  # Send moves the gripper with the joints (off: it stays where it is)
            # Teleop recording: which handle button (0 = top/SYNC, 1 = RECORD in i2rt) starts and stops a recording;
            # the other pauses and resumes. Which one is white depends on the handle: the Teleop tab shows both live.
            "record_button": 1,
        }
        host, _, port = bridge.partition(":")
        self.link = link or ArmLink(host or "127.0.0.1", int(port or 11400))
        self.bridge_ctl = bridge_ctl
        self.rerun = rerun.Rerun(self.link)  # re-running a recorded rollout on the arm (Policy and Demonstrations tabs)
        self._rec_model: Optional[tuple] = None
        self._rec_lock = threading.Lock()
        self._presses_seen: Optional[list] = None
        self.recorder = DemoRecorder(self.link, telemetry, self._recorder_model, self.camera_launcher)  # teleop demonstrations
        # The Arm tab's gravity calibration (gravity_calibration.py): gravity_check.py's loop on the armed arm.
        self.gravcal = GravityCalibration(self.link, self.rerun, telemetry, lambda: self.settings["end_effector"],
                                          self._load)
        self._rollouts: Dict[str, dict] = {}  # rollout id -> its JSON, loaded on first use
        self._bridge_phone_seen: Optional[bool] = None  # last phone_on the bridge reported
        self._measured_drawn: Optional[np.ndarray] = None
        self._leader_drawn: Optional[np.ndarray] = None
        self._sim_leader_sent: Optional[np.ndarray] = None
        self._ticks = 0
        self.arm = self._get_arm(self.settings["end_effector"])
        self.q = kc.home_q(self.arm)
        self.opening = 100  # gripper % open
        self.rng = np.random.default_rng()

        # Start with a goal a short reach away so Solve has something to do.
        self.goal = kc.fk(self.arm, self.q)
        self.goal[:3, 3] += np.array([0.08, 0.12, -0.15])
        self.goal[:3, :3] = kc.axis_angle_R(np.array([0.0, 0.0, 1.0]), np.radians(30.0)) @ self.goal[:3, :3]
        self.trace = kc.solve_ik_trace(self.arm, self.goal, self.q)
        self.play_idx = 0
        self.playing = False
        self._play_pos = 0.0  # fractional, so long traces can skip iterations per tick

        self._intents: "queue.Queue[dict]" = queue.Queue()
        self._lock = threading.Lock()
        self._view: dict = {}
        self._sent: Dict[str, str] = {}  # key -> JSON last returned by tick(), to send only changes
        self._dirty = True

    # ----------------------------------------------------------- models

    def _get_arm(self, key: str) -> kc.Arm:
        if key not in self._arms:
            self._arms[key] = self._load(key)
            self._apply_phone(self._arms[key])
        return self._arms[key]

    def _apply_phone(self, arm: Optional[kc.Arm] = None) -> None:
        """Phone on / off in our models' masses (Dynamics, the Control section)."""
        for a in [arm] if arm is not None else list(self._arms.values()):
            pl = self._payloads.setdefault(id(a.model), gm.Payload(a.model))
            if pl.has_phone:
                pl.set(phone_on=self.settings["phone_on"], phone_kg=0.0)

    def glb(self, key: str) -> bytes:
        """The end effector's meshes as GLB (``meshes.arm_glb``), built once."""
        if key not in self._glb:
            self._glb[key] = meshes.arm_glb(self._get_arm(key))
        return self._glb[key]

    def handheld_glb(self, urdf: str) -> bytes:
        if urdf not in set(hh.HANDHELD_FOR.values()):
            raise KeyError(urdf)
        if urdf not in self._handheld_glb:
            self._handheld_glb[urdf] = meshes.handheld_glb(hh.load(urdf))
        return self._handheld_glb[urdf]

    def _mesh_geoms(self, key: str) -> list:
        if key not in self._geoms:
            self._geoms[key] = meshes.mesh_geoms(self._get_arm(key))
        return self._geoms[key]

    # ---------------------------------------------------------- intents

    def intent(self, msg: dict) -> None:
        """Queue one intent from a browser. Safe from any thread; applied on the next ``tick``."""
        self._intents.put(msg)

    def _apply(self, msg: dict) -> None:
        t = msg.get("type")
        arm = self.arm
        if self.gravcal.moving and (t in GRAVCAL_HOLDS or (t == "set" and msg.get("key") == "phone_on")):
            self.link._say("The gravity calibration is moving the arm: Stop it first.", "warn")
            return
        if t in ("set_joint", "set_q", "set_goal", "solve"):
            self.link.touch()  # user activity: keeps the bridge's idle guard from disarming
        if t in ("connect", "disconnect", "arm", "hold", "sync", "send"):
            self._arm_intent(t, msg)
        elif t == "teleop":
            self.link.teleop(bool(msg.get("on")))
        elif t == "record":
            # Recording a demonstration (demo_recorder.py): the same actions as the handle's buttons in teleop.
            action = str(msg.get("action"))
            {"start": self.recorder.start, "pause": self.recorder.pause, "resume": self.recorder.resume,
             "stop": self.recorder.stop, "discard": self.recorder.discard}.get(action, lambda: None)()
        elif t == "sim_button":
            # A simulated leader's handle button (bridge --sim-leader), pressed briefly: for trying the controls.
            st = self.link.snapshot()
            if st.connected and ((st.info or {}).get("leader") or {}).get("sim"):
                i = 1 if int(msg.get("i", 0)) else 0
                q = self._ghost7()
                down = [0.0, 0.0]
                down[i] = 1.0
                self.link.set_sim_leader(q, down)
                threading.Timer(0.15, lambda: self.link.set_sim_leader(self._ghost7(), [0.0, 0.0])).start()
        elif t == "camera":
            # The phone feed, run by Terminal.app (camera_launcher.py): macOS refuses this process the camera.
            if msg.get("action") == "stop":
                self.camera_launcher.stop()
            else:
                self.camera_launcher.start(self.settings["bridge"], str(msg.get("source") or "iphone"))
        elif t == "rerun":
            self.link.touch()
            self._rerun_intent(msg)
        elif t == "gravcal":
            self.gravcal.intent(msg)
        elif t == "bridgectl":
            if self.bridge_ctl is not None:
                self.bridge_ctl.click(str(msg.get("label")))
        elif t == "set_joint":
            q = self.q.copy()
            q[int(msg["i"])] = np.radians(float(msg["deg"]))
            self.playing = False
            self._set_q(q)
        elif t == "set_q":
            self.playing = False
            self._set_q(np.radians(np.asarray(msg["deg"], dtype=float)[: arm.n]))
        elif t == "set_opening":
            self.opening = int(np.clip(round(float(msg["pct"])), 0, 100))
        elif t == "pose":
            self.playing = False
            self._set_q(kc.home_q(arm) if msg.get("name") == "home" else kc.random_q(arm, self.rng))
        elif t == "set_end_effector":
            key = str(msg["key"])
            if key not in {e["key"] for e in self.end_effectors} or key == self.settings["end_effector"]:
                return
            self.settings["end_effector"] = key
            self.arm = self._get_arm(key)
            if self.settings["link"] not in [c.name for c in kc.fk_chain(self.arm, self.q)]:
                self.settings["link"] = "Whole chain"
            self._solve()  # the grasp point moved, so the old solve no longer applies
            self._show_iteration(0)
        elif t == "solve":
            if msg.get("random_start"):
                self._set_q(kc.random_q(arm, self.rng))
            self._solve()
            self._show_iteration(0)
            self.playing, self._play_pos = True, 0.0
        elif t == "goal_to_gripper":
            self.goal = kc.fk(arm, self.q)
        elif t == "set_goal":
            p = np.asarray(msg["pose"], dtype=float)  # x y z qw qx qy qz
            self.goal = kc.make_T(kc.quat_to_R(p[3:7] / np.linalg.norm(p[3:7])), p[:3])
            if self.settings["live_solve"]:
                self.playing = False
                self._solve()
                self._show_iteration(len(self.trace.steps) - 1)
        elif t == "play":
            self._play(str(msg.get("action")))
        elif t == "set_iteration":
            self.playing = False
            self._show_iteration(int(msg["i"]))
        elif t == "set":
            if not self._set(str(msg["key"]), msg["value"]):
                return
        else:
            # A page newer than this server sends actions it doesn't know: say so instead of dropping them silently.
            eventlog.log("console", f"ignored '{t}': this console server predates it; restart the server", "warn")
            return
        self._dirty = True

    def _rerun_intent(self, msg: dict) -> None:
        """Re-run a recorded rollout on the arm (rerun.py). Every message names the rollout, scope and chunk, so
        the first click on a new one loads it; the arm only moves on to_start, play, return and step."""
        r = self.rerun
        action = str(msg.get("action"))
        if msg.get("run"):
            run, scope = str(msg["run"]), str(msg.get("scope") or "run")
            chunk = None if msg.get("chunk") is None else int(msg["chunk"])
            current = r.path and (r.path.run, r.path.scope, r.path.chunk) == (run, scope, chunk)
            if not current:
                try:
                    if run not in self._rollouts:
                        self._rollouts = {run: rerun.load_rollout(run)}  # keep one: they are a few MB each
                    if not r.load(rerun.path_from_rollout(self._rollouts[run], run, scope, chunk)):
                        return
                except (OSError, ValueError, KeyError) as exc:
                    r._say(f"Could not load {run}: {exc}", "fault")
                    return
        if action == "to_start":
            r.to_start(float(self.settings["speed"]))
        elif action == "play":
            r.play()
        elif action == "pause":
            r.pause()
        elif action == "return":
            r.return_to_pause()
        elif action == "step":
            r.step(1 if int(msg.get("delta", 1)) > 0 else -1)
        elif action == "speed":
            r.set_speed(str(msg.get("value")))
        elif action == "on_pause":
            r.set_on_pause(str(msg.get("value")))

    def _arm_intent(self, t: str, msg: dict) -> None:
        link, n = self.link, self.arm.n
        if t == "connect":
            addr = str(msg.get("addr") or self.settings["bridge"]).strip()
            self.settings["bridge"] = addr
            host, _, port = addr.partition(":")
            link.connect(host or "127.0.0.1", int(port or 11400))
        elif t == "disconnect":
            link.disconnect()
        elif t == "arm":
            link.arm()
        elif t == "hold":
            link.hold()
        elif t == "sync":
            measured = self._measured()
            if measured is not None:
                self.playing = False
                self._set_q(measured[:n])
                if len(measured) > n:
                    self.opening = int(round(float(np.clip(measured[n], 0, 1)) * 100))
        elif t == "send":
            # An IK replay in progress is not a pose anyone chose; an unconverged solve is not one to send.
            if self.playing:
                link._say("IK playback is running. Wait for it to finish, then Send.", "warn")
                return
            final = self.trace.steps[-1].q
            if not self.trace.converged and np.abs(final - self.q).max() < 1e-9:
                link._say("This IK solve did not converge. Move the goal or the start pose and solve again.", "fault")
                return
            link.send(self._ghost7(), float(self.settings["speed"]), bool(self.settings["send_gripper"]))

    def stop(self) -> bool:
        """Disarm now: the arm holds its last target. Called straight from the server, not queued for a tick."""
        return self.link.disarm()

    def _ghost7(self) -> np.ndarray:
        """The edited pose in bridge units: six joints in radians, then the gripper 0..1."""
        return np.r_[self.q, self.opening / 100.0]

    def start_pose(self) -> tuple:
        """(joints then gripper 0..1, "arm" or "model"): where a rollout made now would start (episodes.py).
        Connected: the pose the bridge holds the arm at, its target (disarmed, that follows the measured joints;
        armed, the measured ones hang a little under it). Otherwise the model's pose, as the sliders have it."""
        st, n = self.link.snapshot(), self.arm.n
        if st.connected:
            for q in (st.target, st.joint_pos):
                if q is not None and len(q) > n:
                    return np.asarray(q, dtype=float).copy(), "arm"
        return self._ghost7(), "model"

    def _measured(self) -> Optional[np.ndarray]:
        """The real arm's joint positions (bridge units) while connected, else None."""
        st = self.link.snapshot()
        if not st.connected or st.joint_pos is None or len(st.joint_pos) < self.arm.n:
            return None
        return st.joint_pos

    def _set(self, key: str, value) -> bool:
        s = self.settings
        if key in ("explain", "show_frames", "show_axes", "show_path", "show_goal", "show_jac", "live_solve"):
            s[key] = bool(value)
        elif key == "link":
            s[key] = str(value)
        elif key == "phone_on":
            s[key] = bool(value)
            self._apply_phone()
            st = self.link.snapshot()  # the bridge's gravity feedforward follows the same switch
            if st.connected and st.payload is not None and bool(st.payload["phone_on"]) != s[key]:
                self.link.set_payload(phone_on=s[key])
        elif key == "speed":
            s[key] = float(np.clip(float(value), SPEED_MIN, SPEED_MAX))
        elif key == "send_gripper":
            s[key] = bool(value)
        elif key == "record_button":
            s[key] = 1 if int(value) else 0
        elif key == "bridge":
            s[key] = str(value).strip()
        elif key == "gain":
            gain = float(np.clip(float(value), MIN_STEP_SIZE, 1.0))
            if abs(gain - s["gain"]) < 1e-9:
                return False
            s["gain"] = gain
            # The same problem again (same start, same goal) at the new step size, replayed from the start.
            self._set_q(self.trace.steps[0].q)
            self._solve()
            self._show_iteration(0)
            self.playing, self._play_pos = True, 0.0
        elif key == "payload_kg":
            s[key] = float(np.clip(float(value), 0.0, PAYLOAD_MAX_KG))
        elif key == "handheld" and value in HANDHELD_MODES:
            s[key] = value
        elif key == "handheld_opacity":
            s[key] = float(np.clip(float(value), 0.2, 1.0))
        elif key == "code" and value in CODE_SOURCES:
            s[key] = value
        else:
            return False
        return True

    def _set_q(self, q: np.ndarray) -> None:
        self.q = np.clip(np.asarray(q, dtype=float), self.arm.lower, self.arm.upper)

    # --------------------------------------------------------------- IK

    def _solve(self) -> None:
        gain = self.settings["gain"]
        # Smaller steps need proportionally more of them, so scale i2rt's budget of 200.
        max_iters = min(int(np.ceil(I2RT_MAX_ITERS / gain)), MAX_ITERS_CAP)
        self.trace = kc.solve_ik_trace(self.arm, self.goal, self.q, gain=gain, max_iters=max_iters)

    def _show_iteration(self, idx: int) -> None:
        self.play_idx = int(np.clip(idx, 0, len(self.trace.steps) - 1))
        self._set_q(self.trace.steps[self.play_idx].q)

    def _play(self, action: str) -> None:
        last = len(self.trace.steps) - 1
        if action == "restart":
            self.playing = False
            self._show_iteration(0)
        elif action == "back":
            self.playing = False
            self._show_iteration(self.play_idx - 1)
        elif action == "next":
            self.playing = False
            self._show_iteration(self.play_idx + 1)
        elif action == "play":
            if self.play_idx >= last:
                self._show_iteration(0)
            self.playing, self._play_pos = True, float(self.play_idx)
        elif action == "pause":
            self.playing = False

    def _advance_playback(self) -> None:
        """A full replay takes about PLAYBACK_SECONDS: several iterations per tick for long traces, but never
        slower than MIN_PLAY_RATE for short ones."""
        last = len(self.trace.steps) - 1
        rate = max(self.trace.iterations / (PLAYBACK_SECONDS * TICK_HZ), MIN_PLAY_RATE)
        self._play_pos = min(self._play_pos + rate, float(last))
        if int(self._play_pos) > self.play_idx:
            self._show_iteration(int(self._play_pos))
            self._dirty = True
        if self.play_idx >= last:
            self.playing = False
            self._dirty = True

    # ------------------------------------------------------------- views

    def _handheld_state(self) -> tuple:
        """(handheld model or None, its tool points, the arm's tool points) for the current end effector."""
        urdf = hh.HANDHELD_FOR.get(self.arm.end_effector)
        arm_points = hh.arm_tool_points(self.arm, self.q) if urdf else None
        if arm_points is None:
            return None, None, None
        model = hh.load(urdf)
        closing = hh.closing_for_gap(model, arm_points.finger_gap)
        return model, hh.handheld_tool_points(model, closing), arm_points

    def _compute(self) -> dict:
        arm, q, s = self.arm, self.q, self.settings
        arm.set_opening(self.opening / 100.0)
        arm.set_q(q)
        chain = kc.fk_chain(arm, q)
        gap = float(np.abs(chain[-1].T_world - kc.fk_mujoco(arm, q)).max())
        jac = kc.jacobian_summary(arm, q)
        payload = s["payload_kg"]
        tau_arm = kc.gravity_torques(arm, q)
        tau_total = kc.gravity_torques(arm, q, payload)
        M = kc.mass_matrix(arm, q)
        model, hand_points, arm_points = self._handheld_state()

        handheld_scene = None
        if model is not None and s["handheld"] != "hidden":
            T_grip = hh.arm_site_pose(arm, "grip_frame")
            if s["handheld"] == "beside":
                T_grip = T_grip @ kc.make_T(np.eye(3), np.array([HANDHELD_BESIDE_M, 0.0, 0.0]))
            closing = hh.closing_for_gap(model, arm_points.finger_gap)
            handheld_scene = {
                "urdf": model.urdf_name,
                "mesh_rev": meshes.MESH_REV,
                "parts": [views.pose(T) for T in hh.part_poses(model, closing, T_grip)],
                "opacity": s["handheld_opacity"],
            }

        # Everything above may have posed the model elsewhere: put it back for the scene.
        key = s["end_effector"]
        geoms = self._mesh_geoms(key)
        measured = self._measured()
        ghost = None
        if measured is not None:
            # Connected: the solid arm is the real one; the pose being edited is the ghost.
            arm.set_opening(self.opening / 100.0)
            arm.set_q(q)
            ghost = meshes.geom_poses(arm, geoms)
            n = arm.n
            opening = float(np.clip(measured[n], 0.0, 1.0)) if len(measured) > n else self.opening / 100.0
            arm.set_opening(opening)
            arm.set_q(measured[:n])
            solid = meshes.geom_poses(arm, geoms)
        leader = self._leader_q()
        leader_poses = leader_flange = None
        if leader is not None:
            # The leader arm, drawn as its own ghost: the arm's links only. The leader carries the teaching handle,
            # not this end effector, so no gripper, fingers, mount or phone; a triad at its flange shows J6.
            arm.set_opening(float(np.clip(leader[arm.n], 0.0, 1.0)) if len(leader) > arm.n else 1.0)
            arm.set_q(leader[: arm.n])
            leader_poses = [p if g.body in LEADER_BODIES else None for p, g in zip(meshes.geom_poses(arm, geoms), geoms)]
            b = arm.model.body("gripper").id
            leader_flange = [*map(float, arm.data.xpos[b]), *map(float, arm.data.xquat[b])]
        arm.set_opening(self.opening / 100.0)
        arm.set_q(q)
        if measured is None:
            solid = meshes.geom_poses(arm, geoms)
        self._measured_drawn = None if measured is None else measured.copy()
        self._leader_drawn = None if leader is None else leader.copy()
        d = arm.data
        anchors = np.array([d.xanchor[j] for j in arm.joint_ids])
        axes = np.array([d.xaxis[j] for j in arm.joint_ids])
        p_grasp = chain[-1].T_world[:3, 3]
        tips = p_grasp[None, :] + JACOBIAN_ARROW_S * jac.J[:3].T
        fn = CODE_SOURCES[s["code"]]
        return {
            "meta": {**views.arm_meta(arm), "end_effectors": self.end_effectors},
            "settings": dict(s),
            "pose": {"deg": np.degrees(q).round(6).tolist(), "opening": self.opening},
            "fk": views.fk(arm, chain, s["link"], gap),
            "ik": views.ik(arm, self.trace, self.play_idx, self.goal, q, self.playing),
            "jac": views.jacobian(jac),
            "dyn": views.dynamics(arm, tau_arm, tau_total, payload, M),
            "handheld": views.handheld(arm_points, hand_points, model.urdf_name if model else ""),
            "code": {
                "functions": list(CODE_SOURCES),
                "source": inspect.getsource(fn),
                "live": views.code_live(arm, q, self.goal, self.trace),
            },
            "scene": {
                "variant": key,
                "mesh_rev": meshes.MESH_REV,
                "geoms": [{"g": i.geom, "finish": i.finish, "shell": i.shell, "phone": i.phone} for i in geoms],
                "solid": solid,
                "ghost": ghost,
                "leader": leader_poses,
                "leader_flange": leader_flange,
                "grasp": views.pose(chain[-1].T_world),
                "link_frames": [views.pose(c.T_world) for c in chain],
                "joint_axes": [
                    {"from": (a - JOINT_AXIS_HALF_M * x).round(6).tolist(),
                     "to": (a + JOINT_AXIS_HALF_M * x).round(6).tolist()}
                    for a, x in zip(anchors, axes)
                ],
                "goal": views.pose(self.goal),
                "ik_path": [views._v(st.T[:3, 3]) for st in self.trace.steps],
                "jac_arrows": [{"from": views._v(p_grasp), "to": views._v(t)} for t in tips],
                "handheld": handheld_scene,
            },
        }

    def _compute_slow(self) -> dict:
        """The Arm, Control and Bridge panels: link state that changes on its own, refreshed at 10 Hz."""
        st = self.link.snapshot()
        self._follow_bridge_phone(st)
        n = st.n or (self.arm.n + 1)
        ghost = self._ghost7()[:n]
        plan = self.link.plan(ghost, float(self.settings["speed"]), bool(self.settings["send_gripper"])) if st.connected else None
        out = {"arm": views.arm(st, ghost, plan, self.arm.n), "control": self._control(st), "rerun": self.rerun.view(),
               "camera": self._camera(), "teleop": self._teleop(st), "policy": self._policy(),
               "server": self._server(), "activity": self._activity(), "recording": self.recorder.view()}
        out["bridgectl"] = self.bridge_ctl.state() if self.bridge_ctl is not None else None
        out["gravcal"] = self.gravcal.view(st)
        return out

    def _server(self) -> dict:
        """When this server started, whether its code is older than the files on disk, whether a --reload supervisor
        will restart it, and the web build it serves (pages reload when that changes). Checked once a second."""
        now = time.monotonic()
        if now - self._server_checked > 1.0:
            self._server_checked = now
            changed = sorted(p.name for p, t in _code_mtimes().items() if t > self._code.get(p, 0.0) + 0.5)
            try:
                web = WEB_INDEX.stat().st_mtime
            except OSError:
                web = 0.0
            self._server_view = {"started": self._started, "stale": bool(changed), "changed": changed,
                                 "reload": bool(os.environ.get("YAM_CONSOLE_RELOAD")), "web_build": web}
        return self._server_view

    def health(self) -> dict:
        """Is the arm doing anything a restart would cut short? A restart disconnects, and disconnecting disarms."""
        st = self.link.snapshot()
        busy = st.connected and (st.armed or st.teleop)
        return {"ok": True, "armed": bool(st.connected and st.armed), "teleop": bool(st.teleop),
                "rerun": self.rerun.status, "safe_to_restart": not busy}

    def _activity(self) -> dict:
        """The newest event-log entries (eventlog.py): every command the console ran and how it went."""
        seq, entries = eventlog.recent(150)
        return {"seq": seq, "entries": entries}

    def _recorder_model(self) -> tuple:
        """(end effector, q7 -> (geom poses, grip frame)) for the recorder's FK, on a model of its own: the
        recorder runs on its own thread, and posing the session's model there would move the UI's arm."""
        key = self.settings["end_effector"]
        with self._rec_lock:
            if self._rec_model is None or self._rec_model[0] != key:
                from yam_console import demo_recorder

                self._rec_model = (key, demo_recorder.make_fk(self._load(key)))
            return self._rec_model

    def _handle_buttons(self) -> None:
        """The teaching handle's short presses while teleop is on (the bridge counts them) drive the recorder: the
        record button starts and stops, the other pauses and resumes."""
        st = self.link.snapshot()
        presses = st.teleop_presses if st.connected else None
        if presses is None:
            self._presses_seen = None
            return
        if self._presses_seen is None or len(self._presses_seen) != len(presses):
            self._presses_seen = list(presses)
            return
        rec = int(self.settings["record_button"])
        for i, (now, seen) in enumerate(zip(presses, self._presses_seen)):
            for _ in range(max(0, now - seen)):
                r = self.recorder
                if i == rec:
                    r.start() if r.status == "idle" else r.stop()
                else:
                    r.pause() if r.status == "recording" else r.resume()
        self._presses_seen = list(presses)

    def _leader_q(self) -> Optional[np.ndarray]:
        """The leader arm's 6 joints + handle gripper while connected to a bridge with one, else None."""
        st = self.link.snapshot()
        return st.leader_pos.copy() if (st.connected and st.leader_pos is not None) else None

    def _drive_sim_leader(self) -> None:
        """On a bridge with a simulated leader, the pose being edited here (sliders, IK goal) is the leader's."""
        st = self.link.snapshot()
        info = (st.info or {}).get("leader") if st.connected else None
        if not info or not info.get("sim"):
            self._sim_leader_sent = None
            return
        q = self._ghost7()
        if self._sim_leader_sent is None or np.abs(q - self._sim_leader_sent).max() > 1e-6 or self._ticks % 15 == 0:
            self.link.set_sim_leader(q)
            self._sim_leader_sent = q.copy()

    def _teleop(self, st) -> dict:
        """The Teleop tab: the leader arm, whether the follower is under it, and leader against follower per joint."""
        info = (st.info or {}).get("leader") if st.connected else None
        joints = []
        if st.leader_pos is not None and st.joint_pos is not None:
            n = self.arm.n
            for i in range(min(len(st.leader_pos), len(st.joint_pos))):
                grip = i >= n
                scale = 100.0 if grip else float(np.degrees(1.0))
                lead, follow = float(st.leader_pos[i]) * scale, float(st.joint_pos[i]) * scale
                joints.append({"label": "Gripper" if grip else f"J{i + 1}", "gripper": grip,
                               "leader": lead, "follower": follow, "gap": lead - follow})
        return {
            "available": info is not None,
            "sim": bool(info.get("sim")) if info else False,
            "channel": info.get("channel") if info else None,
            "error": (info or {}).get("error") or "",
            "connected": st.connected,
            "armed": st.armed,
            "teleop": st.teleop,
            "engaging": st.engaging,
            "reason": st.teleop_reason,
            "age_ms": st.leader_age_ms,
            "buttons": [] if st.leader_buttons is None else [float(b) for b in st.leader_buttons],
            "joints": joints,
        }

    def _camera(self) -> dict:
        """The live cameras pushing to the telemetry hub (bridge/camera_stream.py, or a policy runner): enough for the
        browser to fetch the newest frame from /api/camera/<name>.jpg when ``seq`` changes."""
        hub = self.telemetry
        launcher = self.camera_launcher.view()
        if hub is None:
            return {"listening": False, "port": 0, "error": "telemetry off", "cameras": [], "launcher": launcher}
        snap = hub.snapshot()
        now = time.monotonic()
        cams = []
        for name, f in sorted(snap.frames.items()):
            st = snap.cameras.get(name)
            cams.append({"name": name, "fps": round(st.fps, 1) if st else 0.0, "age_ms": round((now - f.t_recv) * 1e3),
                         "width": f.width, "height": f.height, "obs_step": f.obs_step, "seq": st.count if st else 0})
        return {"listening": snap.listening, "port": snap.port, "error": snap.error, "cameras": cams, "launcher": launcher}

    def _policy(self) -> dict:
        """The limit a running policy last reported being stopped by (the table, its reach sphere, IK), for the
        banner under the status bar. Policy runners send it with each chunk (bridge/telemetry_client.py); it is shown
        while chunks keep reporting it and for LIMIT_SHOW_S after, and logged once when it starts and when it ends."""
        hub = self.telemetry
        snap = hub.snapshot() if hub is not None else None
        limit = None
        if snap is not None and snap.limit is not None and time.monotonic() - snap.limit_t < LIMIT_SHOW_S:
            limit = snap.limit
        kind = None if limit is None else str(limit.get("kind", "limit"))
        if kind != self._policy_limit_kind:
            if limit is not None:
                eventlog.log("policy", str(limit.get("text") or f"{kind} limit reached"), "error" if kind == "table" else "warn")
            else:
                # The newest chunk still reported it: the limit did not clear, the chunks stopped coming.
                stopped = not snap or not snap.chunks or snap.chunks[-1].limit is not None
                eventlog.log("policy", f"no chunk for {LIMIT_SHOW_S:.0f} s: the policy stopped while at the {self._policy_limit_kind} limit"
                             if stopped else f"{self._policy_limit_kind} limit no longer reached")
            self._policy_limit_kind = kind
        return {"limit": limit, "limit_count": snap.limit_count if snap is not None else 0}

    def camera_jpeg(self, name: str) -> Optional[bytes]:
        """The newest frame from camera ``name``, or None."""
        if self.telemetry is None:
            return None
        f = self.telemetry.snapshot().frames.get(name)
        return None if f is None else f.jpeg

    def _follow_bridge_phone(self, st) -> None:
        """Follow the bridge's phone switch when it changes there (a --no-phone start, another console)."""
        if st.connected and st.payload is not None:
            on = bool(st.payload["phone_on"])
            if on != self._bridge_phone_seen:
                self._bridge_phone_seen = on
                if self.settings["phone_on"] != on:
                    self.settings["phone_on"] = on
                    self._apply_phone()
                    self._dirty = True
        elif not st.connected:
            self._bridge_phone_seen = None

    def _control(self, st) -> dict:
        n = self.arm.n
        measured = self._measured()
        q = measured[:n] if measured is not None else self.q
        gains = (st.info or {}).get("gains") or {}
        g = views.YAM_V1_GAINS
        kp = np.asarray(gains.get("kp", g["kp"]), dtype=float)[:n]
        kd = np.asarray(gains.get("kd", g["kd"]), dtype=float)[:n]
        factor = np.asarray(gains.get("gravity_comp_factor", g["gravity_comp_factor"]), dtype=float)[:n]
        needed = kc.gravity_torques(self.arm, q)
        inertia = np.diag(kc.mass_matrix(self.arm, q))
        applied_live = st.connected and st.gravity_ff is not None and len(st.gravity_ff) >= n
        applied = st.gravity_ff[:n] if applied_live else factor * kc.gravity_torques(self._get_arm("stock"), q)
        self.arm.set_opening(self.opening / 100.0)
        self.arm.set_q(self.q)  # the calls above posed the model; put it back
        track = (st.target - st.joint_pos)[:n] if (st.connected and st.target is not None and st.joint_pos is not None) else None
        i2rt_model = dict((st.info or {}).get("gravity_model") or {}, payload=st.payload) if (st.connected and st.payload is not None) else None
        return views.control(kp, kd, inertia, needed, applied, applied_live, "kp" in gains, track, i2rt_model)

    def _patch(self, view: dict) -> dict:
        patch = {}
        for k, v in view.items():
            text = json.dumps(v, separators=(",", ":"), default=views.jsonable)
            if self._sent.get(k) != text:
                self._sent[k] = text
                patch[k] = v
        return patch

    def tick(self) -> dict:
        """Apply queued intents, advance IK playback, follow the real arm; return each view key that changed."""
        while True:
            try:
                self._apply(self._intents.get_nowait())
            except queue.Empty:
                break
        self._ticks += 1
        self.rerun.update()
        if self.playing:
            self._advance_playback()
        self._drive_sim_leader()
        self._handle_buttons()
        # The real arm (or the leader) moved, or the link came or went, without anything else changing?
        for now, drawn in ((self._measured(), self._measured_drawn), (self._leader_q(), self._leader_drawn)):
            if (now is None) != (drawn is None) or (now is not None and np.abs(now - drawn).max() > MIRROR_EPS):
                self._dirty = True
        slow = self._compute_slow() if (self._dirty or self._ticks % SLOW_EVERY == 0) else {}
        view = {}
        if self._dirty:
            self._dirty = False
            view = self._compute()
        view.update(slow)
        if not view:
            return {}
        patch = self._patch(view)
        with self._lock:
            self._view.update(view)
        return patch

    def view(self) -> dict:
        """Everything a newly connected browser needs, as of the last tick."""
        with self._lock:
            return dict(self._view)
