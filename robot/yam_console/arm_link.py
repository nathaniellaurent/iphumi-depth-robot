"""The console's link to the real arm: a client of ``bridge/yam_bridge_server.py``.

The console never opens CAN. It reads the arm through the bridge's ``state()`` and moves it by turning a goal
pose into a smooth joint trajectory and submitting that with ``submit_chunk``, so every command passes the same
joint-limit clip, rate limit, jump check and watchdog as a policy's chunks.

    link = ArmLink("127.0.0.1", 11400)   # the bridge on this Mac (real arms or --sim)
    link.connect()
    link.arm()
    link.send(q_goal, speed=0.25)        # q_goal: one value per bridge DOF (6 joints + gripper)
    link.disarm()

A background thread polls ``state()`` at POLL_HZ. That both mirrors the arm into the UI and is the heartbeat the
bridge's watchdog expects: if the console stops polling, the bridge disarms itself after --client-timeout.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from yam_console import eventlog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bridge"))

POLL_HZ = 20.0
MIN_MOVE_S = 0.4  # shortest Send, however small the move
MIN_JERK_PEAK = 1.875  # peak speed of a minimum-jerk move = 1.875 × distance / duration
IDLE_DISARM_S = 300.0  # armed with no Send and no input for this long → disarm


def min_jerk(q0: np.ndarray, q1: np.ndarray, n: int) -> np.ndarray:
    """n samples from q0 to q1 (both included) along a minimum-jerk path: zero speed and acceleration at both ends."""
    tau = np.linspace(0.0, 1.0, max(n, 2))[:, None]
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    return q0[None, :] + (q1 - q0)[None, :] * s


def move_duration(delta: np.ndarray, speed: np.ndarray) -> float:
    """Seconds for a minimum-jerk move whose peak speed on every DOF stays at or under ``speed``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        per_dof = np.where(speed > 0, MIN_JERK_PEAK * np.abs(delta) / speed, 0.0)
    return float(max(per_dof.max(initial=0.0), MIN_MOVE_S))


@dataclass
class LinkState:
    connected: bool = False
    host: str = ""
    info: dict = field(default_factory=dict)
    armed: bool = False
    step: int = 0
    joint_pos: Optional[np.ndarray] = None
    target: Optional[np.ndarray] = None
    plan_start: int = 0
    plan_end: Optional[int] = None
    rtt_ms: float = 0.0
    error: str = ""  # last connection error, "" when healthy
    message: str = ""  # last command result, for the panel
    message_level: str = "dim"  # dim | ok | warn | fault
    foreign_plan: bool = False  # the bridge is playing a chunk this console did not send
    robot_ok: bool = True  # False once the bridge's motor loop has died (a motor stopped answering, say)
    fault: str = ""  # why, as the bridge recorded it
    effort: Optional[np.ndarray] = None  # measured joint torques, Nm (bridge state())
    gravity_ff: Optional[np.ndarray] = None  # gravity feedforward i2rt adds, Nm
    payload: Optional[dict] = None  # the bridge's gravity-model payload (phone_on, phone_kg, object_kg); None = stock
    teleop: bool = False  # the follower is under the leader arm
    engaging: bool = False  # ... still ramping to it
    teleop_reason: str = ""  # why teleop last stopped
    leader_pos: Optional[np.ndarray] = None  # the leader's 6 joints + handle gripper, None without a leader
    leader_buttons: Optional[np.ndarray] = None
    leader_age_ms: Optional[float] = None
    button_presses: Optional[list] = None  # the handle's short presses so far, per button (the bridge counts them)
    button_holds: Optional[list] = None  # ... and its holds
    teleop_presses: Optional[list] = None  # short presses made while teleop was on (the recording controls)

    @property
    def moving(self) -> bool:
        return self.plan_end is not None and self.step < self.plan_end

    @property
    def sim(self) -> Optional[bool]:
        return self.info.get("sim")

    @property
    def n(self) -> int:
        return int(self.info.get("num_dofs", 0))

    @property
    def gripper_index(self) -> Optional[int]:
        return self.info.get("gripper_index")


class ArmLink:
    def __init__(self, host: str = "127.0.0.1", port: int = 11400, timeout: float = 1.0) -> None:
        self.host, self.port, self.timeout = host, port, timeout
        self._client = None
        self._lock = threading.Lock()  # one RPC at a time; also guards _state
        self._state = LinkState()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._own_starts: set = set()  # start_step of every chunk this console submitted
        self.last_input = time.monotonic()
        self._changes = eventlog.Changes()  # the poll logs what changed

    # ------------------------------------------------------------- connection

    def connect(self, host: Optional[str] = None, port: Optional[int] = None) -> LinkState:
        self.disconnect()
        if host:
            self.host = host
        if port:
            self.port = int(port)
        from yam_bridge_client import YamBridge

        client = None
        try:
            client = YamBridge(self.host, self.port, timeout=self.timeout)
            info = client.info()
        except Exception as exc:  # portal raises its own types; any failure means "not connected"
            if client is not None:
                try:
                    client.close()  # stop portal's reconnect thread
                except Exception:
                    pass
            with self._lock:
                self._state = LinkState(host=f"{self.host}:{self.port}", error=_short(exc))
            return self.snapshot()
        with self._lock:
            self._client = client
            self._state = LinkState(connected=True, host=f"{self.host}:{self.port}", info=dict(info))
            self._own_starts.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, name="arm-link-poll", daemon=True)
        self._thread.start()
        self._say("Connected. Mirroring the arm; nothing is sent until you Arm.", "dim")
        return self.snapshot()

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        with self._lock:
            client, self._client = self._client, None
            if client is not None and self._state.armed:
                try:
                    client.disarm()
                except Exception:
                    pass
            self._state = LinkState(host=self._state.host)
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    def snapshot(self) -> LinkState:
        with self._lock:
            s = self._state
            return LinkState(**{k: getattr(s, k) for k in s.__dataclass_fields__})

    def _poll(self) -> None:
        period = 1.0 / POLL_HZ
        while not self._stop.is_set():
            t0 = time.perf_counter()
            with self._lock:
                client = self._client
                if client is None:
                    return
                try:
                    st = client.state()
                    rtt = (time.perf_counter() - t0) * 1e3
                    s = self._state
                    s.armed = bool(st["armed"])
                    s.step = int(st["step"])
                    s.joint_pos = np.asarray(st["joint_pos"], dtype=float)
                    s.target = np.asarray(st["target"], dtype=float)
                    s.plan_start = int(st["plan_start"])
                    s.plan_end = None if st["plan_end"] is None else int(st["plan_end"])
                    s.rtt_ms = 0.8 * s.rtt_ms + 0.2 * rtt if s.rtt_ms else rtt
                    s.error = ""
                    s.foreign_plan = s.moving and s.plan_start not in self._own_starts
                    s.robot_ok = bool(st.get("robot_ok", True))
                    s.fault = str(st.get("fault") or "")
                    s.effort = None if st.get("effort") is None else np.asarray(st["effort"], dtype=float)
                    s.gravity_ff = None if st.get("gravity_ff") is None else np.asarray(st["gravity_ff"], dtype=float)
                    s.teleop = bool(st.get("teleop", False))
                    s.engaging = bool(st.get("engaging", False))
                    s.teleop_reason = str(st.get("teleop_reason") or "")
                    lp = st.get("leader_pos")
                    s.leader_pos = None if lp is None else np.asarray(lp, dtype=float)
                    lb = st.get("leader_buttons")
                    s.leader_buttons = None if lb is None else np.asarray(lb, dtype=float)
                    s.leader_age_ms = None if st.get("leader_age_ms") is None else float(st["leader_age_ms"])
                    bp, bh = st.get("button_presses"), st.get("button_holds")
                    s.button_presses = None if bp is None else [int(x) for x in bp]
                    s.button_holds = None if bh is None else [int(x) for x in bh]
                    tp = st.get("teleop_presses")
                    s.teleop_presses = None if tp is None else [int(x) for x in tp]
                    p = st.get("payload")
                    s.payload = None if p is None else {k: (bool(v) if k == "phone_on" else float(v)) for k, v in p.items()}
                except Exception as exc:
                    self._state.error = _short(exc)
                self._log_changes(self._state)
            # Idle guard: an armed console nobody is using lets go.
            s = self.snapshot()
            if s.armed and not s.moving and time.monotonic() - self.last_input > IDLE_DISARM_S:
                self.disarm()
                self._say(f"Disarmed after {IDLE_DISARM_S / 60:.0f} min idle.", "warn")
            self._stop.wait(max(0.0, period - (time.perf_counter() - t0)))

    def _log_changes(self, s) -> None:
        """The bridge's own view, logged when it changes: armed (a bridge-side safety stop shows up here),
        the robot stopping, and the bridge going quiet."""
        c = self._changes
        if c.changed("error", s.error):
            eventlog.log("bridge", f"not answering: {s.error}" if s.error else "answering again",
                         "error" if s.error and s.armed else ("warn" if s.error else "info"))
        if s.error:
            return
        if c.changed("armed", s.armed):
            eventlog.log("bridge", f"{'armed' if s.armed else 'disarmed'} at step {s.step}")
        if c.changed("robot_ok", (s.robot_ok, s.fault)):
            eventlog.log("bridge", "robot ok" if s.robot_ok else f"ROBOT STOPPED: {s.fault or 'motor loop not running'}",
                         "info" if s.robot_ok else "error")

    # --------------------------------------------------------------- commands

    def _call(self, name: str, *args):
        with self._lock:
            if self._client is None:
                raise RuntimeError("not connected")
            return getattr(self._client, name)(*args)

    def _say(self, text: str, level: str = "dim") -> None:
        eventlog.log("arm", text, {"fault": "error", "warn": "warn"}.get(level, "info"))
        with self._lock:
            self._state.message, self._state.message_level = text, level

    def touch(self) -> None:
        """Note user activity (keeps the idle guard from disarming)."""
        self.last_input = time.monotonic()

    def arm(self) -> bool:
        self.touch()
        try:
            r = self._call("arm")
        except Exception as exc:
            self._say(f"Arm failed: {_short(exc)}", "fault")
            return False
        if r.get("refused"):
            self._say(f"Arm refused: {r['refused']}", "fault")
            return False
        with self._lock:
            self._state.armed = True
            self._state.target = np.asarray(r["target"], dtype=float)
        self._say(f"Armed at step {r['step']}. Holding the current pose.", "ok")
        return True

    def set_payload(self, phone_on: Optional[bool] = None, phone_kg: Optional[float] = None,
                    object_kg: Optional[float] = None) -> bool:
        """Tell the bridge's gravity model what the arm carries (see bridge/gravity_model.py)."""
        self.touch()
        try:
            r = self._call("set_payload", phone_on, phone_kg, object_kg)
        except Exception as exc:
            self._say(f"Payload change failed: {_short(exc)}", "fault")
            return False
        if r.get("refused"):
            self._say(f"Payload not changed: {r['refused']}", "warn")
            return False
        p = r["payload"]
        phone = f"phone on ({float(p['phone_kg']) * 1e3:.0f} g)" if bool(p["phone_on"]) else "phone off"
        obj = f", holding {float(p['object_kg']) * 1e3:.0f} g" if float(p["object_kg"]) > 0 else ""
        self._say(f"Gravity feedforward now models the {phone}{obj}.", "ok")
        return True

    def disarm(self) -> bool:
        try:
            r = self._call("disarm")
        except Exception as exc:
            self._say(f"Stop failed: {_short(exc)}. Use the power switch.", "fault")
            return False
        with self._lock:
            self._state.armed = False
        self._say(f"Stopped at step {r['step']}. Holding the last target.", "warn")
        return True

    def plan(self, q_goal: np.ndarray, speed: float, include_gripper: bool, gripper_speed: float = 0.5):
        """(trajectory, duration s, delta) from the bridge's current target to ``q_goal``; None if not connected."""
        s = self.snapshot()
        if not s.connected or s.target is None:
            return None
        q0 = s.target.copy()
        q1 = np.asarray(q_goal, dtype=float).copy()
        gi = s.gripper_index
        speeds = np.full(len(q0), float(speed))
        if gi is not None:
            if include_gripper:
                speeds[gi] = gripper_speed
            else:
                q1[gi] = q0[gi]
        limits = s.info.get("joint_limits")
        if limits is not None:
            limits = np.asarray(limits, dtype=float)
            margin = 1e-3
            k = len(limits)
            q1[:k] = np.clip(q1[:k], limits[:, 0] + margin, limits[:, 1] - margin)
        delta = q1 - q0
        duration = move_duration(delta, speeds)
        hz = float(s.info.get("hz", 20.0))
        traj = min_jerk(q0, q1, int(np.ceil(duration * hz)) + 1)
        return traj, duration, delta

    def send(self, q_goal: np.ndarray, speed: float, include_gripper: bool = False) -> bool:
        """Move to ``q_goal`` (one value per bridge DOF) along a minimum-jerk path at ``speed`` rad/s peak."""
        self.touch()
        s = self.snapshot()
        if not s.connected:
            self._say("Not connected.", "fault")
            return False
        if not s.armed:
            self._say("Arm first.", "warn")
            return False
        if s.foreign_plan:
            self._say("Another client is driving the arm. Not sending.", "fault")
            return False
        planned = self.plan(q_goal, speed, include_gripper)
        if planned is None:
            return False
        traj, duration, delta = planned
        if np.abs(delta).max() < 1e-4:
            self._say("Already there.", "dim")
            return True
        # Action 0 belongs to the step we read; the bridge drops whatever has gone stale on the way.
        try:
            step = int(self._call("state")["step"])
            r = self._call("submit_chunk", step, traj)
        except Exception as exc:
            self._say(f"Send failed: {_short(exc)}", "fault")
            return False
        if not r.get("accepted"):
            extra = {k: v for k, v in r.items() if k not in ("accepted", "reason", "step")}
            self._say(f"Bridge rejected the move: {r.get('reason')} {extra or ''}".strip(), "fault")
            return False
        with self._lock:
            self._own_starts.add(step)
        self._say(f"Sent: {duration:.1f} s, largest joint change {np.degrees(np.abs(delta).max()):.1f}°.", "ok")
        return True

    @property
    def leader_info(self) -> Optional[dict]:
        """The bridge's leader arm ({"channel", "sim", "error"}), or None without one."""
        return (self.snapshot().info or {}).get("leader")

    def teleop(self, on: bool) -> bool:
        """Put the follower under the leader arm (the bridge ramps to it first), or back to holding still."""
        self.touch()
        try:
            r = self._call("teleop", bool(on), 3.0)
        except Exception as exc:
            self._say(f"Teleop failed: {_short(exc)}", "fault")
            return False
        if r.get("refused"):
            self._say(f"Teleop refused: {r['refused']}.", "warn")
            return False
        if on:
            self._say(f"Teleop: {float(r.get('ramp_s', 3.0)):.1f} s ramp to the leader, then it follows.", "ok")
        else:
            self._say("Teleop off: holding where it is.", "ok")
        return True

    def set_sim_leader(self, q: np.ndarray, buttons=None) -> None:
        """Pose the bridge's simulated leader (--sim-leader), and optionally press its buttons. Quiet on failure."""
        try:
            if buttons is None:
                self._call("set_sim_leader", np.asarray(q, dtype=float))
            else:
                self._call("set_sim_leader", np.asarray(q, dtype=float), np.asarray(buttons, dtype=float))
        except Exception:
            pass

    def bridge_log(self, last_n: int = 0) -> Optional[dict]:
        """The bridge's per-step log (step, desired, target, measured, velocity, teleop, leader), newest last."""
        try:
            return self._call("log", int(last_n))
        except Exception:
            return None

    def bridge_step(self) -> int:
        """The bridge's step counter now (one RPC; the poll's copy can be up to 1 / POLL_HZ old)."""
        return int(self._call("state")["step"])

    def submit(self, start_step: int, traj: np.ndarray, what: str) -> Optional[dict]:
        """Play ``traj`` (one row per bridge step from ``start_step``, one value per DOF) as this console's own plan.

        The same path as Send and Hold: armed only, not over another client's plan, and every row through the
        bridge's clip, rate limit and jump check. Returns the bridge's reply, or None if it was not sent.
        """
        self.touch()
        s = self.snapshot()
        if not (s.connected and s.armed):
            self._say("Arm first.", "warn")
            return None
        if s.foreign_plan:
            self._say(f"Another client is driving the arm. Not sending the {what}.", "fault")
            return None
        try:
            r = self._call("submit_chunk", int(start_step), np.asarray(traj, dtype=float))
        except Exception as exc:
            self._say(f"{what.capitalize()} failed: {_short(exc)}", "fault")
            return None
        if not r.get("accepted"):
            extra = {k: v for k, v in r.items() if k not in ("accepted", "reason", "step")}
            self._say(f"Bridge rejected the {what}: {r.get('reason')} {extra or ''}".strip(), "fault")
            return r
        with self._lock:
            self._own_starts.add(int(start_step))
        return r

    def hold(self) -> bool:
        """Stop where the target is now, without disarming: replace any running move with a still one."""
        self.touch()
        s = self.snapshot()
        if not (s.connected and s.armed) or s.target is None:
            return False
        hz = float(s.info.get("hz", 20.0))
        still = np.repeat(s.target[None, :], int(hz * 0.5), axis=0)  # long enough to survive the network delay
        try:
            step = int(self._call("state")["step"])
            r = self._call("submit_chunk", step, still)
        except Exception as exc:
            self._say(f"Hold failed: {_short(exc)}", "fault")
            return False
        if not r.get("accepted"):
            self._say(f"Bridge rejected the hold: {r.get('reason')}", "fault")
            return False
        with self._lock:
            self._own_starts.add(step)
        self._say("Holding.", "ok")
        return True


def _short(exc: Exception) -> str:
    text = str(exc) or type(exc).__name__
    return text.splitlines()[0][:120]
