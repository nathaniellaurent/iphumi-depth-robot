"""Re-run a recorded trajectory on the real arm, with a pause that slows down along the path.

A rollout (runs/rollouts/<id>.json) records, for every bridge step, the joint targets the bridge played: the
chunk in charge at that step and its action for that step (IK's answer for the pose the policy asked for). This
module plays those targets again through the bridge, the same way Send does (``ArmLink.submit``), so every row
still passes the bridge's joint-limit clip, 1 rad/s rate limit, 0.3 rad jump check and watchdog.

Progress along the path is a number p counted in actions (0 .. N-1, fractional in between); the arm's target is
the path interpolated at p. Each control step p advances by a rate v, in actions per step: 1 replays at the
recorded speed, 0.5 at half (each action takes two control steps, as if the controller ran at half its
frequency), and "fit" the fastest rate that keeps every joint under the bridge's limit, for a path recorded faster
than the arm may move (fit_speed). Every change of v is a ramp of at most ACCEL per step, so the arm never jerks:

  * Play: from rest, ramp up to the chosen speed, and ramp down to stop exactly on the last action.
  * Pause: ramp down to zero from wherever it is. The arm stays on the path and stops a few actions later
    (about 6.5 at full speed, 2 at half: LEAD steps still at speed, then ``stop_ahead``).
  * Return: after a pause, go back along the same path, slowly, to where Pause was pressed. The arm has just
    been there, so this sweeps no new space and needs no new IK.
  * Step: move one action forward or back, slowly (STEP_V), and stop on it.

A replacement plan (Pause, or anything while moving) keeps the old plan's next LEAD steps as its first rows, so
however late it reaches the bridge, the handover is seamless: the rows the bridge drops as stale are the ones it
was already playing.

Nothing here moves the arm by itself: the session calls these methods on the user's clicks, and Stop (disarm) in
the status bar still cuts everything at once.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path as FsPath
from typing import List, Optional

import numpy as np

ROLLOUTS = FsPath(__file__).resolve().parent.parent / "runs" / "rollouts"
SPEEDS = {"half": 0.5, "full": 1.0, "fit": None}  # actions per control step; "fit": as fast as the bridge allows (fit_speed)
ACCEL = 0.1  # actions per step per step: full speed is reached (or left) in 10 steps, 0.5 s at 20 Hz
RETURN_V, RETURN_ACCEL = 0.25, 0.05  # going back to the pause point: a quarter speed
STEP_V, STEP_ACCEL = 0.08, 0.016  # Back / Next on the arm: one action in about 0.8 s
LEAD = 2  # steps of the running plan kept at the front of a replacement
AT_PATH_RAD = 0.02  # the arm's target counts as on the path within this
SPEED_MARGIN = 0.97  # refuse a plan whose fastest joint is above this share of the bridge's limit
MOVING = ("to_start", "playing", "stopping", "returning", "stepping")


@dataclass
class Path:
    run: str
    scope: str  # "run": every step of the rollout; "chunk": the steps one chunk played
    chunk: Optional[int]
    q: np.ndarray  # [N, dof] joint targets (rad, gripper 0..1), one per recorded bridge step
    step0: int  # rollout step of q[0]
    hz: float
    end_effector: str

    @property
    def n(self) -> int:
        return len(self.q)


def load_rollout(run: str) -> dict:
    if not re.fullmatch(r"[\w.-]+", run):
        raise ValueError(f"bad rollout id {run!r}")
    return json.loads((ROLLOUTS / f"{run}.json").read_text())


def commanded(rollout: dict) -> np.ndarray:
    """[steps, dof]: what the bridge played at each step. The newest landed chunk's action for that step (held at
    its last action if it ran out); before the first chunk lands, where the arm started."""
    if rollout.get("commanded"):  # a recorded demonstration: the bridge's own targets, step by step
        return np.asarray(rollout["commanded"], dtype=float)
    H, chunks = rollout["H"], rollout["chunks"]
    target = np.asarray(rollout["measured"][0], dtype=float)
    out, k = [], -1
    for t in range(rollout["steps"]):
        while k + 1 < len(chunks) and chunks[k + 1]["land_step"] <= t:
            k += 1
        if k >= 0:
            c = chunks[k]
            # row i is the target for step start_step + i (a policy run's first chunk starts after its observation)
            row0 = c.get("start_step", c["obs_step"])
            target = np.asarray(c["q"][min(t - row0, len(c["q"]) - 1)], dtype=float)
        out.append(target)
    return np.array(out)


def path_from_rollout(rollout: dict, run: str, scope: str, chunk: Optional[int] = None) -> Path:
    q = commanded(rollout)
    if scope == "run":
        return Path(run, scope, None, q, 0, float(rollout["hz"]), rollout["end_effector"])
    if scope != "chunk":
        raise ValueError(f"scope must be run or chunk, not {scope!r}")
    ids = [c["id"] for c in rollout["chunks"]]
    if chunk not in ids:
        raise ValueError(f"no chunk {chunk} in {run}")
    k = ids.index(chunk)
    start = rollout["chunks"][k]["land_step"]
    end = rollout["chunks"][k + 1]["land_step"] if k + 1 < len(ids) else rollout["steps"]
    return Path(run, scope, chunk, q[start:end], start, float(rollout["hz"]), rollout["end_effector"])


def sample(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """The path at fractional progress p (actions), joint-space linear between actions, as the bridge plays it."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, len(q) - 1)
    i = np.minimum(np.floor(p).astype(int), len(q) - 2) if len(q) > 1 else np.zeros(len(p), dtype=int)
    f = (p - i)[:, None]
    if len(q) == 1:
        return np.repeat(q[:1], len(p), axis=0)
    return q[i] * (1 - f) + q[i + 1] * f


def _rest_to_rest(dist: float, v_max: float, accel: float) -> List[float]:
    """Speeds, one per step, that cover ``dist`` from rest to rest: up by ``accel`` a step to at most ``v_max``,
    cruise, and down the same way; scaled by a hair so they land exactly on ``dist``."""
    if dist <= 1e-12:
        return []
    up = []
    while not up or up[-1] < v_max - 1e-12:
        up.append(min((len(up) + 1) * accel, v_max))
    ramps = sum(up) + sum(up[:-1])
    if dist >= ramps:  # trapezoid: reaches v_max
        cruise = int(np.ceil((dist - ramps) / v_max - 1e-9))
        vel = up + [v_max] * cruise + up[:-1][::-1]
    else:  # triangle: peak m·accel, covering m² · accel
        m = int(np.ceil(np.sqrt(dist / accel) - 1e-9))
        vel = [min(k * accel, v_max) for k in range(1, m + 1)] + [min(k * accel, v_max) for k in range(m - 1, 0, -1)]
    scale = dist / sum(vel)
    return [v * scale for v in vel]


def profile(p0: float, v0: float, goal: float, v_max: float, accel: float) -> List[float]:
    """Progress after each control step, from p0 moving at v0, to ``goal`` at rest. A moving start first slows to
    rest (at ``accel``); then a rest-to-rest move: speed up at most ``accel`` per step to at most ``v_max``, cruise,
    and slow the same way onto ``goal``. Moving away from the goal, that is a stop and a turn back."""
    out: List[float] = []
    p = float(p0)
    if abs(v0) > 1e-9:
        out = stop_profile(p, v0, accel)
        p = out[-1]
    d = goal - p
    for v in _rest_to_rest(abs(d), v_max, accel):
        p += np.sign(d) * v
        out.append(float(p))
    if out and abs(d) > 1e-12:
        out[-1] = float(goal)
    return out


def stop_profile(p0: float, v0: float, accel: float) -> List[float]:
    """Progress after each step while slowing from v0 to rest at ``accel``: where a pause ends up."""
    out, p, v = [], float(p0), float(v0)
    while abs(v) > 1e-9:
        v = np.sign(v) * max(abs(v) - accel, 0.0)
        p += v
        out.append(p)
    return out


def stop_ahead(v: float, accel: float = ACCEL) -> float:
    """How many actions further a pause at speed v stops: the sum of the slowing ramp."""
    return abs(stop_profile(0.0, v, accel)[-1]) if abs(v) > 1e-9 else 0.0


def too_fast(traj: np.ndarray, step_limit: np.ndarray, gripper_index: Optional[int]) -> Optional[str]:
    """None if every joint stays under the bridge's per-step limit along ``traj``, else why not."""
    if len(traj) < 2:
        return None
    dq = np.abs(np.diff(traj, axis=0))
    lim = np.asarray(step_limit, dtype=float)[: dq.shape[1]] * SPEED_MARGIN
    if gripper_index is not None and gripper_index < dq.shape[1]:
        dq[:, gripper_index] = 0.0
    ratio = (dq / lim).max(axis=0)
    j = int(np.argmax(ratio))
    if ratio[j] <= 1.0:
        return None
    k = int(np.argmax(dq[:, j]))
    return f"J{j + 1} would move {ratio[j] * SPEED_MARGIN:.1f}× the bridge's speed limit (around action {k})"


def fit_speed(q: np.ndarray, step_limit: np.ndarray, gripper_index: Optional[int]) -> float:
    """The playback rate, at most 1 action per step, at which the path's fastest joint just stays under the bridge's
    per-step limit (too_fast's test). A path recorded faster than the arm may move (a handheld demonstration is, by
    two to four times) is then slowed down uniformly along its whole length instead of being refused."""
    if len(q) < 2:
        return 1.0
    dq = np.abs(np.diff(np.asarray(q, dtype=float), axis=0))
    lim = np.asarray(step_limit, dtype=float)[: dq.shape[1]] * SPEED_MARGIN
    if gripper_index is not None and gripper_index < dq.shape[1]:
        dq[:, gripper_index] = 0.0
    ratio = float((dq / lim).max())
    return 1.0 if ratio <= 1.0 else 0.999 / ratio


class Rerun:
    """Plays one Path on the arm through ``link`` (an ArmLink). The session calls ``update`` every tick."""

    def __init__(self, link) -> None:
        self.link = link
        self.path: Optional[Path] = None
        self.status = "idle"  # idle | to_start | ready | playing | stopping | stopped | returning | stepping | done
        self.p: Optional[float] = None  # progress along the path, None until the arm is on it
        self.v = 0.0
        self.speed = "half"
        self.on_pause = "stop"  # "stop": stop ahead; "return": then go back to the pause point
        self.pause_p: Optional[float] = None
        self.message, self.level = "", "dim"
        self._plan: Optional[tuple] = None  # (start_step, progress per step)
        self._to_start: Optional[tuple] = None  # (start_step of the Send to the path's start, time sent)

    # ---------------------------------------------------------------- helpers

    def _say(self, text: str, level: str = "dim") -> None:
        self.message, self.level = text, level

    def _info(self):
        s = self.link.snapshot()
        info = s.info or {}
        hz = float(info.get("hz", 20.0))
        limit = np.asarray(info.get("step_limit", np.full(s.n or 7, 1.0 / hz)), dtype=float)
        return s, limit, info.get("gripper_index")

    def _submit(self, prog: List[float], status: str, what: str) -> bool:
        """Play progress ``prog`` (one value per step, the first at the step read now)."""
        s, limit, gi = self._info()
        traj = sample(self.path.q, np.asarray(prog))
        if s.n and traj.shape[1] != s.n:
            self._say(f"The rollout has {traj.shape[1]} values per step, the bridge {s.n}.", "fault")
            return False
        why = too_fast(traj, limit, gi)
        if why:
            self._say(f"Not sent: {why}. Try half speed, or Fit.", "fault")
            return False
        try:
            k = self.link.bridge_step()
        except Exception as exc:
            self._say(f"{what} failed: {exc}", "fault")
            return False
        r = self.link.submit(k, traj, what)
        if not r or not r.get("accepted"):
            self._say(self.link.snapshot().message or f"{what} not accepted.", "fault")
            return False
        self._plan = (k, np.asarray(prog, dtype=float))
        self.status = status
        return True

    def _running(self, k: int) -> List[float]:
        """The running plan from step k: its next LEAD + 1 rows (or the arm's place, at rest)."""
        if self._plan is None:
            return [self.p] * (LEAD + 1)
        start, prog = self._plan
        i = np.clip(np.arange(k - start, k - start + LEAD + 1), 0, len(prog) - 1)
        return [float(v) for v in prog[i]]

    def _fit(self) -> float:
        """fit_speed of the loaded path against the connected bridge's limit."""
        _, limit, gi = self._info()
        return fit_speed(self.path.q, limit, gi)

    def _on_path(self) -> bool:
        s = self.link.snapshot()
        if self.path is None or self.p is None or s.target is None:
            return False
        here = sample(self.path.q, np.array([self.p]))[0]
        return float(np.abs(here - s.target)[: len(here)].max()) < AT_PATH_RAD

    # ---------------------------------------------------------------- user actions

    def load(self, path: Path) -> bool:
        if self.status in MOVING:
            self._say("Pause first: the arm is moving.", "warn")
            return False
        same = self.path is not None and (self.path.run, self.path.scope, self.path.chunk) == (path.run, path.scope, path.chunk)
        self.path = path
        if not same:
            self.status, self.p, self.v, self.pause_p, self._plan = "idle", None, 0.0, None, None
            self._say(f"Loaded {path.n} steps ({path.n / path.hz:.1f} s). Move to start, then Run.", "dim")
        return True

    def to_start(self, speed_rad_s: float) -> bool:
        if self.path is None or self.status in MOVING:
            return False
        before = set(self.link._own_starts)
        ok = self.link.send(self.path.q[0], speed_rad_s, include_gripper=True)
        if ok:
            sent = set(self.link._own_starts) - before
            self._to_start = (max(sent) if sent else None, time.monotonic())
            self.status, self.p, self.v, self._plan = "to_start", None, 0.0, None
            self._say("Moving to the start of the path.", "dim")
        return ok

    def play(self) -> bool:
        if self.path is None or self.status in MOVING:
            return False
        if not self._on_path():
            self._say("The arm is not on the path: Move to start first.", "warn")
            return False
        fit = SPEEDS[self.speed] is None
        v_max = self._fit() if fit else SPEEDS[self.speed]
        prog = [self.p] * (LEAD + 1) + profile(self.p, 0.0, self.path.n - 1, v_max, ACCEL)
        if len(prog) <= LEAD + 1:
            self._say("Already at the end.", "dim")
            return False
        if self._submit(prog, "playing", "replay"):
            self.pause_p = None
            if fit and v_max < 1.0:
                self._say(f"Playing at {v_max:.2f} of the recorded speed: the fastest that keeps every joint under the "
                          f"bridge's limit.", "ok")
            else:
                self._say(f"Playing at {'half' if v_max < 1 else 'full'} speed.", "ok")
            return True
        return False

    def pause(self) -> bool:
        """Slow down along the path and stop a few actions later."""
        if self.status not in ("playing", "returning", "stepping"):
            return False
        k = self.link.bridge_step()
        lead = self._running(k)
        p0, v0 = lead[-1], lead[-1] - lead[-2]
        tail = stop_profile(p0, v0, ACCEL)
        if tail and not 0 <= tail[-1] <= self.path.n - 1 and self._plan is not None:
            # Too close to an end to stop before it: the running plan is already braking onto that end. Keep it.
            start, prog = self._plan
            tail = [float(v) for v in prog[k - start + LEAD + 1 :]]
        self.pause_p = lead[0] if self.status == "playing" else self.pause_p
        if self._submit(lead + tail, "stopping", "pause"):
            stop = (lead + tail)[-1]
            self._say(f"Pausing: slowing down, stops at action {stop:.1f}.", "ok")
            return True
        return False

    def return_to_pause(self) -> bool:
        if self.status != "stopped" or self.pause_p is None or self.p is None:
            return False
        prog = [self.p] * (LEAD + 1) + profile(self.p, 0.0, self.pause_p, min(RETURN_V, self._fit()), RETURN_ACCEL)
        if self._submit(prog, "returning", "return"):
            self._say(f"Going back along the path to action {self.pause_p:.1f}.", "ok")
            return True
        return False

    def step(self, delta: int) -> bool:
        """One action forward (+1) or back (-1), slowly, along the path (the actions are IK's joint targets)."""
        if self.path is None or self.status not in ("ready", "stopped", "done") or self.p is None:
            return False
        goal = float(np.floor(self.p + 1e-6) + 1 if delta > 0 else np.ceil(self.p - 1e-6) - 1)
        goal = float(np.clip(goal, 0, self.path.n - 1))
        if abs(goal - self.p) < 1e-6:
            return False
        prog = [self.p] * (LEAD + 1) + profile(self.p, 0.0, goal, min(STEP_V, self._fit()), STEP_ACCEL)
        if self._submit(prog, "stepping", "step"):
            self._say(f"Stepping to action {goal:.0f}.", "dim")
            return True
        return False

    def set_speed(self, speed: str) -> None:
        if speed in SPEEDS:
            self.speed = speed

    def set_on_pause(self, mode: str) -> None:
        if mode in ("stop", "return"):
            self.on_pause = mode

    # ---------------------------------------------------------------- following the arm

    def update(self) -> None:
        s = self.link.snapshot()
        if self.status in MOVING and not (s.connected and s.armed):
            self.status, self._plan, self.v = "stopped", None, 0.0
            self._say("Disarmed: the arm holds where it is. Arm, then Move to start to carry on.", "warn")
            self.p = None
            return
        if self.status == "to_start":
            start, sent_at = self._to_start or (None, 0.0)
            seen = start is None or s.plan_start == start  # the poll has caught up with the Send
            if not seen and time.monotonic() - sent_at < 2.0:
                return
            if not s.moving and s.target is not None and float(np.abs(s.target - self.path.q[0]).max()) < AT_PATH_RAD:
                self.status, self.p, self._to_start = "ready", 0.0, None
                self._say("At the start. Run plays the path.", "ok")
            elif s.moving and s.plan_start not in self.link._own_starts:
                self.status, self._to_start = "idle", None
                self._say("Another plan took over the arm before it reached the start.", "warn")
            elif not s.moving:
                self.status, self._to_start = "idle", None
                self._say("The move to the start ended somewhere else. Try Move to start again.", "warn")
            return
        if self._plan is None:
            return
        start, prog = self._plan
        # Something else (Send, Hold, another client) took over. Any plan this console submitted counts as ours:
        # the polled state can still show the plan a replacement just replaced.
        if s.moving and s.plan_start != start and s.plan_start not in self.link._own_starts:
            self.status, self._plan, self.v, self.p = "stopped", None, 0.0, None
            self._say("Another plan took over the arm. Move to start to carry on.", "warn")
            return
        i = s.step - start
        j = int(np.clip(i, 0, len(prog) - 1))
        self.p = float(prog[j])
        self.v = float(prog[j] - prog[j - 1]) if j > 0 else 0.0
        if i >= len(prog) - 1:  # the plan has played out
            self._plan, self.v = None, 0.0
            if self.status == "playing":
                self.status = "done"
                self._say("Reached the end of the path.", "ok")
            elif self.status == "stopping":
                self.status = "stopped"
                self._say(f"Paused at action {self.p:.1f}.", "ok")
                if self.on_pause == "return" and self.pause_p is not None and abs(self.p - self.pause_p) > 1e-3:
                    self.return_to_pause()
            else:
                self.status = "stopped"
                self._say(f"At action {self.p:.1f}.", "ok")

    def view(self) -> dict:
        s = self.link.snapshot()
        path = self.path
        start_off = None
        if path is not None and s.target is not None and len(s.target) == path.q.shape[1]:
            start_off = float(np.degrees(np.abs(s.target - path.q[0])[: path.q.shape[1] - 1].max()))
        return {
            "run": path.run if path else None,
            "scope": path.scope if path else None,
            "chunk": path.chunk if path else None,
            "n": path.n if path else 0,
            "step0": path.step0 if path else 0,
            "hz": path.hz if path else 0,
            "status": self.status,
            "p": self.p,
            "speed": self.speed,
            "fit_speed": self._fit() if path is not None else None,  # what "fit" plays this path at (1: no slower)
            "on_pause": self.on_pause,
            "pause_p": self.pause_p,
            # where Pause pressed now would stop: LEAD steps more at this speed, then the slowing ramp
            "stops_at": None if self.p is None else float(np.clip(self.p + LEAD * self.v + np.sign(self.v) * stop_ahead(self.v), 0, (path.n - 1) if path else 0)),
            "start_off_deg": start_off,
            "message": self.message,
            "level": self.level,
        }
