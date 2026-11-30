"""For testing bridge/eval_assist.py without the arm: a scripted pick-and-place "policy" that runs through the real
rollout script, and a key responder that plays the operator.

PathClient stands in for the policy (it is the rollout's ScriptedClient with another path): from the first observation
it moves the gripper over the tape, down, shuts it, lifts, carries to the bowl and opens, on the policy's own clock, so
a freeze and a "continue" pick the path up where it stopped. Install it with ``install(rollout_module, path)``; the
rollout's --policy scripted then builds it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np


@dataclass
class Waypoint:
    t: float  # policy seconds from the first observation
    xyz: tuple  # fingertip point, arm base frame, m (z above the TABLE at that xy)
    width: float  # dataset width, m (0.1 open .. 0.01 shut on the tape)


def pick_and_place(tape_xy, bowl_xy, grasp_h=0.025, carry_h=0.16, release_h=0.12, offset=(0.0, 0.0),
                   t0=2.5, speed=1.0) -> List[Waypoint]:
    """Over the tape's wall, down, shut, up, over the bowl, down a little, open, stay. ``offset`` moves the grasp
    point from the roll's centre (a wall grasp sits ~46 mm out); ``speed`` scales the timing (lower = slower)."""
    gx, gy = tape_xy[0] + offset[0], tape_xy[1] + offset[1]
    bx, by = bowl_xy
    s = 1.0 / speed
    return [Waypoint(0.0, None, 0.1), Waypoint(t0 * s, (gx, gy, grasp_h + 0.08), 0.1),
            Waypoint((t0 + 1.5) * s, (gx, gy, grasp_h), 0.1), Waypoint((t0 + 2.3) * s, (gx, gy, grasp_h), 0.01),
            Waypoint((t0 + 2.8) * s, (gx, gy, grasp_h), 0.01), Waypoint((t0 + 4.3) * s, (gx, gy, carry_h), 0.01),
            Waypoint((t0 + 7.0) * s, (bx, by, carry_h), 0.01), Waypoint((t0 + 8.0) * s, (bx, by, release_h), 0.01),
            Waypoint((t0 + 8.6) * s, (bx, by, release_h), 0.1),
            Waypoint((t0 + 30) * s, (bx, by, release_h + 0.05), 0.1)]


def install(rollout, table_z: Callable, path: List[Waypoint], pitch_deg: Optional[float] = None, latency: float = 0.3):
    """Replace the rollout's ScriptedClient with one that follows ``path``. table_z(x, y): the table's height.
    pitch_deg: tilt the fingers this far down for the whole path (None: keep the start pose's tilt)."""
    base = rollout.ScriptedClient

    class PathClient(base):
        PATH = path

        def __init__(self, *a, **k):
            k["latency"] = latency
            super().__init__(*a, **k)

        def infer(self, rgb, T_now, T_prev, width, leftover_poses=None, leftover_widths=None, inference_delay=0, **_):
            import time

            if self._T0 is None:
                self._T0, self._k0, self._w0 = np.asarray(T_now, dtype=float).copy(), self.tick, float(width)
            time.sleep(self.latency)
            ts = (self.tick - self._k0 + np.arange(self.horizon)) * self.dt
            T = np.tile(self._T0, (self.horizon, 1, 1))
            R = self._T0[:3, :3]
            if pitch_deg is not None:
                z0 = R[:, 2]
                tilt = math.radians(pitch_deg) - math.asin(float(np.clip(-z0[2], -1, 1)))
                Ry = np.array([[math.cos(tilt), 0, math.sin(tilt)], [0, 1.0, 0], [-math.sin(tilt), 0, math.cos(tilt)]])
                R = Ry @ R
            pts = [np.r_[self._T0[:3, 3]] if w.xyz is None else
                   np.array([w.xyz[0], w.xyz[1], w.xyz[2] + float(table_z(w.xyz[0], w.xyz[1]))]) for w in self.PATH]
            tw = np.array([w.t for w in self.PATH])
            P = np.array(pts)
            Wd = np.array([w.width for w in self.PATH])
            Wd[0] = self._w0
            for i, t in enumerate(ts):
                # orientation: from the start's to the tilted one over the first leg
                a = float(np.clip(t / max(tw[1], 1e-6), 0, 1))
                T[i, :3, :3] = _slerp(self._T0[:3, :3], R, a)
                T[i, :3, 3] = [np.interp(t, tw, P[:, j]) for j in range(3)]
            widths = np.interp(ts, tw, Wd)
            return T, widths

    rollout.ScriptedClient = PathClient
    return PathClient


def _slerp(R0, R1, a):
    from scipy.spatial.transform import Rotation, Slerp

    return Slerp([0, 1], Rotation.from_matrix([R0, R1]))([a]).as_matrix()[0]


class Operator:
    """Plays the person at the keys: ``plan`` maps (episode number 1-based) -> a list of rules, each
    (prompt kind, condition on the context, key). The first rule that matches answers; each rule fires once."""

    def __init__(self, plan: dict, default_ready: str = "r"):
        self.plan = {k: [list(r) + [False] for r in v] for k, v in plan.items()}
        self.default_ready = default_ready
        self.log = []

    def __call__(self, kind, ctx):
        ep = ctx.get("episode", -1) + 1
        if kind == "ready":
            for r in self.plan.get(ep, []):
                if r[0] == "ready" and not r[3]:
                    r[3] = True
                    self.log.append((kind, ep, r[2]))
                    return r[2]
            self.log.append((kind, ep, self.default_ready))
            return self.default_ready
        for r in self.plan.get(ep, []):
            if r[0] == kind and not r[3] and r[1](ctx):
                r[3] = True
                self.log.append((kind, ep, r[2], round(float(ctx.get("clock", 0.0)), 2)))
                if r[2] == "CTRL-C":
                    raise KeyboardInterrupt
                return r[2]
        return None
