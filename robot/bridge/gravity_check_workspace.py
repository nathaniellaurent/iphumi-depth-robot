"""Measure the arm's sag where it works (in front of the base and to its sides, down to the table) and fit a correction.

    python bridge/gravity_check_workspace.py --dry-run                  # plan and check every move, move nothing
    python bridge/gravity_check_workspace.py                            # measure, fit, print the flags to keep
    python bridge/gravity_check_workspace.py --no-bridge --dry-run      # plan without a bridge (from the folded start)
    python bridge/gravity_check_workspace.py --refit gravity_check_workspace.npz      # fit and print a saved run again

gravity_check.py measures four poses between the folded start and a half-extended reach, all high above the table.
This one measures a grid of gripper positions over the work area of the tape-and-bowl task: 0.30-0.54 m in front of
the base, up to 0.24 m to either side, with the point between the fingertips 5, 12 and 25 cm above the table, the
gripper pointing down and tilted as in the policy's rollouts at that height, plus three carry poses higher up. Each
pose is approached twice, once from each side (each of joints 2 to 6 coming from below its target, then from above),
as gravity_check does, so that the gravity part of the error (the average of the two) is separated from friction
(half their difference). Then, over all poses together, it fits:
  the phone mass      (the bridge's --phone-kg) one mass at the phone that best explains the gravity error
  gravity factors     (the bridge's --gravity-factor) one multiplier per joint on the bridge's gravity model
  both together       what to keep
and prints a map of the fingertip-point error in mm (vertical first) at every pose before and after that correction,
and where the arm really rests when it comes straight down to each pose as in a grasp (gravity and friction).
If one mass and per-joint factors leave a position-dependent error, it says so and tests the smallest extra terms
that would remove it (a constant torque per joint, or a small zero offset per joint). It changes nothing on the bridge:
restart the bridge with the printed flags and run it again to check.

What it does to the arm: arms it, moves at --speed (0.3 rad/s peak per joint) from where it is to the folded start,
through every pose in an order that keeps the moves short, and back to the folded start; at each pose it moves each
of joints 2-6 by 0.06 to 0.12 rad to one side, back, to the other side, back, standing --settle (1.2 s) after each
return. Near the table the joints' directions and sizes are chosen so that the gripper stays level while they move.
48 poses take about 8.5 minutes. --dry-run prints the whole plan, the region it covers and how long it takes.

Every move is checked along its whole path (every 0.02 rad of joint motion) in the arm's model before it is sent:
  table     no part of the arm, gripper, fingers, phone mount or phone comes closer to the table (--table-z) than
            --table-clearance; planned with 8 mm more, so the run-time check (which also adds the arm's present
            error) never has to stop the run
  behind    no part of the wrist, gripper, fingers or phone goes behind the line x = --back-x (the base's centre
            line by default). The upper arm and forearm fold backwards and are already behind it in the folded start:
            they may be behind it only as far back and no lower than they are there
  itself    the arm touching itself, and the gripper, fingers and phone coming within --hand-gap of the base or
            the first three links
  limits    every pose at least --limit-margin from every joint limit, solved with the rollout's inverse kinematics
A pose or move that fails is left out and listed with the reason. Ctrl+C disarms: the arm holds where it is.

Needs the bridge running on the arm. The console disarms an armed bridge it has had no input from for 5 minutes,
and this takes longer: close the console (the bridge keeps running) before running it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import gravity_check as gc  # noqa: E402
import iphumi_rollout as ir  # noqa: E402
from yam_bridge_client import DEFAULT_PORT, YamBridge  # noqa: E402
from yam_console import decode as dc  # noqa: E402
from yam_console import kinematics_core as kc  # noqa: E402

START = np.asarray(gc.POSES["start"], float)
FIT = (1, 2, 3, 4, 5)  # joints 2-6: joint 1 turns about the vertical and carries no gravity
# Gripper orientations (degrees): tilt of the fingers from straight down; lean, the direction they tilt towards,
# measured from straight out from the base (positive turns towards the arm's left); roll about the fingers.
# From the 25 Nov rollouts, by height of the fingertip point above the table: the middle, and the middle half's ends.
# Higher up the rollouts tilt further, and the wrist (joint 4) cannot point the fingers as steeply down there.
ORIENT_BANDS = ((0.08, ((38.0, 59.0, 82.0), (32.0, 35.0, 72.0), (45.0, 77.0, 92.0))),
                (0.17, ((51.0, 35.0, 86.0), (39.0, 12.0, 77.0), (62.0, 57.0, 91.0))),
                (math.inf, ((65.0, 9.0, 88.0), (54.0, 3.0, 81.0), (72.0, 27.0, 93.0))))
ORIENTATIONS = ORIENT_BANDS[0][1]
CARRY = ((0.36, 0.0, 0.32), (0.46, 0.15, 0.30), (0.46, -0.15, 0.30))  # x, y, height above the table (m)
CARRY_ORIENTATION = ORIENT_BANDS[-1][1][0]
# Where IK starts: the middle of the rollouts' joints near the table, joint 1 turned towards the target.
SEED = np.array([-0.29, 2.05, 1.65, -1.10, -0.54, -1.26])
FRONT_MARGIN = 0.10  # m the fingertip point of a pose keeps in front of --back-x
ELBOW_LINE = 0.06  # m behind --back-x from which the upper arm and forearm may come no lower than in the folded
# start: the base's back edge is 3.5 cm behind its centre and the shoulder's housing, turning with joint 1, 5 cm
PLAN_MARGIN = 0.008  # m over --table-clearance that every planned path keeps
STEP = 0.02  # rad of joint motion between the checked points of a move


# ------------------------------------------------------------------ poses


def tool_rotation(tilt_deg, lean_deg, roll_deg, x, y) -> np.ndarray:
    """The IK site's rotation for a gripper at (x, y) pointing down, tilted and rolled as described above.
    The site's z axis runs along the fingers, so it is the direction the gripper points."""
    radial = math.atan2(y, x)
    t, a, r = math.radians(tilt_deg), radial + math.radians(lean_deg), math.radians(roll_deg)
    z = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)])
    ref = np.cross(z, [0.0, 0.0, 1.0])
    if np.linalg.norm(ref) < 1e-6:
        ref = np.array([-math.sin(radial), math.cos(radial), 0.0])
    ref /= np.linalg.norm(ref)
    xa = math.cos(r) * ref + math.sin(r) * np.cross(z, ref)
    return np.column_stack([xa, np.cross(z, xa), z])


def solve(arm, xyz, orient, limit_margin) -> tuple:
    """(joints, None) for the fingertip point at xyz (base frame) with this orientation, or (None, why not)."""
    T = kc.make_T(tool_rotation(*orient, xyz[0], xyz[1]), np.asarray(xyz, float))
    seed = SEED.copy()
    seed[0] += math.atan2(xyz[1], xyz[0])
    best = None
    for s in (seed, kc.home_q(arm)):
        q = kc.solve_ik_trace(arm, T, np.clip(s, arm.lower, arm.upper), max_iters=300).q_final
        A = kc.fk(arm, q)
        pe = float(np.linalg.norm(A[:3, 3] - T[:3, 3]))
        re = dc._rot_angle(A[:3, :3].T @ T[:3, :3])
        if pe > dc.POS_TOL_M or re > dc.ROT_TOL_RAD:
            stuck = np.minimum(q - arm.lower, arm.upper - q)
            best = best or ("not reachable in this orientation" + (f" (joint {int(stuck.argmin()) + 1} at its limit)"
                                                                   if stuck.min() < 0.01 else ""))
            continue
        near = np.minimum(q - arm.lower, arm.upper - q)
        if near.min() < limit_margin:
            j = int(near.argmin())
            best = f"joint {j + 1} would be {near[j]:.2f} rad from its limit"
            continue
        return q, None
    return None, best


def candidates(args) -> list:
    """[{name, kind, tool (x, y, height above the table), orientations to try in order}] for the grid and carry."""
    if args.poses_file:
        out = []
        for i, p in enumerate(json.loads(Path(args.poses_file).read_text())):
            c = {"name": p.get("name", f"pose{i + 1}"), "kind": p.get("kind", "file")}
            if "q" in p:
                c["q"] = np.asarray(p["q"], float)
            else:
                c["tool"] = tuple(float(v) for v in p["tool"])
                c["orients"] = [tuple(p.get("orient", ORIENTATIONS[0]))]
            out.append(c)
        return out
    xs = np.linspace(*args.x, args.nx) if args.nx > 1 else np.array([np.mean(args.x)])
    ys = np.linspace(*args.y, args.ny) if args.ny > 1 else np.array([np.mean(args.y)])
    out = []
    for ih, h in enumerate(args.heights):
        for ix, x in enumerate(xs):
            for iy, y in enumerate(ys):
                band = list(args.orientations or next(o for top, o in ORIENT_BANDS if h < top))
                k = (ix + iy + ih) % len(band)
                first = band[k:] + band[:k]
                orients = [[o] for o in band] if args.all_orientations else [first]
                for n, ors in enumerate(orients):
                    name = f"x{x * 100:.0f} y{y * 100:+.0f} h{h * 100:.0f}" + (f" o{n + 1}" if args.all_orientations else "")
                    out.append({"name": name, "kind": "grid", "tool": (x, y, h), "orients": ors})
    if args.carry:
        for x, y, h in CARRY:
            out.append({"name": f"carry x{x * 100:.0f} y{y * 100:+.0f} h{h * 100:.0f}", "kind": "carry",
                        "tool": (x, y, h), "orients": [CARRY_ORIENTATION]})
    return out


# ------------------------------------------------------------------ what a pose or move may do


class Clearances:
    """The arm's model against the table, the space behind the base, and itself. Stateless: a move is judged by where
    it starts and the fixed limits only, so the same move is judged the same way when planned and when sent.

    The folded start is always allowed: the upper arm and forearm fold backwards and are behind the base there, so
    each part's limit behind the base is the line or where the folded start has that part, whichever is further
    back, and further back than ELBOW_LINE nothing may come lower than the folded start has it."""

    HAND = ("gripper", "tip_left", "tip_right", "phone_mount", "iphone")
    NEAR = ("base", "link1", "link2", "link3")

    def __init__(self, arm, table_z, clearance, back_x, opening, hand_gap, start=START):
        import mujoco

        self.mj, self.arm = mujoco, arm
        arm.set_opening(opening)
        self.guard = ir.TableGuard(arm, table_z, clearance)
        self.parts = self.guard.parts
        self.table_z, self.clearance, self.back_x, self.hand_gap = table_z, clearance, back_x, hand_gap
        m = arm.model
        body = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])  # noqa: E731
        hand = [g for g in range(m.ngeom) if body(g) in self.HAND and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        near = [g for g in range(m.ngeom) if body(g) in self.NEAR and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        self.pairs = [(a, b) for a in hand for b in near]
        self.pair_names = [(self._name(a), self._name(b)) for a, b in self.pairs]
        s = self.profile(start)
        self.start = s
        self.fixed = {"height": np.minimum(clearance + PLAN_MARGIN, s["height"]), "back": np.minimum(back_x, s["back"]),
                      "behind_low": s["behind_low"], "gaps": np.minimum(hand_gap, s["gaps"]), "ncon": s["ncon"]}

    def _name(self, g) -> str:
        m = self.arm.model
        return (self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_GEOM, g)
                or self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])).replace("_", " ")

    def profile(self, q) -> dict:
        """At joints q: each part's lowest height above the table, its backmost x, the lowest height of whatever of
        it is behind the line (inf if none), the hand-to-arm gaps, and the number of contacts of the arm with itself."""
        arm, d, m = self.arm, self.arm.data, self.arm.model
        d.qpos[:] = arm.full_q(np.asarray(q, float)[:6])
        self.mj.mj_kinematics(m, d)
        self.mj.mj_collision(m, d)
        h, back, low = [], [], []
        for g, _, v in self.parts:
            R = d.geom_xmat[g].reshape(3, 3)
            x = d.geom_xpos[g][0] + (v * R[0]).sum(axis=1)  # no "@": see TableGuard.heights
            z = d.geom_xpos[g][2] + (v * R[2]).sum(axis=1)
            h.append(z.min() - self.table_z)
            back.append(x.min())
            behind = x < self.back_x - ELBOW_LINE
            low.append(z[behind].min() if behind.any() else np.inf)
        gaps = [self.mj.mj_geomDistance(m, d, a, b, 0.1, None) for a, b in self.pairs]
        out = {"height": np.array(h), "back": np.array(back), "behind_low": np.array(low), "gaps": np.array(gaps),
               "ncon": int(d.ncon)}
        if not np.all(np.isfinite(out["height"])) or not np.all(np.isfinite(out["back"])):
            raise FloatingPointError(f"non-finite geometry at joints {np.round(q, 4).tolist()}")
        return out

    def _problem(self, p, f) -> str | None:
        tol = ir.TableGuard.TOL
        i = int(np.argmin(p["height"] - f["height"]))
        if p["height"][i] < f["height"][i] - tol:
            return (f"would bring the {self.parts[i][1]} to {p['height'][i] * 1000:.0f} mm above the table "
                    f"(limit {f['height'][i] * 1000:.0f} mm)")
        i = int(np.argmin(p["back"] - f["back"]))
        if p["back"][i] < f["back"][i] - tol:
            where = "behind the base" if f["back"][i] >= self.back_x - tol else "further behind the base than the folded start has it"
            return f"would put the {self.parts[i][1]} {(self.back_x - p['back'][i]) * 100:.1f} cm {where}"
        with np.errstate(invalid="ignore"):
            under = np.where(np.isfinite(f["behind_low"]), p["behind_low"] - f["behind_low"], np.inf)
        i = int(np.argmin(under))
        if under[i] < -tol:
            return (f"would bring the {self.parts[i][1]} behind the base down to {p['behind_low'][i] * 100:.0f} cm "
                    f"above the base (no lower than {f['behind_low'][i] * 100:.0f} cm there)")
        if p["ncon"] > f["ncon"]:
            return "would bring the arm against itself"
        if len(p["gaps"]):
            i = int(np.argmin(p["gaps"] - f["gaps"]))
            if p["gaps"][i] < f["gaps"][i] - tol:
                a, b = self.pair_names[i]
                return f"would bring the {a} within {max(p['gaps'][i], 0) * 1000:.0f} mm of the {b}"
        return None

    def floors(self, start=None) -> dict:
        """The limits for a move: the fixed ones, lowered to where the move starts if it starts beyond them (so the
        arm can always leave a pose it was found in, but never go further)."""
        f = {k: (np.copy(v) if k != "ncon" else v) for k, v in self.fixed.items()}
        if start is not None:
            for k in ("height", "back", "behind_low", "gaps"):
                f[k] = np.minimum(f[k], start[k])
            f["ncon"] = max(f["ncon"], start["ncon"])
        return f

    def pose_problem(self, q) -> str | None:
        return self._problem(self.profile(q), self.floors())

    def move_problem(self, q_from, q_to, step: float = STEP) -> str | None:
        """Why the straight joint-space move from q_from to q_to (the path move_to plays) may not be made, or None."""
        q_from, q_to = np.asarray(q_from, float)[:6], np.asarray(q_to, float)[:6]
        f = self.floors(self.profile(q_from))
        why = self._problem(self.profile(q_to), f)
        if why:
            return why
        n = max(1, int(math.ceil(np.abs(q_to - q_from).max() / step)))
        for s in np.arange(1, n) / n:
            why = self._problem(self.profile(q_from + s * (q_to - q_from)), f)
            if why:
                return why + " on the way"
        return None


# ------------------------------------------------------------------ the plan


def approach_for(clear, arm, q, big, small, tries: int = 25) -> tuple:
    """The offset each pose is approached from (q - d, then q + d) on joints 2-6, each by at least ``small`` rad.

    High up, every joint moves by ``big`` the same way, as in gravity_check. Near the table one side of that would
    take the fingers into it, so the signs and sizes are chosen to keep the lowest parts of the arm level to first
    order (each part's height against each joint, from the model), largest moves first; the few best are then
    checked along their whole path. (d, None) or (None, why not)."""
    J = list(FIT)
    h0 = clear.profile(q)["height"]
    G = np.zeros((len(h0), len(J)))
    for c, k in enumerate(J):
        dq = np.zeros(6)
        dq[k] = 0.01
        G[:, c] = (clear.profile(q + dq)["height"] - clear.profile(q - dq)["height"]) / 0.02
    floor = clear.fixed["height"]
    room = h0 - floor - 0.003
    sizes = sorted({big, (big + small) / 2, small})
    signs = np.array([(1,) + t for t in np.ndindex(2, 2, 2, 2)]) * 2 - 1
    signs[:, 0] = 1
    mags = np.array(np.meshgrid(*[sizes] * len(J), indexing="ij")).reshape(len(J), -1).T
    D = (signs[:, None, :] * mags[None, :, :]).reshape(-1, len(J))
    drop = np.abs(np.einsum("ck,pk->cp", D, G))  # first-order height change of every part either way [cand, parts]
    excess = (drop - np.maximum(room, 0.0)).max(axis=1)
    fits = excess <= 0
    key = np.lexsort((np.where(fits, -np.abs(D).sum(axis=1), excess), np.where(fits, -np.abs(D).min(axis=1), 0.0),
                      ~fits))
    why = None
    for c in key[:tries]:
        d = np.zeros(6)
        d[J] = D[c]
        ends = (q - d, q + d)
        if min(float(np.minimum(e - arm.lower, arm.upper - e).min()) for e in ends) < 0.02:
            why = why or "too near a joint limit to move either side of it"
            continue
        problem = clear.move_problem(q, ends[0]) or clear.move_problem(q, ends[1])
        if problem is None:
            return d, None
        why = why or problem
    return None, why


def move_time(q_from, q_to, speed, hz) -> float:
    """How long ir.move_to takes for this move, s."""
    steps = max(2, math.ceil(1.875 * np.abs(np.asarray(q_to) - np.asarray(q_from))[:6].max() / speed * hz))
    return (steps + 10) / hz + 0.1


def order(poses, q0) -> list:
    """Nearest first from q0, then 2-opt: a short tour (largest joint move between neighbours) back to q0."""
    left = list(range(len(poses)))
    if not left:
        return []
    cost = lambda a, b: float(np.abs(a - b).max())  # noqa: E731
    path, cur = [], q0
    while left:
        i = min(left, key=lambda k: cost(cur, poses[k]["q"]))
        path.append(i)
        left.remove(i)
        cur = poses[i]["q"]
    pts = [q0] + [poses[i]["q"] for i in path] + [START]
    better = True
    while better:
        better = False
        for i in range(1, len(pts) - 2):
            for j in range(i + 1, len(pts) - 1):
                if cost(pts[i - 1], pts[j]) + cost(pts[i], pts[j + 1]) < cost(pts[i - 1], pts[i]) + cost(pts[j], pts[j + 1]) - 1e-9:
                    pts[i:j + 1] = pts[i:j + 1][::-1]
                    path[i - 1:j] = path[i - 1:j][::-1]
                    better = True
    return path


def plan(arm, clear, args, q_now, hz) -> dict:
    """Every pose solved and checked, the order, the moves between them (via a raised pose or the folded start where
    the direct move is not allowed), and the time it takes. Nothing is sent."""
    t0 = time.monotonic()
    poses, refused = [], []
    for c in candidates(args):
        if "q" in c:
            q, why = np.asarray(c["q"], float), None
            near = np.minimum(q - arm.lower, arm.upper - q)
            if near.min() < args.limit_margin:
                why = f"joint {int(near.argmin()) + 1} is {near.min():.2f} rad from its limit"
            T = kc.fk(arm, q)
            tool = (T[0, 3], T[1, 3], T[2, 3] - clear.table_z)
            orient = None
            if why is None and tool[0] <= args.back_x + FRONT_MARGIN:
                why = f"the fingertips would be only {(tool[0] - args.back_x) * 100:.0f} cm in front of the base"
        else:
            x, y, h = c["tool"]
            tool = (x, y, h)
            q, why, orient = None, None, None
            if x <= args.back_x + FRONT_MARGIN:
                why = f"the fingertips would be only {(x - args.back_x) * 100:.0f} cm in front of the base"
            else:
                for o in c["orients"]:
                    q, why = solve(arm, (x, y, clear.table_z + h), o, args.limit_margin)
                    if q is not None:
                        why = clear.pose_problem(q)
                        if why is None:
                            orient = o
                            break
                        q = None
        if q is not None and why is None:
            why = clear.pose_problem(q)
        d = None
        if why is None:
            d, why = approach_for(clear, arm, q, args.approach_rad, args.min_approach_rad)
        if why is not None:
            refused.append({"name": c["name"], "tool": tool, "why": why})
            continue
        poses.append({"name": c["name"], "kind": c["kind"], "tool": tool, "orient": orient, "q": q, "approach": d,
                      "lowest": float(clear.profile(q)["height"].min())})

    ordered = [poses[i] for i in order(poses, START)]
    lifts = {}
    for p in poses:  # the highest grid pose at each (x, y): a way up and over
        key = (round(p["tool"][0], 3), round(p["tool"][1], 3))
        if p["kind"] == "grid" and (key not in lifts or p["tool"][2] > lifts[key]["tool"][2]):
            lifts[key] = p

    def lift(p):
        r = lifts.get((round(p["tool"][0], 3), round(p["tool"][1], 3)))
        return None if r is None or r is p else r["q"]

    def route(q_a, q_b, p_a=None, p_b=None) -> list | None:
        options = [[]]
        la, lb = (lift(p_a) if p_a else None), (lift(p_b) if p_b else None)
        options += [v for v in ([la], [lb], [la, lb], [START], [la, START, lb]) if all(x is not None for x in v)]
        for vias in options:
            pts = [q_a] + vias + [q_b]
            if all(clear.move_problem(pts[k], pts[k + 1]) is None for k in range(len(pts) - 1)):
                return vias
        return None

    legs, kept, cur, cur_pose = [], [], START, None
    first = route(q_now, START)
    if first is None:
        why = clear.move_problem(q_now, START)
        return {"poses": [], "refused": refused, "legs": [], "first": None, "first_why": why, "back": None,
                "seconds": 0.0, "plan_s": time.monotonic() - t0}
    for p in ordered:
        vias = route(cur, p["q"] - p["approach"], cur_pose, p)
        if vias is None:
            refused.append({"name": p["name"], "tool": p["tool"],
                            "why": "no allowed way there: " + clear.move_problem(cur, p["q"] - p["approach"])})
            continue
        if route(p["q"], START, p, None) is None:  # the arm must always have a way home
            refused.append({"name": p["name"], "tool": p["tool"], "why": "no allowed way back to the folded start: "
                            + clear.move_problem(p["q"], START)})
            continue
        kept.append(p)
        legs.append(vias)
        cur, cur_pose = p["q"], p
    back = route(cur, START, cur_pose, None)

    seconds, q = 0.0, np.asarray(q_now, float)[:6]
    for v in first + [START]:
        seconds += move_time(q, v, args.speed, hz)
        q = v
    for p, vias in zip(kept, legs):
        for v in vias + [p["q"] - p["approach"], p["q"], p["q"] + p["approach"], p["q"]]:
            seconds += move_time(q, v, args.speed, hz)
            q = v
        seconds += 2 * args.settle
    for v in back + [START]:
        seconds += move_time(q, v, args.speed, hz)
        q = v
    return {"poses": kept, "refused": refused, "legs": legs, "first": first, "first_why": None, "back": back,
            "seconds": seconds, "plan_s": time.monotonic() - t0}


def print_plan(pl, args, say=print) -> None:
    if pl["first"] is None:
        say(f"\nThe arm cannot be moved to the folded start from where it is: the move {pl['first_why']}.")
        return
    P = pl["poses"]
    say(f"\nPlan: {len(P)} poses, about {pl['seconds'] / 60:.1f} min at {args.speed} rad/s "
        f"(planned in {pl['plan_s']:.0f} s).")
    if P:
        t = np.array([p["tool"] for p in P])
        say(f"  Region covered by the point between the fingertips: {t[:, 0].min() * 100:.0f} to "
            f"{t[:, 0].max() * 100:.0f} cm in front of the base, {t[:, 1].min() * 100:+.0f} to "
            f"{t[:, 1].max() * 100:+.0f} cm to the side (+ is the arm's left), {t[:, 2].min() * 100:.0f} to "
            f"{t[:, 2].max() * 100:.0f} cm above the table.")
        heights = sorted({round(h, 3) for h in t[:, 2]})
        say("  Heights above the table (cm), with the number of poses at each: "
            + ", ".join(f"{h * 100:.0f} ({int(np.sum(np.isclose(t[:, 2], h, atol=5e-4)))})" for h in heights))
        say(f"  Lowest part of the arm at any pose: {min(p['lowest'] for p in P) * 1000:.0f} mm above the table; along any move: at least "
            f"{(args.table_clearance + PLAN_MARGIN) * 1000:.0f} mm (or where a move starts, if lower).")
        say(f"  Moves of joints 2-6 at each pose: {min(np.abs(p['approach'][1:6]).min() for p in P):.2f} to "
            f"{max(np.abs(p['approach'][1:6]).max() for p in P):.2f} rad either side (each joint at least "
            f"{args.min_approach_rad:.2f}).")
        say("  Order:")
        for k, (p, vias) in enumerate(zip(P, pl["legs"]), 1):
            o = "" if p["orient"] is None else (f" tilt {p['orient'][0]:.0f} lean {p['orient'][1]:+.0f} "
                                                f"roll {p['orient'][2]:.0f} deg")
            via = f"  (via {len(vias)} pose{'s' if len(vias) > 1 else ''} on the way)" if vias else ""
            say(f"   {k:3d} {p['name']:22s}{o}  joints {np.round(p['q'], 2).tolist()}{via}")
    if pl["refused"]:
        say(f"  Left out ({len(pl['refused'])}):")
        for r in pl["refused"]:
            say(f"      {r['name']:22s} {r['why']}")


# ------------------------------------------------------------------ the fit


def tool_shift(arm, q, err) -> np.ndarray:
    """Where the fingertip point is (base frame, m) relative to where it was sent, for a joint error
    err = target - measured on joints 2-6."""
    e = np.zeros(6)
    e[list(FIT)] = np.asarray(err, float)[list(FIT)]
    return kc.fk(arm, q - e)[:3, 3] - kc.fk(arm, q)[:3, 3]


def fit(meas, P, kp, factor, model, model_plus) -> dict:
    """Gravity shortfall and friction at every pose, and the fits of mass, factors, both, and both plus each extra
    term, as torque per pose and joint (N m) that each explains."""
    kp, factor = np.asarray(kp, float)[:6], np.asarray(factor, float)[:6]
    eA, eB = np.asarray(meas["rising"]), np.asarray(meas["falling"])
    d = np.array([p["approach"] for p in P])
    short = kp * (eA + eB) / 2
    fric = kp * (eA - eB) / 2 * np.sign(d)
    qm = np.asarray(meas["q"])
    g = np.array([gc.gravity_at(model, q) for q in qm])
    per_kg = (np.array([gc.gravity_at(model_plus, q) for q in qm]) - g) / 0.1 * factor
    J = list(FIT)
    sw = 1.0 / kp[J]  # weigh each joint by the sag its torque causes
    free = [i for i in J if np.abs(g[:, i]).max() > 0.05]  # factors that the poses can tell anything about
    dg = np.zeros((len(qm), 6, 6))  # d g_i / d q_k, for the zero-offset term
    for k in J:
        dq = np.zeros(6)
        dq[k] = 1e-4
        dg[:, :, k] = (np.array([gc.gravity_at(model, q + dq) for q in qm]) - g) / 1e-4

    def solve_cols(cols):
        """Weighted least squares of the shortfall on joints 2-6 against these columns ([P,6] each)."""
        A = np.stack([(c[:, J] * sw).ravel() for c in cols], axis=1)
        b = (short[:, J] * sw).ravel()
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        pred = sum(xi * c for xi, c in zip(x, cols))
        dof = max(1, len(b) - len(x))
        res = b - np.einsum("ij,j->i", A, x)  # einsum, not "@": see TableGuard.heights
        with np.errstate(all="ignore"):  # pinv's own matmul trips the same spurious warnings
            cov = np.linalg.pinv(np.einsum("ij,ik->jk", A, A)) * float((res * res).sum()) / dof
        return x, pred, np.sqrt(np.clip(np.diag(cov), 0, None))

    onehot = lambda i, arr: np.where(np.arange(6)[None, :] == i, arr, 0.0)  # noqa: E731
    fcols = [onehot(i, g) for i in free]
    ones = [onehot(i, np.ones_like(g)) for i in J]
    zcols = [dg[:, :, k] for k in J]
    fits = {}
    for name, cols in (("mass", [per_kg]), ("factors", fcols), ("both", [per_kg] + fcols),
                       ("both + constant torque", [per_kg] + fcols + ones),
                       ("both + zero offsets", [per_kg] + fcols + zcols)):
        x, pred, std = solve_cols(cols)
        dfac = np.zeros(6)
        kg = kg_std = 0.0
        k = 0
        if cols[0] is per_kg:
            kg, kg_std, k = float(x[0]), float(std[0]), 1
        if name != "mass":
            dfac[free] = x[k:k + len(free)]
        extra = x[k + len(free):] if name.startswith("both +") else np.zeros(0)
        fits[name] = {"kg": kg, "kg_std": kg_std, "dfactor": dfac, "extra": extra, "pred": pred,
                      "resid": short - pred}
    return {"shortfall": short, "friction": fric, "g": g, "per_kg": per_kg, "free": free, "fits": fits}


def sag_map(arm, P, res, kp) -> dict:
    """The fingertip-point error (mm) at each pose: the gravity part before and after the bridge-settable fit, and
    where the arm would rest after coming straight down to the pose (as in a grasp) or straight up to it: gravity
    plus each joint's friction, against the way that joint turns for that motion."""
    kp = np.asarray(kp, float)[:6]
    out = {k: [] for k in ("before", "after", "from_above", "from_below")}
    for i, p in enumerate(P):
        q = p["q"]
        out["before"].append(tool_shift(arm, q, res["shortfall"][i] / kp))
        out["after"].append(tool_shift(arm, q, res["fits"][res["chosen"]]["resid"][i] / kp))
        down = np.sign(np.linalg.lstsq(kc.jacobian(arm, q), np.array([0, 0, -1.0, 0, 0, 0]), rcond=None)[0])
        fric = res["friction"][i]
        out["from_above"].append(tool_shift(arm, q, (res["shortfall"][i] + down * fric) / kp))
        out["from_below"].append(tool_shift(arm, q, (res["shortfall"][i] - down * fric) / kp))
    return {k: np.array(v) * 1000 for k, v in out.items()}


def choose(res, phone_kg) -> str:
    """Which bridge-settable fit to keep: both, unless the poses cannot tell the mass from the factors."""
    b = res["fits"]["both"]
    if phone_kg is None or b["kg_std"] > 0.02 or not 0.05 <= phone_kg + b["kg"] <= 0.5:
        return "factors"
    return "both"


def print_map(P, smap, say=print) -> None:
    """Vertical error of the fingertip point, mm, one table per height: the gravity part before -> after the fitted
    correction, then where the arm really rests coming down to the pose / coming up to it."""
    by_h = {}
    for i, p in enumerate(P):
        by_h.setdefault(round(p["tool"][2], 3) if p["kind"] == "grid" else None, []).append(i)
    tables = (("Sag map: vertical error of the point between the fingertips, mm (+ = above where it was sent), from "
               "gravity alone, now -> after the fitted correction.", "before", "after", " ->"),
              ("Where it really rests (gravity and friction), vertical mm: coming straight down to the pose, as in a "
               "grasp / coming straight up to it. The fitted correction changes only the gravity part.",
               "from_above", "from_below", " /"))
    for title, a, b, sep in tables:
        say("\n" + title + " Columns: to the side (cm, + = the arm's left); rows: in front (cm).")
        for h in sorted(k for k in by_h if k is not None):
            idx = by_h[h]
            xs = sorted({round(P[i]["tool"][0], 3) for i in idx})
            ys = sorted({round(P[i]["tool"][1], 3) for i in idx})
            say(f"  {h * 100:3.0f} cm up" + "".join(f"{y * 100:+15.0f}" for y in ys))
            for x in xs:
                cells = []
                for y in ys:
                    i = next((i for i in idx if round(P[i]["tool"][0], 3) == x and round(P[i]["tool"][1], 3) == y),
                             None)
                    cells.append(f"{'-':>15s}" if i is None else f"{smap[a][i][2]:+7.1f}{sep}{smap[b][i][2]:+5.1f}")
                say(f"  {x * 100:9.0f}" + "".join(cells))
        for i in by_h.get(None, []):
            say(f"  {P[i]['name']:22s} {smap[a][i][2]:+6.1f}{sep}{smap[b][i][2]:+5.1f}")


def summarize(arm, P, meas, res, kp, factor, payload, tolerance_mm, say=print) -> dict:
    kp, factor = np.asarray(kp, float)[:6], np.asarray(factor, float)[:6]
    phone_kg = payload["phone_kg"] if payload else None
    res["chosen"] = choose(res, phone_kg)
    smap = sag_map(arm, P, res, kp)
    J = list(FIT)
    say("\nPer joint (2 to 6), over all poses:")
    say("  gravity shortfall, N m, largest  " + "  ".join(f"{v:+6.3f}" for v in
                                                         res["shortfall"][np.abs(res["shortfall"][:, J]).argmax(0), J]))
    say("  = sag, mrad                      " + "  ".join(f"{v:+6.1f}" for v in
                                                         1000 * res["shortfall"][np.abs(res["shortfall"][:, J]).argmax(0), J] / kp[J]))
    say("  friction, N m, middle            " + "  ".join(f"{v:6.3f}" for v in np.median(res["friction"][:, J], 0)))
    say("  = mrad either side of the target " + "  ".join(f"{v:6.1f}" for v in
                                                         1000 * np.median(res["friction"][:, J], 0) / kp[J]))
    w = 1.0 / kp[J]
    total = float(((res["shortfall"][:, J] * w) ** 2).sum())
    say("\nFits (how much of the gravity error each explains, weighed by the sag it causes):")
    for name, f in res["fits"].items():
        left = float(((f["resid"][:, J] * w) ** 2).sum())
        dz = np.array([tool_shift(arm, p["q"], f["resid"][i] / kp)[2] for i, p in enumerate(P)]) * 1000
        line = f"  {name:24s} explains {100 * (1 - left / total) if total > 0 else 0:5.1f}%   worst vertical left {np.abs(dz).max():4.1f} mm"
        if name != "factors":
            line += f"   phone {f['kg'] * 1000:+.0f} g (+-{f['kg_std'] * 1000:.0f})"
        if name != "mass":
            line += "   factors 2-6 " + ",".join(f"{v:.3f}" for v in (factor + f["dfactor"])[1:6])
        if name.startswith("both +"):
            unit = "N m" if "torque" in name else "mrad"
            vals = f["extra"] if "torque" in name else f["extra"] * 1000
            line += f"   {unit} per joint 2-6: " + ", ".join(f"{v:+.3f}" if unit == "N m" else f"{v:+.1f}" for v in vals)
        say(line)
        f["dz_left_mm"] = dz
    chosen = res["fits"][res["chosen"]]
    new_kg = None if phone_kg is None else float(np.clip(phone_kg + chosen["kg"], *gc.PHONE_KG_RANGE))
    new_factor = factor + chosen["dfactor"]
    print_map(P, smap, say)
    worst_before, worst_after = np.abs(smap["before"][:, 2]).max(), np.abs(smap["after"][:, 2]).max()
    low = [i for i, p in enumerate(P) if p["kind"] == "grid" and p["tool"][2] <= min(q["tool"][2] for q in P) + 1e-3]

    say("\nIn plain words:")
    say(f"  Gravity alone moves the fingertip point by up to {worst_before:.1f} mm vertically over these poses "
        f"(middle {np.median(np.abs(smap['before'][:, 2])):.1f} mm).")
    if low:
        say(f"  At the lowest poses ({P[low[0]]['tool'][2] * 100:.0f} cm above the table) it rests "
            f"{np.mean(smap['from_above'][low, 2]):+.1f} mm from where it was sent when it comes down to the pose, as "
            f"in a grasp, of which {np.mean(smap['before'][low, 2]):+.1f} mm is gravity and the rest friction "
            "(the joints stop early as soon as the motor's pull falls below their friction).")
    if res["chosen"] == "factors" and phone_kg is not None:
        say(f"  The poses cannot tell a different phone mass from different gravity factors (mass +-"
            f"{res['fits']['both']['kg_std'] * 1000:.0f} g), so the mass stays and only the factors change.")
    say(f"  With the fitted {'phone mass and ' if res['chosen'] == 'both' else ''}gravity factors the gravity part "
        f"left is at most {worst_after:.1f} mm.")
    verdict = "removed" if worst_after <= tolerance_mm else "position-dependent sag left"
    extras = {k: float(np.abs(v["dz_left_mm"]).max()) for k, v in res["fits"].items() if k.startswith("both +")}
    best = min(extras, key=extras.get)
    what = ("a constant torque per joint added to the gravity feed-forward (what a cable, a spring or a motor's "
            "torque offset gives)" if "torque" in best else
            "a small zero offset per joint in the gravity model (the model's angle and the arm's differ)")
    helps = extras[best] < worst_after - 0.3
    term = res["fits"][best]["extra"]
    detail = (", ".join(f"joint {j + 1} {v:+.2f} N m" for j, v in zip(FIT, term) if abs(v) >= 0.02)
              if "torque" in best else
              ", ".join(f"joint {j + 1} {v * 1000:+.0f} mrad" for j, v in zip(FIT, term) if abs(v) >= 0.005))
    if verdict == "removed":
        say(f"  That is within {tolerance_mm} mm everywhere: one mass and one factor per joint are enough.")
        if helps and extras[best] < 0.5 * worst_after:
            say(f"  Optional: {what} would take it down to {extras[best]:.1f} mm ({detail or 'all small'}). The bridge "
                "has no setting for it.")
    else:
        say(f"  That is more than {tolerance_mm} mm somewhere: one mass and per-joint factors do not remove the part "
            "of the sag that changes from place to place.")
        if helps:
            say(f"  The smallest extra term that helps: {what}: {detail or 'all small'}. With it the worst left would "
                f"be {extras[best]:.1f} mm. The bridge has no setting for it; it would need a small change there.")
        else:
            say("  Neither a constant torque nor a zero offset per joint removes it: a small correction table over the "
                "work area (the after-map above) would be the next step.")
    flags = []
    if new_kg is not None:
        flags.append(f"--phone-kg {new_kg:.3f}")
    flags.append("--gravity-factor " + ",".join(f"{v:.3f}" for v in new_factor))
    say("\nBridge flags to keep: " + " ".join(flags))
    say("  Restart the bridge with them and run this again: the sag map should then read near zero everywhere.")
    return {"verdict": verdict, "chosen": res["chosen"], "phone_kg": new_kg, "gravity_factor": new_factor.tolist(),
            "flags": " ".join(flags), "map": smap, "worst_before_mm": float(worst_before),
            "worst_after_mm": float(worst_after)}


# ------------------------------------------------------------------ running it


def measure_all(bridge, arm, clear, table, hz, pl, args, say=print) -> dict:
    """Every planned pose, one at a time, so that a run that stops keeps what it measured."""
    meas = {"names": [], "q": [], "rising": [], "falling": [], "target": []}
    check = lambda a, b: clear.move_problem(a, b)  # noqa: E731
    try:
        for v in pl["first"]:
            _go(bridge, arm, clear, table, hz, args.speed, v)
        _go(bridge, arm, clear, table, hz, args.speed, START)
        for k, (p, vias) in enumerate(zip(pl["poses"], pl["legs"]), 1):
            m = gc.measure(bridge, arm, table, hz, args.speed, args.settle, say=lambda s: None,
                           poses={p["name"]: p["q"]}, approach={p["name"]: p["approach"]}, via={p["name"]: vias},
                           check=check)
            for key in ("names", "q", "rising", "falling"):
                meas[key].append(m[key][0])
            meas["target"].append(p["q"])
            e = (m["rising"][0] + m["falling"][0]) / 2
            dz = tool_shift(arm, p["q"], e)[2] * 1000
            say(f"  {k:3d}/{len(pl['poses'])} {p['name']:22s} gravity sag {dz:+5.1f} mm vertical   joints 2-6 mrad "
                + " ".join(f"{1000 * v:+5.1f}" for v in e[1:6]))
        for v in pl["back"]:
            _go(bridge, arm, clear, table, hz, args.speed, v)
        _go(bridge, arm, clear, table, hz, args.speed, START)
        meas["verdict"] = "done"
    except KeyboardInterrupt:
        say("interrupted")
        meas["verdict"] = "interrupted"
    except RuntimeError as exc:
        say(f"Stopped: {exc}")
        meas["verdict"] = f"stopped: {exc}"
    return meas


def _go(bridge, arm, clear, table, hz, speed, q_goal) -> None:
    q_goal = np.asarray(q_goal, float)
    q_now = np.asarray(bridge.state()["target"], float)[:6]
    if not gc.clear_of_itself(arm, q_now, q_goal):
        raise RuntimeError(f"the move to {np.round(q_goal, 2).tolist()} would bring the arm against itself: not sent")
    why = clear.move_problem(q_now, q_goal)
    if why:
        raise RuntimeError(f"the move to {np.round(q_goal, 2).tolist()} {why}: not sent")
    ir.move_to(bridge, q_goal, hz, speed=speed, table=table)


def save(path, P, meas, res, summary, kp, factor, payload, args, keep=()) -> None:
    n = len(meas["names"])
    arrays = {"names": np.array(meas["names"]), "target": np.array(meas["target"]).reshape(n, 6),
              "q": np.array(meas["q"]).reshape(n, 6), "rising": np.array(meas["rising"]).reshape(n, 6),
              "falling": np.array(meas["falling"]).reshape(n, 6),
              "approach": np.array([p["approach"] for p in P[:n]]).reshape(n, 6),
              "tool": np.array([p["tool"] for p in P[:n]]).reshape(n, 3), "kp": np.asarray(kp), "factor": np.asarray(factor)}
    info = {"args": vars(args), "verdict": meas["verdict"], "payload": payload, "poses": []}
    if res is not None:
        arrays.update({"shortfall": res["shortfall"], "friction": res["friction"], "g": res["g"], "per_kg": res["per_kg"],
                       "fit_poses": np.asarray(keep, int)})
        for k, v in summary["map"].items():
            arrays[f"map_{k}_mm"] = v
        info["fit"] = {name: {"phone_kg_change": f["kg"], "phone_kg_std": f["kg_std"], "dfactor": f["dfactor"].tolist(),
                              "extra": np.asarray(f["extra"]).tolist(), "worst_vertical_left_mm": float(np.abs(f["dz_left_mm"]).max())}
                       for name, f in res["fits"].items()}
        info["result"] = {k: v for k, v in summary.items() if k != "map"}
    for i in range(n):
        row = {"name": P[i]["name"], "kind": P[i]["kind"], "tool_m": list(map(float, P[i]["tool"])),
               "target": P[i]["q"].tolist(), "orient_deg": P[i]["orient"]}
        if res is not None and i in keep:
            row.update({k: summary["map"][k][list(keep).index(i)].tolist()
                        for k in ("before", "after", "from_above", "from_below")})
        info["poses"].append(row)
    np.savez(path, **arrays)
    Path(path).with_suffix(".json").write_text(json.dumps(info, indent=1, default=lambda o: np.asarray(o).tolist()) + "\n")


def left_out(spec, P) -> dict:
    """{pose index: why} for --exclude: pose numbers as the run printed them (1 = the first measured) or names."""
    out = {}
    for item in (v.strip() for v in (spec or "").split(",")):
        if not item:
            continue
        if item.isdigit() and 1 <= int(item) <= len(P):
            out[int(item) - 1] = "left out by hand (--exclude)"
        else:
            hits = [i for i, p in enumerate(P) if p["name"] == item]
            if not hits:
                raise SystemExit(f"--exclude: no pose {item!r} in this run (numbers run 1 to {len(P)})")
            out.update({i: "left out by hand (--exclude)" for i in hits})
    return out


def outliers(meas, res, kp) -> dict:
    """{index into these poses: why} for poses that no smooth gravity error can explain:
      joint 1   it is never moved by this routine and gravity cannot turn it, so its error must read the same after
                both approaches; if it differs by more than 10 mrad, something pushed or pulled the arm
      residual  after the mass-and-factors fit, a joint is off by more than 8 mrad and more than 6 times the usual
                spread of the other poses (a contact, a snag or a slipped reading, not gravity)"""
    kp = np.asarray(kp, float)[:6]
    J = list(FIT)
    out = {}
    j1 = np.abs(np.asarray(meas["rising"])[:, 0] - np.asarray(meas["falling"])[:, 0])
    for i in np.flatnonzero(j1 > 0.010):
        out[int(i)] = (f"joint 1 (never moved here, and gravity cannot turn it) ended {j1[i] * 1000:.0f} mrad apart "
                       "between the two approaches: something pushed or pulled the arm")
    r = res["fits"]["both"]["resid"][:, J] / kp[J]
    dev = r - np.median(r, axis=0)
    spread = np.maximum(1.4826 * np.median(np.abs(dev), axis=0), 0.002)
    score = np.abs(dev) / spread
    for i in np.flatnonzero((score.max(axis=1) > 6) & (np.abs(dev).max(axis=1) > 0.008)):
        if int(i) not in out:
            k = int(np.argmax(score[i]))
            out[int(i)] = (f"joint {J[k] + 1} is {dev[i, k] * 1000:+.0f} mrad off the fit, {score[i, k]:.0f} times the "
                           "other poses' spread")
    return out


def fit_kept(arm, P, meas, kp, factor, payload, args, say=print) -> tuple:
    """The fit and summary over the poses kept: all but --exclude and, unless --keep-outliers, the poses the outlier
    check flags (checked again after each refit, up to three times). (fit, summary, kept indices, {index: why})."""
    model, model_plus = gc.load_gravity_model(args.end_effector, payload)
    gone = left_out(args.exclude, P)
    for _ in range(4):
        keep = [i for i in range(len(P)) if i not in gone]
        sub = {k: [meas[k][i] for i in keep] for k in ("names", "q", "rising", "falling", "target")}
        res = fit(sub, [P[i] for i in keep], kp, factor, model, model_plus)
        new = {} if args.keep_outliers else {keep[i]: why for i, why in outliers(sub, res, kp).items()}
        if not new:
            break
        gone.update(new)
    if gone:
        say(f"\nLeft out of the fit ({len(gone)} of {len(P)} poses):")
        for i in sorted(gone):
            say(f"  {i + 1:3d} {P[i]['name']:22s} {gone[i]}")
    summary = summarize(arm, [P[i] for i in keep], sub, res, kp, factor, payload, args.tolerance_mm, say)
    summary["left_out"] = {P[i]["name"]: why for i, why in gone.items()}
    return res, summary, keep, gone


def refit(path, args, arm) -> dict:
    """The fit and the printout again, from a saved run (--out of an earlier one): nothing is sent anywhere."""
    z = np.load(path)
    info = json.loads(Path(path).with_suffix(".json").read_text())
    P = [{"name": r["name"], "kind": r.get("kind", "carry" if r["name"].startswith("carry") else "grid"),
          "tool": tuple(r["tool_m"]), "orient": r["orient_deg"], "q": z["target"][i], "approach": z["approach"][i]}
         for i, r in enumerate(info["poses"])]
    meas = {"names": [p["name"] for p in P], "q": z["q"], "rising": z["rising"], "falling": z["falling"],
            "target": z["target"]}
    payload = info.get("payload")
    print(f"Fitting the {len(P)} poses saved in {path} ({info.get('verdict', '')}).")
    res, summary, keep, gone = fit_kept(arm, P, meas, z["kp"], z["factor"], payload, args)
    return {"fit": res, "summary": summary, "poses": P, "kept": keep, "left_out": gone}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    floats = lambda s: tuple(float(v) for v in s.split(","))  # noqa: E731
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--end-effector", default="umi_phone_plate_20deg")
    p.add_argument("--dry-run", action="store_true", help="plan and check everything, print it, move nothing")
    p.add_argument("--no-bridge", action="store_true",
                   help="plan without a bridge, from the folded start with the gripper open (implies --dry-run)")
    p.add_argument("--x", type=floats, default=(0.30, 0.54), help="nearest,farthest in front of the base, m")
    p.add_argument("--nx", type=int, default=3)
    p.add_argument("--y", type=floats, default=(-0.24, 0.24), help="right,left of the base, m")
    p.add_argument("--ny", type=int, default=5)
    p.add_argument("--heights", type=floats, default=(0.05, 0.12, 0.25),
                   help="heights of the point between the fingertips above the table, m")
    p.add_argument("--orientations", default="",
                   help="tilt/lean/roll in degrees, ';' between them, for every height (default: the rollouts' at each "
                        "height); the grid takes them in turn")
    p.add_argument("--all-orientations", action="store_true", help="every orientation at every grid point")
    p.add_argument("--no-carry", dest="carry", action="store_false", help="leave out the three carry poses")
    p.add_argument("--poses-file", default="", help='JSON list of {"name", "tool": [x, y, height], "orient": '
                   '[tilt, lean, roll]} or {"name", "q": [6 joints]} in place of the grid')
    p.add_argument("--table-z", type=float, default=-0.008,
                   help="table surface in the arm base frame, m (default: the highest it is over the work area)")
    p.add_argument("--table-clearance", type=float, default=0.02, help="closest any part may come to the table, m")
    p.add_argument("--back-x", type=float, default=0.0, help="the line (m, in front of the base's centre) that the "
                   "wrist, gripper and phone never cross backwards")
    p.add_argument("--hand-gap", type=float, default=0.01, help="closest the gripper and phone may come to the arm, m")
    p.add_argument("--limit-margin", type=float, default=0.15, help="rad every pose keeps from every joint limit")
    p.add_argument("--approach-rad", type=float, default=0.12, help="how far each pose is approached from, rad")
    p.add_argument("--min-approach-rad", type=float, default=0.06,
                   help="the least it may be cut to near the table (must stay above the friction band, ~0.04)")
    p.add_argument("--speed", type=float, default=0.3, help="peak joint speed of the moves, rad/s")
    p.add_argument("--settle", type=float, default=1.2, help="seconds to stand at each pose before reading it")
    p.add_argument("--tolerance-mm", type=float, default=2.0, help="vertical error the correction should get under")
    p.add_argument("--kp", type=floats, default=None,
                   help="joint stiffnesses, only for a simulated bridge that does not report them")
    p.add_argument("--out", default="gravity_check_workspace.npz")
    p.add_argument("--refit", default="", help="fit and print a saved run (an earlier --out) again; no bridge")
    p.add_argument("--exclude", default="", help="poses to leave out of the fit: numbers as the run printed them, "
                   "or names, ',' between them")
    p.add_argument("--keep-outliers", action="store_true",
                   help="fit every pose, even those the outlier check flags (a push, a snag, a slipped reading)")
    args = p.parse_args(argv)
    args.orientations = [tuple(float(v) for v in o.split("/")) for o in args.orientations.split(";") if o]
    if args.no_bridge:
        args.dry_run = True
    return args


def main(argv=None):
    args = parse_args(argv)
    arm = kc.load_arm(end_effector=args.end_effector)
    if args.refit:
        return refit(args.refit, args, arm)
    bridge, info, st = None, {}, {}
    if args.no_bridge:
        hz, kp, factor, payload = 20.0, np.array([80.0, 80, 80, 10, 10, 10]), np.array([1.0, 1.1, 1.1, 1.2, 1, 1]), None
        q_now, opening = START.copy(), 1.0
        print("No bridge: planning from the folded start with the gripper open.")
    else:
        bridge = YamBridge(args.host, args.port)
        info = bridge.info()
        hz = float(info["hz"])
        gains = info.get("gains") or {}
        if "kp" not in gains and args.kp is not None and info.get("sim"):
            gains = {**gains, "kp": list(args.kp)}
        if "kp" not in gains or "gravity_comp_factor" not in gains:
            sys.exit("This bridge does not report its gains (kp, gravity_comp_factor): nothing to measure against. "
                     "(A simulated bridge may be given --kp.)")
        kp, factor = np.asarray(gains["kp"], float)[:6], np.asarray(gains["gravity_comp_factor"], float)[:6]
        st = bridge.state()
        if not st.get("robot_ok", True) or st.get("teleop"):
            sys.exit("The bridge is in teleop or its robot has stopped: not started.")
        payload = st.get("payload")
        q_now = np.asarray(st["joint_pos"], float)[:6]
        opening = float(np.clip(np.asarray(st["target"], float)[6], 0, 1)) if len(st["target"]) > 6 else 1.0
        print(f"Bridge gains: kp {kp.tolist()}, gravity factor {factor.tolist()}"
              + (" (simulated arm)" if info.get("sim") else ""))
        print("Payload in the bridge's gravity model: "
              + (f"phone {'on' if payload['phone_on'] else 'off'}, {payload['phone_kg'] * 1000:.0f} g"
                 if payload else "i2rt's stock model"))
    clear = Clearances(arm, args.table_z, args.table_clearance, args.back_x, opening, args.hand_gap)
    pl = plan(arm, clear, args, q_now, hz)
    print_plan(pl, args)
    if args.dry_run or pl["first"] is None or not pl["poses"]:
        if bridge is not None:
            bridge.close()
        if not args.dry_run:
            sys.exit("Nothing to measure: not started.")
        return pl

    table = ir.TableGuard(arm, args.table_z, args.table_clearance)
    res = bridge.arm()
    if res.get("refused"):
        sys.exit(f"The bridge refused to arm: {res['refused']}")
    print("\nArmed. Ctrl+C disarms (the arm holds where it is).")
    t0 = time.monotonic()
    try:
        meas = measure_all(bridge, arm, clear, table, hz, pl, args)
    finally:
        bridge.disarm()
    print(f"Disarmed after {(time.monotonic() - t0) / 60:.1f} min.")
    P = pl["poses"][:len(meas["names"])]
    summary, res = None, None
    keep = []
    if len(P) >= 3:
        res, summary, keep, _ = fit_kept(arm, P, meas, kp, factor, payload, args)
    else:
        print("Too few poses measured to fit anything.")
    if meas["names"]:
        save(args.out, pl["poses"], meas, res, summary, kp, factor, payload, args, keep)
        print(f"Saved every measurement and the fit to {args.out} and {Path(args.out).with_suffix('.json')}")
    bridge.close()
    return {"plan": pl, "meas": meas, "fit": res, "summary": summary, "kept": keep}


if __name__ == "__main__":
    main()
