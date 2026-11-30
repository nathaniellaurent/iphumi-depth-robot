"""Does a grasp of the tape roll succeed or fail in the sim for the right reasons?

    python bridge/sim_grasp_check.py

Scripted grasps, no policy: the fingers come straight down over the tape's wall (one finger in the hole, one outside,
closing across the wall) to a given fingertip height above the table, close to the command the real gripper holds the
tape at (0.118, a 10 mm gap), and lift 12 cm. Also: closing with the fingers centred over the hole, and over the wall
but rotated 90 deg (closing along the wall). The arm is driven through the same motor model as in the rollouts
(Plant.command), along minimum-jerk joint paths from IK. Prints whether the tape came up and how far.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import iphumi_rollout as ir  # noqa: E402
import sim_rollout as sr  # noqa: E402
import sim_world as sw  # noqa: E402
from yam_console import kinematics_core as kc  # noqa: E402


PITCH = np.radians(60)  # fingers pointing forward and 60 deg down, as the demonstrations approach the tape


def tcp_target(p, closing_dir):
    """Dataset-TCP pose: z (out of the fingers) forward and PITCH down, x (the closing axis) along closing_dir."""
    z = np.array([np.cos(PITCH), 0, -np.sin(PITCH)])
    x = np.asarray(closing_dir, float)
    x = x - x.dot(z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    if y[2] > 0:  # the fingers are symmetric: pick the sign that keeps the phone above the fingers, as on the arm
        x, y = -x, -y
    T = np.eye(4)
    T[:3, :3] = np.c_[x, y, z]
    T[:3, 3] = p
    return T


def move(world, arm, X, q_from, T_tcp, grip, seconds, rec):
    tr = kc.solve_ik_trace(arm, T_tcp @ np.linalg.inv(X), q_from[:6], max_iters=600)
    q_to = np.r_[tr.q_final, grip]
    n = int(seconds * 100)
    for i in range(1, n + 1):
        s = i / n
        s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        q = q_from + s * (q_to - q_from)
        world.plant.command(q, np.zeros(7))
        world.plant.advance(0.01)
        rec.append(world.tape_pose()[0][2])
    return q_to, bool(tr.converged)


def trial(world, arm, X, tape_xy, height, mode):
    s = world.scene
    q0 = np.r_[0.0, 0.45, 0.16, 0.07, 0.0, 0.0, 0.92]
    world.place(q0, tape_xy, [0.45, -0.25])
    zt = float(s.table_z(*tape_xy))
    r_mid = (s.tape_inner_d + s.tape_outer_d) / 4
    radial = np.array([0.0, 1.0, 0.0])  # grab the wall on the tape's +y side
    if mode == "wall":
        p, closing = np.r_[np.asarray(tape_xy) + r_mid * radial[:2], zt + height], radial
    elif mode == "wall_rotated":  # over the front wall, closing along it instead of across it
        p, closing = np.r_[np.asarray(tape_xy) + [r_mid, 0], zt + height], np.array([0, 1.0, 0])
    else:  # over the hole's centre
        p, closing = np.r_[tape_xy, zt + height], radial
    rec = []
    q, ok1 = move(world, arm, X, world.plant.q7(), tcp_target(p + [0, 0, 0.12], closing), 0.92, 2.0, rec)
    q, ok2 = move(world, arm, X, q, tcp_target(p, closing), 0.92, 1.5, rec)
    q, _ = move(world, arm, X, q, tcp_target(p, closing), 0.118, 1.0, rec)
    q, _ = move(world, arm, X, q, tcp_target(p, closing), 0.118, 0.3, rec)
    q, _ = move(world, arm, X, q, tcp_target(p + [0, 0, 0.12], closing), 0.118, 2.0, rec)
    q, _ = move(world, arm, X, q, tcp_target(p + [0, 0, 0.12], closing), 0.118, 0.5, rec)
    lift = (world.tape_pose()[0][2] - rec[0]) * 1000
    return {"mode": mode, "tip_height_mm": round(height * 1000), "ik_ok": ok1 and ok2, "lift_mm": round(lift, 1),
            "lifted": bool(lift > 80), "gripper_measured": round(float(world.plant.q7()[6]), 3)}


def main():
    params = sw.Params.load()
    world = sr.World(params, sw.Scene.load())
    arm = kc.load_arm(end_effector=sw.END_EFFECTOR)
    meta = json.loads((sr.REPO.parent / "training/data/lerobot/tape-bowl-v2/meta/iphumi.json").read_text())
    X = ir.tcp_in_site(arm, np.array(meta["tcp_pose_in_arkit_frame"]))
    res = []
    for mode, heights in (("wall", [0.005, 0.012, 0.020, 0.024, 0.028, 0.031, 0.034, 0.040, 0.048]), ("hole", [0.012, 0.030]),
                          ("wall_rotated", [0.015])):
        for h in heights:
            r = trial(world, arm, X, [0.43, 0.06], h, mode)
            res.append(r)
            print(r, flush=True)
    out = sw.SIM_OUT / "grasp_check.json"
    out.write_text(json.dumps({"tape_height_mm": world.scene.tape_height * 1000, "trials": res}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
