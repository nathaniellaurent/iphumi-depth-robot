"""Does the tape behave physically when the gripper runs into it? Scripted pushes, no policy.

    python bridge/sim_contact_check.py
    python bridge/sim_contact_check.py --ideal tracking

Three pushes, each driven through the same motor model as the rollouts (Plant.command, 100 Hz commands along
minimum-jerk joint paths from IK):
  sweep        the open fingers, 15 mm above the table, sweep sideways through the tape's wall at about 0.2 m/s
  press_top    the closed fingertips pushed down onto the top of the tape's wall, aimed 25 mm into it
  press_table  the closed fingertips aimed 20 mm into the table right next to the tape (what --no-table-limit allows)
Measured: the tape's peak speed and peak height above where it lay, the deepest overlap between any two bodies
(contact penetration) and the largest contact force on the tape.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import iphumi_rollout as ir  # noqa: E402
import sim_grasp_check as gc  # noqa: E402
import sim_rollout as sr  # noqa: E402
import sim_world as sw  # noqa: E402
from yam_console import kinematics_core as kc  # noqa: E402


def watch(world, stats):
    m, d = world.plant.model, world.plant.data
    tb = m.body("tape").id
    a = world.tape_adr
    v = np.linalg.norm(d.qvel[m.jnt_dofadr[m.joint("tape_free").id]:][:3])
    stats["speed"] = max(stats["speed"], float(v))
    stats["height"] = max(stats["height"], float(d.qpos[a + 2] - stats["z0"]))
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        stats["pen"] = max(stats["pen"], float(-c.dist))
        if tb in (m.geom_bodyid[c.geom[0]], m.geom_bodyid[c.geom[1]]):
            mujoco.mj_contactForce(m, d, i, f6)
            stats["force"] = max(stats["force"], float(abs(f6[0])))


def drive(world, arm, X, q_from, T_tcp, grip, seconds, stats):
    tr = kc.solve_ik_trace(arm, T_tcp @ np.linalg.inv(X), q_from[:6], max_iters=600)
    q_to = np.r_[tr.q_final, grip]
    n = max(1, int(seconds * 100))
    prev = q_from.copy()
    for i in range(1, n + 1):
        s = i / n
        s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        q = q_from + s * (q_to - q_from)
        world.plant.command(q, (q - prev) * 100 * np.r_[np.ones(6), 0.0])
        prev = q
        for _ in range(10):
            world.plant.advance(0.001)
            watch(world, stats)
    return q_to


def push(world, arm, X, kind):
    s = world.scene
    tape_xy = np.array([0.43, 0.06])
    world.place(np.r_[0.0, 0.445, 0.14, 0.096, 0.0, 0.0, 0.92], tape_xy, [0.45, -0.25])
    zt = float(s.table_z(*tape_xy))
    r_mid = (s.tape_inner_d + s.tape_outer_d) / 4
    stats = {"speed": 0.0, "height": 0.0, "pen": 0.0, "force": 0.0, "z0": float(world.tape_pose()[0][2])}
    q = world.plant.q7()
    y_closing = np.array([0, 1.0, 0])
    if kind == "sweep":
        start = np.r_[tape_xy + [0.0, -0.12], zt + 0.015]
        q = drive(world, arm, X, q, gc.tcp_target(start + [0, 0, 0.1], y_closing), 0.92, 2.0, stats)
        q = drive(world, arm, X, q, gc.tcp_target(start, y_closing), 0.92, 1.0, stats)
        stats = {**stats, "speed": 0.0, "height": 0.0, "pen": 0.0, "force": 0.0}
        q = drive(world, arm, X, q, gc.tcp_target(start + [0, 0.24, 0], y_closing), 0.92, 1.2, stats)
    else:
        over = np.r_[tape_xy + r_mid * y_closing[:2] + ([0, 0.0] if kind == "press_top" else [-0.075, 0.0]), 0.0]
        depth = (zt + s.tape_height - 0.025) if kind == "press_top" else zt - 0.020
        q = drive(world, arm, X, q, gc.tcp_target(over + [0, 0, zt + 0.12], y_closing), 0.0, 2.0, stats)
        stats = {**stats, "speed": 0.0, "height": 0.0, "pen": 0.0, "force": 0.0}
        q = drive(world, arm, X, q, gc.tcp_target(over + [0, 0, depth], y_closing), 0.0, 1.5, stats)
        q = drive(world, arm, X, q, gc.tcp_target(over + [0, 0, depth], y_closing), 0.0, 1.0, stats)
    moved = float(np.linalg.norm(world.tape_pose()[0][:2] - tape_xy) * 1000)
    return {"push": kind, "tape_peak_speed_m_s": round(stats["speed"], 3), "tape_peak_rise_mm": round(stats["height"] * 1000, 1),
            "deepest_penetration_mm": round(stats["pen"] * 1000, 2), "peak_contact_force_on_tape_N": round(stats["force"], 1),
            "tape_moved_mm": round(moved, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ideal", action="append", default=[])
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    ideal = [x for v in args.ideal for x in v.split(",") if x]
    world = sr.World(sw.Params.load().idealized(ideal), sw.Scene.load())
    arm = kc.load_arm(end_effector=sw.END_EFFECTOR)
    meta = json.loads((sr.REPO.parent / "training/data/lerobot/tape-bowl-v3/meta/iphumi.json").read_text())
    X = ir.tcp_in_site(arm, np.array(meta["tcp_pose_in_arkit_frame"]))
    res = [push(world, arm, X, k) for k in ("sweep", "press_top", "press_table")]
    for r in res:
        print({"ideal": ideal, **r}, flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"ideal": ideal, "pushes": res}, indent=1))


if __name__ == "__main__":
    main()
