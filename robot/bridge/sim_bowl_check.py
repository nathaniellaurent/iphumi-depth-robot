"""How often, how far and by what the bowl gets pushed in sim rollouts on disk.

    python bridge/sim_bowl_check.py [<rollouts folder> ...]

For every sim rollout log (sim_rollout-*.npz with the sim's ground truth): the bowl's largest displacement from where
it was placed, when it first moved by more than 5 mm, what part of the arm or gripper was touching it at that moment
(the scene is rebuilt at that instant from the logged joints and the logged tape and bowl poses, and MuJoCo's
contact list is read), and the phase of the episode then: before the first close, carrying the lifted tape, or other.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import sim_rollout as sr  # noqa: E402
import sim_world as sw  # noqa: E402


def main():
    roots = [Path(p) for p in sys.argv[1:]] or [sw.SIM_OUT / "rollouts"]
    files = sorted(f for r in roots for f in r.rglob("sim_rollout-*.npz") if "superseded" not in str(f))
    world = sr.World(sw.Params.load(), sw.Scene.load())
    m, d = world.plant.model, world.plant.data
    bowl = m.body("bowl").id
    rows, parts = [], Counter()
    for f in files:
        try:
            log = dict(np.load(f))
        except Exception:
            continue
        if "sim_bowl_pos" not in log:
            continue
        t, bp, tp = log["sim_t"], log["sim_bowl_pos"], log["sim_tape_pos"]
        disp = np.linalg.norm(bp[:, :2] - bp[0, :2], axis=1) * 1000
        row = {"file": f.parent.name + "/" + f.stem[-5:], "bowl_moved_max_mm": round(float(disp.max()), 1)}
        moved = np.nonzero(disp > 5)[0]
        if len(moved):
            i = int(moved[0])
            j = max(i - 5, 0)  # 50 ms before it had moved 5 mm: the push is under way
            steps = log["step"] - log["step"][0]
            r = int(np.clip(np.searchsorted(steps / 20.0, t[j]), 0, len(steps) - 1))
            q = log["measured"][r]
            d.qpos[:] = 0
            d.qpos[world.plant.jadr] = q[:6]
            d.qpos[world.plant.fadr] = q[6] * sw.FINGER_TRAVEL
            a, b = world.tape_adr, world.bowl_adr
            d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = tp[j], log["sim_tape_quat"][j]
            d.qpos[b:b + 3] = bp[j]
            d.qpos[b + 3:b + 7] = [1, 0, 0, 0]
            mujoco.mj_forward(m, d)
            touch = set()
            for k in range(d.ncon):
                c = d.contact[k]
                b1, b2 = m.geom_bodyid[c.geom[0]], m.geom_bodyid[c.geom[1]]
                if bowl in (b1, b2) and c.dist < 0.004:
                    other = c.geom[1] if b1 == bowl else c.geom[0]
                    touch.add(m.body(m.geom_bodyid[other]).name)
            closes = [e["t"] for e in json.loads(str(log["sim_summary"])).get("close_events", [])] if "sim_summary" in log else []
            lift = tp[j, 2] - tp[0, 2]
            phase = ("carrying the tape" if lift > 0.02 else "before the first close" if not closes or t[j] < closes[0]
                     else "after a close, tape on the table")
            tip = world.plant.data.site("grasp_site").xpos
            row.update({"first_moved_s": round(float(t[i]), 1), "touching": sorted(touch) or ["(nothing within 4 mm)"],
                        "phase": phase, "fingertip_above_table_mm": round(float((tip[2] - world.scene.table_z(tip[0], tip[1])) * 1000), 1),
                        "bowl_rim_above_table_mm": round(world.scene.bowl_height * 1000, 1)})
            for p in row["touching"]:
                parts[p] += 1
        rows.append(row)
    n = len(rows)
    pushed = [r for r in rows if r["bowl_moved_max_mm"] > 5]
    summary = {"episodes": n, "bowl_moved_over_5mm": len(pushed), "over_20mm": sum(r["bowl_moved_max_mm"] > 20 for r in rows),
               "median_max_move_mm_when_moved": float(np.median([r["bowl_moved_max_mm"] for r in pushed])) if pushed else 0.0,
               "touching_parts": dict(parts), "phases": dict(Counter(r["phase"] for r in pushed))}
    out = sw.SIM_OUT / "bowl_check.json"
    out.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    for r in pushed:
        print(r)


if __name__ == "__main__":
    main()
