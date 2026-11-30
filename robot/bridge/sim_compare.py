"""The same measures on real rollout logs and sim rollout logs, side by side.

    python bridge/sim_compare.py --real 234558 234652 234740 234819 234858 234931 235016 235208 --sim <dir> [<dir> ...]

Per run, from the log alone (so real and sim are measured the same way):
  speed        fingertip speed while moving (median and 90th percentile, mm/s), and how much of the policy's own motion
               the arm played per second (chunk_clock: 1.0 = demonstration speed)
  slowed       median factor by which chunks were stretched to fit the bridge's speed limit
  closes       grasp attempts: the measured gripper going from > 0.6 to < 0.35; per minute
  close height fingertip point (grasp_site, FK of the measured joints) above the table plane at each close, mm
  lowest       lowest fingertip height above the table before the first close, mm
  delay        hand-over delay (bridge steps) and inference time
  limits       chunks cut by the table or IK limit
Sim runs also have the ground truth: success, tape lifted, grasps that held the tape.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import sim_rollout as sr  # noqa: E402
import sim_world as sw  # noqa: E402


def measures(log: dict, arm, scene: sw.Scene) -> dict:
    from yam_console import kinematics_core as kc

    M = np.asarray(log["measured"])
    st = np.asarray(log["step"])
    k0 = int(np.asarray(log["chunk_k0"])[0]) if "chunk_k0" in log and len(log["chunk_k0"]) else int(st[0])
    keep = st >= k0
    M, st = M[keep], st[keep]
    if len(M) < 20:
        return {}
    P = np.array([kc.fk(arm, q[:6])[:3, 3] for q in M])
    h = (P[:, 2] - scene.table_z(P[:, 0], P[:, 1])) * 1000
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) * 20 * 1000
    moving = v[v > 10]
    closes = sr.close_events({"measured": M, "step": st})
    span = (st[-1] - st[0]) / 20.0
    first = closes[0]["step"] if closes else st[-1]
    clock = np.asarray(log.get("chunk_clock", [np.nan]))
    kk = np.asarray(log.get("chunk_k0", [k0]))
    out = {"seconds": float(span), "chunks": int(len(log.get("chunk_k0", []))),
           "tip_speed_mm_s_median": float(np.median(moving)) if len(moving) else float("nan"),
           "tip_speed_mm_s_p90": float(np.percentile(moving, 90)) if len(moving) else float("nan"),
           "policy_seconds_per_second": float(clock[-1] / 20.0 / max((kk[-1] - kk[0]) / 20.0, 1e-6)) if len(clock) > 1 else float("nan"),
           "slowed_median": float(np.median(log["chunk_slow"])) if "chunk_slow" in log else float("nan"),
           "closes": len(closes), "closes_per_min": float(len(closes) / max(span, 1e-6) * 60),
           "close_heights_mm": [round(c["tip_above_table_mm"], 1) for c in closes],
           "first_close_s": float(closes[0]["t"]) if closes else float("nan"),
           "lowest_before_first_close_mm": float(h[st <= first].min()),
           "lowest_mm": float(h.min()),
           "delay_median": float(np.median(log["chunk_delay"][~np.asarray(log["chunk_fresh"])])) if "chunk_delay" in log and (~np.asarray(log["chunk_fresh"])).any() else float("nan"),
           "infer_ms_median": float(np.median(log["chunk_infer_s"]) * 1000) if "chunk_infer_s" in log else float("nan"),
           "table_limit_chunks": int(np.sum(np.asarray(log.get("chunk_limit", [])) == "table")),
           "ik_limit_chunks": int(np.sum(np.asarray(log.get("chunk_limit", [])) == "ik"))}
    if "sim_summary" in log:
        s = json.loads(str(log["sim_summary"]))
        out.update({k: s.get(k) for k in ("success", "lifted", "max_lift_mm", "grasps_holding", "tape_moved_mm")})
        out["close_tip_below_tape_top_mm"] = [round(e["tip_below_tape_top_mm"], 1) for e in s.get("close_events", [])]
        out["close_tip_to_tape_axis_mm"] = [round(e["tip_to_tape_axis_mm"], 1) for e in s.get("close_events", [])]
    return out


def pooled(rows: list) -> dict:
    def med(k):
        v = [r[k] for r in rows if k in r and r[k] is not None and np.isfinite(r[k])]
        return (float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75)), len(v)) if v else None

    ch = [h for r in rows for h in r.get("close_heights_mm", [])]
    out = {k: med(k) for k in ("tip_speed_mm_s_median", "tip_speed_mm_s_p90", "policy_seconds_per_second",
                               "slowed_median", "closes_per_min", "first_close_s", "lowest_before_first_close_mm",
                               "delay_median", "infer_ms_median")}
    out["close_height_mm_all"] = ((float(np.median(ch)), float(np.percentile(ch, 25)), float(np.percentile(ch, 75)), len(ch))
                                  if ch else None)
    out["runs"] = len(rows)
    out["runs_with_a_close"] = sum(1 for r in rows if r.get("closes"))
    if any("success" in r for r in rows):
        out["success"] = f"{sum(bool(r.get('success')) for r in rows)}/{len(rows)}"
        out["lifted"] = f"{sum(bool(r.get('lifted')) for r in rows)}/{len(rows)}"
        b = [x for r in rows for x in r.get("close_tip_below_tape_top_mm", [])]
        out["close_tip_below_tape_top_mm"] = (float(np.median(b)), len(b)) if b else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", nargs="*", default=[])
    ap.add_argument("--sim", nargs="*", default=[])
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    from yam_console import kinematics_core as kc

    arm = kc.load_arm(end_effector=sw.END_EFFECTOR)
    scene = sw.Scene.load()
    res = {}
    if args.real:
        rows = []
        for r in args.real:
            d = dict(np.load(sr.real_log_path(r)))
            m = measures(d, arm, scene)
            m["run"] = r
            rows.append(m)
        res["real"] = {"pooled": pooled(rows), "runs": rows}
    for s in args.sim:
        rows = []
        for f in sorted(Path(s).rglob("sim_rollout-*.npz")):
            m = measures(dict(np.load(f)), arm, scene)
            m["run"] = f.stem
            rows.append(m)
        res[Path(s).name] = {"pooled": pooled(rows), "runs": rows}
    for k, v in res.items():
        print(f"== {k}")
        print(json.dumps(v["pooled"], indent=None, default=float))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
