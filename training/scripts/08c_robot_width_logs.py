"""The robot's gripper in the rollout logs: the width the policy was given (Test 2) and how long a close takes (Test 3).

Reads robot/runs/iphumi_rollout-*.npz (bridge log columns: step, desired = the planned row before
the bridge's rate limit, target = after it, measured = the motor; column 6 is the gripper, 0 closed .. 1 open).
One log row per bridge step = one policy step = 0.05 s.

The rollout gives the policy  width = WidthMap.width(measured gripper at the observation step)  (iphumi_rollout.py),
WidthMap.width(c) = (width_open - width_closed) / hand_gap_open * (gap_closed + c (gap_open - gap_closed)) + width_closed,
with (gap_closed, gap_open) the arm model's finger gaps (decode.arm_gap_range for umi_phone_plate_20deg; computed
once from the model and passed in here as --arm-gap-closed / --arm-gap-open).

Test 2 compares that width with the dataset's (per session, from 08b's tables) when the gripper is
  open      measured >= 0.8
  closed    target below 0.35 and steady (changed < 0.01 over the last 10 steps); "blocked" when the measured stays
            more than --blocked-margin above the target (something between the fingers), "free" otherwise.
Test 3 finds every commanded close: the desired gripper falls by more than 0.3 within 1.5 s. Start = last step at
the top of that fall (within 0.02 of the top); measured travel = measured at the start minus the lowest measured in the
next 3 s (before the desired rises again). Times to 50% and 90% of the measured travel, and the same for desired and
target, counted from the start.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

DT = 0.05


def width_of(c, a):
    scale = (a.width_open - a.width_closed) / a.hand_gap_open
    return a.width_closed + scale * (a.arm_gap_closed + np.asarray(c, float) * (a.arm_gap_open - a.arm_gap_closed))


def first_at_or_below(x, thr, start=0):
    idx = np.nonzero(x[start:] <= thr)[0]
    return start + int(idx[0]) if len(idx) else -1


def closes(d, des, tg, me):
    out = []
    n = len(des)
    i = 0
    while i < n - 1:
        top_win = des[max(0, i - 30):i + 1]
        hi = top_win.max()
        j_end = min(n, i + 30)
        if hi > 0.5 and des[i] < hi - 0.3 and np.all(des[max(0, i - 30):i] >= des[i]):
            k_top = max(0, i - 30) + int(np.nonzero(top_win >= hi - 0.02)[0][-1])
            lo_end = k_top + 60
            rise = np.nonzero(des[i:min(n, lo_end)] > des[i] + 0.3)[0]
            stop = min(n, lo_end, i + int(rise[0]) if len(rise) else n)
            seg_d = des[k_top:stop]
            d_lo = seg_d.min()
            m0, m1 = me[k_top], me[k_top:stop].min()
            t_lo = tg[k_top:stop].min()
            tr_m, tr_d, tr_t = m0 - m1, des[k_top] - d_lo, tg[k_top] - t_lo
            rec = {"k_top": k_top, "step": int(d["step"][k_top]), "desired_top": des[k_top], "desired_low": d_lo,
                   "target_low": t_lo, "measured_top": m0, "measured_low": m1, "n_steps_window": stop - k_top}
            for nm, x, top, tr in (("desired", des, des[k_top], tr_d), ("target", tg, tg[k_top], tr_t),
                                   ("measured", me, m0, tr_m)):
                for f in (0.5, 0.9):
                    k = first_at_or_below(x[:stop], top - f * tr, k_top) if tr > 0.05 else -1
                    rec[f"{nm}_{int(f * 100)}_s"] = (k - k_top) * DT if k >= 0 else np.nan
            rec["lag50_s"] = rec["measured_50_s"] - rec["target_50_s"]
            rec["lag90_s"] = rec["measured_90_s"] - rec["target_90_s"]
            rec["rate_limited_steps"] = int(np.sum(np.abs(tg[k_top:stop] - des[k_top:stop]) > 0.005))
            rec["fastest_possible_s"] = tr_m / 2.0  # the bridge's default --max-gripper-speed, 2.0 per s
            # end of the window: is the measured held above the target (something between the fingers)?
            rec["final_gap"] = me[stop - 1] - tg[stop - 1]
            out.append(rec)
            i = stop
        else:
            i += 1
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="rollout .npz logs")
    p.add_argument("--step-mode-runs", nargs="*", default=[], help="file stems run with --step-mode (pauses)")
    p.add_argument("--width-open", type=float, default=0.1027)
    p.add_argument("--width-closed", type=float, default=0.0)
    p.add_argument("--hand-gap-open", type=float, default=0.092)
    p.add_argument("--arm-gap-closed", type=float, required=True)
    p.add_argument("--arm-gap-open", type=float, required=True)
    p.add_argument("--blocked-margin", type=float, default=0.03)
    p.add_argument("--sessions-csv", default="outputs/eval/relabel_validation/t4_sessions.csv")
    p.add_argument("--root", default="data/lerobot/tape-bowl-v3")
    p.add_argument("--out-dir", default="outputs/eval/relabel_validation")
    a = p.parse_args()
    out = Path(a.out_dir)

    print(f"WidthMap: command 0 -> {1000 * width_of(0, a):.1f} mm, 0.92 -> {1000 * width_of(0.92, a):.1f} mm, "
          f"1 -> {1000 * width_of(1, a):.1f} mm; the policy's widths are sent as commands clipped to [0, 1]: "
          f"width {1000 * width_of(1, a):.1f} mm and above all become 1")

    obs_rows, close_rows, steady = [], [], []
    for f in a.runs:
        d = np.load(f)
        stem = Path(f).stem
        step_mode = stem in a.step_mode_runs
        st = d["step"]
        des, tg, me = d["desired"][:, 6], d["target"][:, 6], d["measured"][:, 6]
        row_of = {int(s): i for i, s in enumerate(st)}
        k0 = d["chunk_k0"]
        if "step_policy_step" in d.files:
            pmap = dict(zip(d["step_policy_step"].tolist(), d["step_bridge_step"].tolist()))
            bsteps = [pmap.get(int(k), -1) for k in k0]
        else:
            bsteps = [int(k) for k in k0]
        kind = "depth" if "chunk_depth_fx" in d.files else "rgb"
        for c, (k, b) in enumerate(zip(k0, bsteps)):
            if b in row_of:
                i = row_of[b]
                obs_rows.append({"run": stem, "policy": kind, "chunk": c, "k0": int(k), "bridge_step": b,
                                 "measured_cmd": me[i], "target_cmd": tg[i], "state_width_mm": 1000 * width_of(me[i], a),
                                 "asked_row0_mm": 1000 * d["chunk_width_asked"][c, 0]})
        # steady samples for Test 2: open, closed-free, closed-blocked (whole log, not only observation steps)
        for i in range(10, len(me)):
            if me[i] >= 0.8:
                steady.append((stem, "open", me[i], tg[i]))
            elif tg[i] < 0.35 and np.ptp(tg[i - 10:i + 1]) < 0.01:
                cls = "closed_blocked" if me[i] - tg[i] > a.blocked_margin else "closed_free"
                steady.append((stem, cls, me[i], tg[i]))
        for r in closes(d, des, tg, me):
            r.update({"run": stem, "policy": kind, "step_mode": step_mode,
                      "blocked": r["final_gap"] > a.blocked_margin})
            close_rows.append(r)

    def write(path, rows):
        keys = list(rows[0].keys())
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(keys)
            for r in rows:
                w.writerow([f"{v:.4f}" if isinstance(v, (float, np.floating)) else v for v in (r[k] for k in keys)])

    write(out / "t2_policy_state_width.csv", obs_rows)
    write(out / "t3_robot_closes.csv", close_rows)

    # ---- Test 2 summary
    sess = list(csv.DictReader(open(a.sessions_csv)))
    print("\nTest 2. Width the policy was given (state) at its observations, mm, by gripper state at that moment")
    obs_w = np.array([r["state_width_mm"] for r in obs_rows])
    obs_m = np.array([r["measured_cmd"] for r in obs_rows])
    for nm, sel in (("open (meas >= 0.8)", obs_m >= 0.8), ("middle", (obs_m < 0.8) & (obs_m > 0.3)),
                    ("closed (meas <= 0.3)", obs_m <= 0.3)):
        x = obs_w[sel]
        if len(x):
            print(f"   {nm:22s} n {len(x):4d}  p10 {np.percentile(x, 10):6.1f}  median {np.median(x):6.1f}  "
                  f"p90 {np.percentile(x, 90):6.1f}")
    t2 = []
    print("\n   steady log samples (every bridge step, all runs), state width mm:")
    for cls in ("open", "closed_free", "closed_blocked"):
        m = np.array([s[2] for s in steady if s[1] == cls])
        t = np.array([s[3] for s in steady if s[1] == cls])
        runs = sorted({s[0][-6:] for s in steady if s[1] == cls})
        if not len(m):
            continue
        w = 1000 * width_of(m, a)
        wt = 1000 * width_of(t, a)
        row = {"class": cls, "n_steps": len(m), "runs": " ".join(runs), "width_p10_mm": np.percentile(w, 10),
               "width_median_mm": np.median(w), "width_p90_mm": np.percentile(w, 90),
               "target_width_median_mm": np.median(wt)}
        t2.append(row)
        print(f"   {cls:15s} n {len(m):5d}  measured width p10 {row['width_p10_mm']:6.1f} median "
              f"{row['width_median_mm']:6.1f} p90 {row['width_p90_mm']:6.1f}   (target width median "
              f"{row['target_width_median_mm']:5.1f})  runs {runs}")
    open_rows = [s for s in steady if s[1] == "open"]
    plateau = np.array([s[2] for s in open_rows])
    print(f"   open samples at the start pose 0.915-0.925: {np.mean((plateau > 0.915) & (plateau < 0.925)) * 100:.0f}%,"
          f" max measured {plateau.max():.3f} = {1000 * width_of(plateau.max(), a):.1f} mm")
    rob = {r["class"]: r["width_median_mm"] for r in t2}
    print("\n   offsets, robot median minus dataset session median, mm:")
    comp = []
    for s in sess:
        o = float(s["open_mm_median"])
        tape = float(s["tape_hold_mm_median"])
        row = {"session": s["session"], "dataset_open_mm": o, "robot_open_mm": rob.get("open", np.nan),
               "open_offset_mm": rob.get("open", np.nan) - o, "dataset_tape_mm": tape,
               "robot_closed_blocked_mm": rob.get("closed_blocked", np.nan),
               "blocked_offset_mm": rob.get("closed_blocked", np.nan) - tape,
               "robot_closed_free_mm": rob.get("closed_free", np.nan),
               "dataset_on_nothing_mm": float(s["on_nothing_closed_mm_median"]) if s["on_nothing_closed_mm_median"] != "nan" else np.nan}
        comp.append(row)
        print(f"   {s['session']:34s} open: dataset {o:6.1f} robot {row['robot_open_mm']:6.1f} offset "
              f"{row['open_offset_mm']:+5.1f} | closed on tape: dataset {tape:5.1f} robot (blocked) "
              f"{row['robot_closed_blocked_mm']:5.1f} offset {row['blocked_offset_mm']:+5.1f}")
    write(out / "t2_width_units.csv", t2)
    write(out / "t2_width_offsets_by_session.csv", comp)

    # ---- Test 3 summary
    print("\nTest 3. Commanded closes (desired falls by > 0.3 within 1.5 s); seconds from the start of the fall")
    for label, sel in (("full speed, free", lambda r: not r["step_mode"] and not r["blocked"]),
                       ("full speed, blocked", lambda r: not r["step_mode"] and r["blocked"]),
                       ("full speed, all", lambda r: not r["step_mode"]),
                       ("step mode, all", lambda r: r["step_mode"])):
        rs = [r for r in close_rows if sel(r)]
        if not rs:
            continue
        print(f"   {label}: {len(rs)} closes, runs {sorted({r['run'][-6:] for r in rs})}")
        for key in ("desired_50_s", "desired_90_s", "target_50_s", "target_90_s", "measured_50_s", "measured_90_s",
                    "lag50_s", "lag90_s", "rate_limited_steps", "fastest_possible_s"):
            x = np.array([r[key] for r in rs], float)
            x = x[np.isfinite(x)]
            if len(x):
                print(f"      {key:15s} n {len(x):3d}  p10 {np.percentile(x, 10):5.2f}  median {np.median(x):5.2f}  "
                      f"p90 {np.percentile(x, 90):5.2f}")
        tr = np.array([r["measured_top"] - r["measured_low"] for r in rs])
        print(f"      measured travel (command units) median {np.median(tr):.2f}, top median "
              f"{np.median([r['measured_top'] for r in rs]):.2f}, low median {np.median([r['measured_low'] for r in rs]):.2f}")


if __name__ == "__main__":
    main()
