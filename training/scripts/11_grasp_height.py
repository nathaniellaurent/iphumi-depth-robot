"""What TCP height above the table does a grasp of the tape need? Measured from the robot closes of 2026-11-25 that
lifted the tape, and compared with the closes that did not, with the demonstrations and with the policies' plans.

Stages (each writes CSVs to --out, default outputs/eval/grasp_height):
  closes   one row per robot close (the joint-log closes of outputs/rollout_analysis_2026-11-25/out/grasps), with the
           measured and commanded TCP height above the table at the start of the close, the half-close, the full close
           and the lowest point, the video labels (tape came up, hand, where the fingers were), and the replay's plan
           numbers (outputs/eval/rollout_close_height/close_chain.csv).
  stats    distributions by outcome and condition, success rate by height bin, the threshold and its uncertainty.
  tape     the tape's size and height, and the table under the demonstrations, from the tape's apparent size in the
           main camera (calibrated on robot pictures, where FK and the depth-measured table give the truth).
  plans    the replayed policies' planned half-close and lowest point above the table, against the success band.
  plot     the figure of success against height.

Heights: TCP z in the arm's base frame (z up) minus the table, which the depth views of the second phone put at
z = -18.8 mm (217 views, middle half -21.8 to -14.9; the replay's table_height_from_depth.csv). The earlier grasp tables
(grasps/attempts.csv) use -22 mm, so their heights read 3.2 mm higher than these.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
YAM = REPO.parent / "robot"
RUNS = YAM / "runs"
RA = REPO / "outputs" / "rollout_analysis_2026-11-25" / "out"
RCH = REPO / "outputs" / "eval" / "rollout_close_height"
OUT = REPO / "outputs" / "eval" / "grasp_height"
TABLE_Z = -18.8  # mm, base frame
OTHER_TABLE_Z = -22.0  # mm, the table the earlier grasp tables are measured from
HALF, OPEN = 0.050, 0.080  # dataset width (m): half-open, open
WIDTH_OPEN, HAND_GAP_OPEN = 0.1027, 0.092
GI = 6
HZ = 20


def width_fn():
    sys.path.insert(0, str(YAM))
    from yam_console import decode as dc
    from yam_console import kinematics_core as kc

    arm = kc.load_arm(end_effector="umi_phone_plate_20deg")
    g0, g1 = dc.arm_gap_range(arm)
    return arm, kc, (lambda c: WIDTH_OPEN / HAND_GAP_OPEN * (g0 + np.asarray(c, float) * (g1 - g0)))


def video_labels() -> pd.DataFrame:
    """The three video tables in one form: stamp, bridge_step, lifted (tape came up, no hand in the 2 s before),
    hand, came_up (raw), fingers (where the fingers were, one vocabulary), table."""
    rows = []
    a = pd.read_csv(RA / "video_a" / "attempts.csv", dtype={"stamp": str})
    b = pd.read_csv(RA / "video_b" / "attempts.csv", dtype={"stamp": str})
    c = pd.read_csv(RA / "video_c" / "attempts.csv", dtype={"stamp": str})

    def fingers(s):
        s = str(s)
        if "wall" in s:
            return "wall between fingers"
        if "inside" in s or "hole" in s:
            return "both in hole"
        if "above" in s:
            return "above the roll"
        if "outside" in s:
            return "both outside"
        if "hand" in s or "holding" in s:
            return "hand / holding"
        return "cannot tell"

    for t, d, hand_col, pos_col in (("a", a, "hand_in_view_2s_before", "finger_position"),
                                    ("b", b, "hand_in_view_2s_before", "fingers_vs_tape"),
                                    ("c", c, "hand_within_2s_before", "position")):
        for _, r in d.iterrows():
            up = str(r["tape_came_up"])
            hand = str(r[hand_col]).startswith("yes")
            rows.append({"stamp": r["stamp"], "bridge_step": r["bridge_step"], "video_table": t,
                         "came_up": up, "hand": hand,
                         "lifted": up.startswith("yes") and "hand-fed" not in up and not hand,
                         "came_up_unclear": up == "cannot tell",
                         "fingers": fingers(r[pos_col]),
                         "video_h_close_other_ref": r.get("fingertip_height_at_close_mm", r.get("fingertip_h_at_close_mm", r.get("fingertip_mm_at_close_measured")))})
    return pd.DataFrame(rows)


def closes(a) -> None:
    arm, kc, width_of = width_fn()
    g = pd.read_csv(RA / "grasps" / "attempts.csv", dtype={"stamp": str})
    g = g[~g.stamp.str.startswith("rp")].copy()
    runs = pd.read_csv(RA / "combined" / "run_outcomes.csv", dtype={"run": str}).set_index("run")
    out_rows = []
    for stamp, gs in g.groupby("stamp"):
        fn = RUNS / f"iphumi_rollout-20261125-{stamp}.npz"
        z = np.load(fn)
        X = z["X"]
        n = arm.n
        zm = 1000 * np.array([(kc.fk(arm, q[:n]) @ X)[2, 3] for q in z["measured"]]) - TABLE_Z
        zt = 1000 * np.array([(kc.fk(arm, q[:n]) @ X)[2, 3] for q in z["target"]]) - TABLE_Z
        xy = 1000 * np.array([(kc.fk(arm, q[:n]) @ X)[:2, 3] for q in z["measured"]])
        wm = width_of(z["measured"][:, GI])
        step = z["step"].astype(int)
        N = len(step)
        for _, r in gs.iterrows():
            i_fall, i_on = int(r.fall_start_row), int(r.row_onset)
            hw = np.nonzero(wm[i_fall: min(N, i_fall + 2 * HZ)] < HALF)[0]
            i_half = i_fall + int(hw[0]) if len(hw) else -1
            # full close: the measured width first within 3 mm of its smallest value in the 2 s after the start (the soft
            # fingers never stall on the tape, so the motor reaches its command whether or not the tape is held)
            seg = wm[i_fall: min(N, i_fall + 2 * HZ)]
            i_stop = i_fall + int(np.nonzero(seg <= seg.min() + 0.003)[0][0])
            # the lowest point: from the start of the close to 1 s after the full close
            w = slice(i_fall, min(N, max(i_stop, i_on) + HZ))
            i_low = i_fall + int(np.argmin(zm[w]))
            row = {"stamp": stamp, "attempt": int(r.attempt), "bridge_step": int(r.bridge_step),
                   "step_fall": int(step[i_fall]), "step_half": int(step[i_half]) if i_half >= 0 else -1,
                   "step_stop": int(step[i_stop]), "step_low": int(step[i_low]),
                   "h_start": zm[i_fall], "h_onset": zm[i_on], "h_half": zm[i_half] if i_half >= 0 else np.nan,
                   "h_shut": zm[i_stop], "h_low": zm[i_low],
                   "hc_start": zt[i_fall], "hc_half": zt[i_half] if i_half >= 0 else np.nan, "hc_shut": zt[i_stop],
                   "hc_low": float(zt[w].min()),
                   "width_min_mm": 1000 * float(wm[i_on: min(N, i_on + 2 * HZ)].min()),
                   "half_reached": i_half >= 0,
                   "x_mm": xy[i_on, 0], "y_mm": xy[i_on, 1],
                   "rows_half_to_low": (i_low - i_half) if i_half >= 0 else np.nan,
                   "grasp_label": r.label, "label_source": r.label_source,
                   "zmeas_onset_other_ref": r.z_meas_onset_mm}
            if stamp in runs.index:
                ro = runs.loc[stamp]
                row.update({"model": ro.model, "phone": ro.phone, "denoise_steps": ro.denoise_steps,
                            "smoothing": ro.smoothing, "start_pose": ro.start_pose, "run_success": ro.success_no_hand})
            out_rows.append(row)
    D = pd.DataFrame(out_rows)
    # the check against the earlier grasp tables' heights (table at -22): same TCP, same steps
    dd = (D.zmeas_onset_other_ref - (D.h_onset + TABLE_Z - OTHER_TABLE_Z)).abs()
    print(f"check vs grasps/attempts.csv z_meas_onset: median |diff| {dd.median():.2f} mm, max {dd.max():.2f} (n {len(dd)})")

    # video labels: nearest bridge step within 15 steps
    V = video_labels()
    D["lifted"], D["came_up"], D["hand"], D["fingers"], D["video_table"], D["video_dsteps"] = (
        np.nan, None, np.nan, None, None, np.nan)
    D = D.astype({"lifted": object, "hand": object})
    used = set()
    for i, r in D.iterrows():
        v = V[V.stamp == r.stamp]
        if not len(v):
            continue
        k = (v.bridge_step - r.bridge_step).abs()
        j = k.idxmin()
        if k[j] <= 15 and j not in used:
            used.add(j)
            D.loc[i, ["lifted", "came_up", "hand", "fingers", "video_table", "video_dsteps"]] = [
                bool(V.loc[j, "lifted"]), V.loc[j, "came_up"], bool(V.loc[j, "hand"]), V.loc[j, "fingers"],
                V.loc[j, "video_table"], int(V.loc[j, "bridge_step"] - r.bridge_step)]
    unmatched = V[~V.index.isin(used)]
    print(f"video closes: {len(V)}; matched to a log close {len(used)}; unmatched {len(unmatched)} "
          f"(lifted among unmatched: {int(unmatched.lifted.sum())}: "
          f"{unmatched[unmatched.lifted][['stamp', 'bridge_step', 'video_table']].values.tolist()})")
    print(f"lifted (tape came up, no hand in the 2 s before): {int(V.lifted.sum())} in the video tables "
          f"(a {int(V[V.video_table == 'a'].lifted.sum())}, b {int(V[V.video_table == 'b'].lifted.sum())}, "
          f"c {int(V[V.video_table == 'c'].lifted.sum())}); matched to the logs {int((D.lifted == True).sum())}")

    # the replay's chain (plan, execution) for the same closes: nearest half-close step within 8
    C = pd.read_csv(RCH / "close_chain.csv", dtype={"run": str})
    C = C[C.kind == "close"]
    keep = ["plan_lowest", "plan_at_half", "smoothed_at_half", "submitted_at_half", "target_at_half", "measured_at_half",
            "submitted_lowest", "target_lowest", "measured_lowest", "half_minus_meas_lowest_steps",
            "close_cmd_minus_meas_lowest_steps", "AT_exec_total", "AT_exec_tracking", "AT_exec_bridge",
            "AT_exec_ik_speed_hold", "AT_exec_smoothing", "limits_in_window"]
    for k in keep:
        D["chain_" + k] = np.nan if k != "limits_in_window" else None
    D["chain_dsteps"] = np.nan
    for i, r in D.iterrows():
        if r.step_half < 0:
            continue
        c = C[C.run == r.stamp]
        if not len(c):
            continue
        k = (c.step_half - r.step_half).abs()
        j = k.idxmin()
        if k[j] <= 8:
            for kk in keep:
                D.loc[i, "chain_" + kk] = c.loc[j, kk]
            D.loc[i, "chain_dsteps"] = int(c.loc[j, "step_half"] - r.step_half)
    for k in ("plan_lowest", "plan_at_half", "submitted_at_half", "target_at_half", "measured_at_half", "measured_lowest"):
        D["chain_" + k] = D["chain_" + k] - TABLE_Z  # above the table
    print(f"closes with a replay chain row: {int(D.chain_dsteps.notna().sum())} of {len(D)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / "closes.csv", index=False, float_format="%.2f")
    print(f"wrote {out / 'closes.csv'} ({len(D)} closes)")


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def q3(x):
    x = pd.Series(x).dropna()
    return {"n": len(x), "median": x.median(), "p10": x.quantile(0.1), "p90": x.quantile(0.9)} if len(x) else {"n": 0}


def step_threshold(h, y, grid):
    """The height t that best splits closes into 'at or below t' and 'above t' with one lift rate each (likelihood)."""
    best, bt = -np.inf, np.nan
    for t in grid:
        lo, hi = y[h <= t], y[h > t]
        if len(lo) < 5 or len(hi) < 5:
            continue
        ll = 0.0
        for part in (lo, hi):
            p_ = np.clip(part.mean(), 1e-6, 1 - 1e-6)
            ll += part.sum() * np.log(p_) + (len(part) - part.sum()) * np.log(1 - p_)
        if ll > best:
            best, bt = ll, t
    return bt


def labelled(D: pd.DataFrame) -> pd.DataFrame:
    """Closes the video judged without a hand nearby: lifted True/False (unclear and hand closes left out)."""
    d = D[D.lifted.notna() & (D.hand == False) & (D.came_up != "cannot tell") & (D.fingers != "hand / holding")].copy()
    d["y"] = (d.lifted == True).astype(int)
    return d


def stats(a) -> None:
    out = Path(a.out)
    D = pd.read_csv(out / "closes.csv", dtype={"stamp": str})
    d = labelled(D)
    H = ["h_start", "h_half", "h_shut", "h_low", "hc_start", "hc_half", "hc_shut", "hc_low"]
    print(f"labelled closes (no hand, outcome clear): {len(d)}; lifted {d.y.sum()}")
    rows = []
    for lab, sel in (("lifted", d.y == 1), ("not lifted", d.y == 0)):
        for h in H:
            rows.append({"label_set": "video", "group": lab, "height": h, **q3(d.loc[sel, h])})
    g2 = D[D.grasp_label.isin(["held", "empty"])]
    for lab in ("held", "empty"):
        for h in H:
            rows.append({"label_set": "grasps", "group": lab, "height": h, **q3(g2.loc[g2.grasp_label == lab, h])})
    T = pd.DataFrame(rows)
    T.to_csv(out / "heights_by_outcome.csv", index=False, float_format="%.1f")
    print(T[T.height.str.startswith("h_")].round(1).to_string(index=False))

    # by condition
    rows = []
    for keys in (["model"], ["phone"], ["denoise_steps"], ["model", "phone", "denoise_steps"]):
        for k, g in d.groupby(keys):
            k = k if isinstance(k, tuple) else (k,)
            for lab, sel in (("lifted", g.y == 1), ("not lifted", g.y == 0)):
                for h in ("h_half", "h_low", "hc_low"):
                    rows.append({"by": "+".join(keys), "value": " / ".join(str(x) for x in k), "group": lab,
                                 "height": h, "closes_in_group": len(g), **q3(g.loc[sel, h])})
    pd.DataFrame(rows).to_csv(out / "heights_by_condition.csv", index=False, float_format="%.1f")

    # success against height, binned
    bins = [0, 20, 30, 40, 50, 60, 80, 1000]
    rows = []
    for subset, dd in (("all labelled", d), ("wall between fingers", d[d.fingers == "wall between fingers"]),
                       ("grasps held vs empty", g2.assign(y=(g2.grasp_label == "held").astype(int)))):
        for h in ("h_start", "h_half", "h_shut", "h_low", "hc_low"):
            cut = pd.cut(dd[h], bins, right=False)
            for b, g in dd.groupby(cut, observed=False):
                k, n = int(g.y.sum()), len(g)
                lo, hi = wilson(k, n)
                rows.append({"subset": subset, "height": h, "bin_mm": f"{b.left}-{b.right if b.right < 1000 else 'up'}",
                             "closes": n, "lifted": k, "rate": k / n if n else np.nan, "ci95_lo": lo, "ci95_hi": hi})
    S = pd.DataFrame(rows)
    S.to_csv(out / "success_by_height.csv", index=False, float_format="%.3f")
    print(S[S.height.isin(["h_half", "h_low"])].round(2).to_string(index=False))

    # threshold: a two-rate step model, with a bootstrap over closes
    rng = np.random.default_rng(0)
    rows = []
    for subset, dd in (("all labelled", d), ("wall between fingers", d[d.fingers == "wall between fingers"]),
                       ("grasps held vs empty", g2.assign(y=(g2.grasp_label == "held").astype(int)))):
        for h in ("h_half", "h_low", "h_shut", "h_start", "hc_half", "hc_low"):
            x = dd[[h, "y"]].dropna()
            grid = np.arange(15, 100, 1.0)
            t = step_threshold(x[h].values, x.y.values, grid)
            bs = []
            for _ in range(1000):
                s_ = x.sample(len(x), replace=True, random_state=int(rng.integers(1e9)))
                bs.append(step_threshold(s_[h].values, s_.y.values, grid))
            lo_, hi_ = x[x[h] <= t], x[x[h] > t]
            L = x[x.y == 1][h]
            rows.append({"subset": subset, "height": h, "threshold_mm": t, "boot_p5": np.nanpercentile(bs, 5),
                         "boot_p50": np.nanpercentile(bs, 50), "boot_p95": np.nanpercentile(bs, 95),
                         "rate_at_or_below": lo_.y.mean(), "n_at_or_below": len(lo_), "lifts_at_or_below": int(lo_.y.sum()),
                         "rate_above": hi_.y.mean(), "n_above": len(hi_), "lifts_above": int(hi_.y.sum()),
                         "lifted_p90": L.quantile(0.9), "lifted_max": L.max(), "lifted_n": len(L)})
    R = pd.DataFrame(rows)
    R.to_csv(out / "threshold.csv", index=False, float_format="%.3f")
    print(R.round(2).to_string(index=False))

    # aim: where the fingers were, against the outcome, and height within each
    rows = []
    for f, g in d.groupby("fingers"):
        k, n = int(g.y.sum()), len(g)
        rows.append({"fingers": f, "closes": n, "lifted": k, "rate": k / n, "h_low_median": g.h_low.median(),
                     "h_half_median": g.h_half.median(), "h_low_median_lifted": g[g.y == 1].h_low.median(),
                     "h_low_median_not": g[g.y == 0].h_low.median()})
    A = pd.DataFrame(rows)
    A.to_csv(out / "aim_check.csv", index=False, float_format="%.2f")
    print(A.round(1).to_string(index=False))
    low = d[d.h_low <= 45]
    print("closes with lowest point at or below 45 mm, by finger position:")
    print(low.groupby("fingers").y.agg(["count", "sum"]).to_string())


def plan_of(f, step):
    """The logged chunk that was playing at bridge step `step` (the latest accepted chunk landed by then): its planned
    half-close row, lowest row, heights above the table there (mm), and how many rows of it had played."""
    acc, land = f["accepted"], f["land"]
    idx = np.nonzero(acc & (land <= step))[0]
    if not len(idx):
        return None
    ci = int(idx[-1])
    T = f["T_now"][ci]
    zr = 1000 * (f["logged_rel_pos"][ci] @ T[:3, :3].T + T[:3, 3])[:, 2] - TABLE_Z
    w = f["logged_width"][ci]
    below = np.nonzero(w < HALF)[0]
    r_half = int(below[0]) if len(below) else -1
    r_min = int(np.argmin(zr))
    return {"chunk": ci, "k0": int(f["k0"][ci]), "start": int(f["start"][ci]), "r_half": r_half, "r_low": r_min,
            "rows_half_to_low": r_min - r_half if r_half >= 0 else np.nan,
            "plan_h_half": zr[r_half] if r_half >= 0 else np.nan, "plan_h_low": float(zr.min()),
            "plan_h_low_after_half": float(zr[r_half:].min()) if r_half >= 0 else np.nan,
            "obs_h": 1000 * T[2, 3] - TABLE_Z, "limit": str(f["limit"][ci])}


def timing(a) -> None:
    """Plan against execution for every close: the chunk that planned it (the one playing when the width command began
    to fall) and the one playing at the half-close, against what the arm did."""
    out = Path(a.out)
    D = pd.read_csv(out / "closes.csv", dtype={"stamp": str})
    rows = []
    for stamp, g in D.groupby("stamp"):
        fn = RCH / f"inputs_{stamp}.npz"
        if not fn.exists():
            continue
        f = np.load(fn)
        if bool(f["step_mode"]):
            continue  # the step-mode run's chunks are on the policy clock
        for _, r in g.iterrows():
            p0 = plan_of(f, r.step_fall)
            ph = plan_of(f, r.step_half) if r.step_half >= 0 else None
            row = {"stamp": stamp, "attempt": r.attempt}
            for tag, p in (("p_start", p0), ("p_half", ph)):
                if p:
                    row.update({f"{tag}_{k}": v for k, v in p.items()})
            rows.append(row)
    P = pd.DataFrame(rows)
    D = D.merge(P, on=["stamp", "attempt"], how="left")
    # execution: measured minus planned, at the half-close (same step) and at the lowest point
    D["exec_half"] = D.h_half - D.p_half_plan_h_half
    D["exec_low"] = D.h_low - D.p_start_plan_h_low
    D["track_half"] = D.h_half - D.hc_half  # measured minus commanded at the half-close
    D["track_low"] = D.h_low - D.hc_low
    D.to_csv(out / "closes_with_plans.csv", index=False, float_format="%.2f")
    d = labelled(D)
    rows = []
    for k in ("p_start_rows_half_to_low", "p_half_rows_half_to_low", "rows_half_to_low", "p_start_plan_h_low",
              "p_start_plan_h_half", "p_half_plan_h_half", "p_start_obs_h", "exec_half", "exec_low", "track_half",
              "track_low", "chain_AT_exec_total", "chain_AT_exec_tracking", "chain_plan_lowest", "chain_plan_at_half"):
        for lab, sel in (("lifted", d.y == 1), ("not lifted", d.y == 0)):
            rows.append({"measure": k, "group": lab, **q3(d.loc[sel, k])})
        x, y = d.loc[d.y == 1, k].dropna(), d.loc[d.y == 0, k].dropna()
        if len(x) > 3 and len(y) > 3:
            from scipy.stats import mannwhitneyu
            rows.append({"measure": k, "group": "Mann-Whitney p", "median": mannwhitneyu(x, y).pvalue})
    T = pd.DataFrame(rows)
    T.to_csv(out / "plan_vs_execution_by_outcome.csv", index=False, float_format="%.3f")
    print(T.round(2).to_string(index=False))

    # where the excess height of the failures comes from, against the empirical band (upper edges from threshold.csv)
    th = pd.read_csv(out / "threshold.csv")
    ref_half = float(th[(th.subset == "all labelled") & (th.height == "h_half")].threshold_mm.iloc[0])
    ref_low = float(th[(th.subset == "all labelled") & (th.height == "h_low")].threshold_mm.iloc[0])
    rows = []
    for lab, sel in (("not lifted", d.y == 0), ("lifted", d.y == 1), ("all", d.y >= 0)):
        g = d[sel].dropna(subset=["p_half_plan_h_half", "p_start_plan_h_low"])
        exc_half = g.h_half - ref_half
        plan_half = g.p_half_plan_h_half - ref_half
        exe_half = g.h_half - g.p_half_plan_h_half
        exc_low = g.h_low - ref_low
        plan_low = g.p_start_plan_h_low - ref_low
        exe_low = g.h_low - g.p_start_plan_h_low
        timing_part = g.p_half_plan_h_half - g.p_half_plan_h_low_after_half
        rows.append({"group": lab, "n": len(g), "ref_half": ref_half, "ref_low": ref_low,
                     "excess_half_median": exc_half.median(), "excess_half_mean": exc_half.mean(),
                     "plan_half_minus_ref_median": plan_half.median(), "plan_half_minus_ref_mean": plan_half.mean(),
                     "exec_half_median": exe_half.median(), "exec_half_mean": exe_half.mean(),
                     "plan_timing_half_above_plan_low_median": timing_part.median(),
                     "excess_low_median": exc_low.median(), "excess_low_mean": exc_low.mean(),
                     "plan_low_minus_ref_median": plan_low.median(), "plan_low_minus_ref_mean": plan_low.mean(),
                     "exec_low_median": exe_low.median(), "exec_low_mean": exe_low.mean(),
                     "share_plan_half_above_ref": (plan_half > 0).mean(), "share_meas_half_above_ref": (exc_half > 0).mean(),
                     "share_plan_ok_meas_high_half": ((plan_half <= 0) & (exc_half > 0)).mean(),
                     "share_plan_low_above_ref": (plan_low > 0).mean(), "share_meas_low_above_ref": (exc_low > 0).mean(),
                     "share_plan_ok_meas_high_low": ((plan_low <= 0) & (exc_low > 0)).mean()})
    B = pd.DataFrame(rows)
    B.to_csv(out / "excess_height_split.csv", index=False, float_format="%.2f")
    print(B.round(2).T.to_string())

    # the same success curve in the plan's own terms: what the policy planned, not where the arm went
    bins = [-100, 0, 20, 30, 40, 50, 60, 80, 1000]
    rows = []
    for h in ("p_half_plan_h_half", "p_start_plan_h_low", "p_start_plan_h_half"):
        x = d[[h, "y"]].dropna()
        for b, g in x.groupby(pd.cut(x[h], bins, right=False), observed=False):
            k, n = int(g.y.sum()), len(g)
            lo, hi = wilson(k, n)
            rows.append({"plan_height": h, "bin_mm": f"{b.left}-{b.right if b.right < 1000 else 'up'}", "closes": n,
                         "lifted": k, "rate": k / n if n else np.nan, "ci95_lo": lo, "ci95_hi": hi})
        t = step_threshold(x[h].values, x.y.values, np.arange(0, 90, 1.0))
        rng = np.random.default_rng(1)
        bs = [step_threshold(*(lambda s_: (s_[h].values, s_.y.values))(x.sample(len(x), replace=True, random_state=int(rng.integers(1e9)))),
                             np.arange(0, 90, 1.0)) for _ in range(500)]
        rows.append({"plan_height": h, "bin_mm": "threshold", "closes": len(x), "lifted": int(x.y.sum()), "rate": t,
                     "ci95_lo": np.nanpercentile(bs, 5), "ci95_hi": np.nanpercentile(bs, 95)})
    PB = pd.DataFrame(rows)
    PB.to_csv(out / "success_by_plan_height.csv", index=False, float_format="%.3f")
    print(PB.round(2).to_string(index=False))


CV_TO_ARKIT = np.diag([1.0, -1.0, -1.0, 1.0])
LB = 448  # the letterboxed picture the policy sees; the main camera's 4:3 picture fills rows 56..391


def K448(depth_K) -> np.ndarray:
    """Main-camera intrinsics in the 448 x 448 letterboxed picture, from the depth map's (256 x 192, same field of view)."""
    fx, fy, cx, cy = (float(v) for v in depth_K)
    s = LB / 256.0
    return np.array([[fx * s, 0, cx * s], [0, fy * s, cy * s + (LB - 192 * s) / 2], [0, 0, 1]])


def tape_measure(img_rgb: np.ndarray, K: np.ndarray, down_cam: np.ndarray):
    """The tape's apparent width across the direction of the vertical (where the side wall cannot widen it), as an
    angle, and the ray through its middle (OpenCV camera axes). None when the widest points are not clearly visible."""
    import cv2

    hsv = cv2.cvtColor(np.ascontiguousarray(img_rgb), cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 0] >= 95) & (hsv[..., 0] <= 130) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 50)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    nlab, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if nlab < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[k, cv2.CC_STAT_AREA] < 1200:
        return None
    v, u = np.nonzero(lab == k)
    P = np.stack([u, v], 1).astype(float)
    c = P.mean(0)
    if down_cam[2] < 0.05:
        return None
    vp = (K @ down_cam)[:2] / (K @ down_cam)[2]  # where vertical lines meet in the picture
    e = vp - c
    e /= np.linalg.norm(e)
    perp = np.array([-e[1], e[0]])
    s_ = (P - c) @ perp
    p1, p2 = P[np.argmin(s_)], P[np.argmax(s_)]
    top, bot = (LB - 336) / 2, (LB + 336) / 2
    gray = cv2.cvtColor(np.ascontiguousarray(img_rgb), cv2.COLOR_RGB2GRAY)
    for p, sgn in ((p1, -1), (p2, 1)):
        if p[0] < 4 or p[0] > LB - 5 or p[1] < top + 4 or p[1] > bot - 5:
            return None  # cut by the picture's edge
        q = p + sgn * perp * np.arange(2, 10)[:, None]
        q = np.clip(np.round(q).astype(int), 0, LB - 1)
        if (gray[q[:, 1], q[:, 0]] < 45).any():
            return None  # a dark finger right beyond the widest point: may be hiding the edge
    Ki = np.linalg.inv(K)
    r1, r2 = Ki @ np.r_[p1, 1], Ki @ np.r_[p2, 1]
    r1, r2 = r1 / np.linalg.norm(r1), r2 / np.linalg.norm(r2)
    phi = float(np.arccos(np.clip(r1 @ r2, -1, 1)))
    rm = Ki @ np.r_[(p1 + p2) / 2, 1]
    rm /= np.linalg.norm(rm)
    return {"phi": phi, "width_px": float(np.linalg.norm(p2 - p1)), "cos_down": float(rm @ (down_cam / np.linalg.norm(down_cam))),
            "u": float((p1[0] + p2[0]) / 2), "v": float((p1[1] + p2[1]) / 2), "area": int(st[k, cv2.CC_STAT_AREA])}


def tape_from_depth(stamps) -> pd.DataFrame:
    """The tape's top height above the table and its outer and inner radius, from the second phone's depth maps (the
    only correct depth): blue pixels of the picture, their depth points, heights above the largest plane (the table) and
    distances from a circle fitted in that plane."""
    import cv2

    s10 = load_module_(REPO / "scripts" / "10_rollout_close_height.py")
    rng = np.random.default_rng(0)
    rows = []
    vd, ud = np.mgrid[0:192, 0:256]
    u448 = np.clip((ud * 1.75).astype(int), 0, LB - 1)
    v448 = np.clip((vd * 1.75 + 56).astype(int), 0, LB - 1)
    for stamp in stamps:
        fn = OUT / "replay" / f"inputs_{stamp}.npz"
        if not fn.exists():
            continue
        f = np.load(fn)
        if "depth" not in f.files:
            continue
        for ci in range(len(f["k0"])):
            if f["width_now"][ci] < OPEN:
                continue
            dep, K = f["depth"][ci], f["depth_K"][ci]
            pl = s10.table_plane(dep, K, rng)
            if pl is None or pl[2] < 0.3:
                continue
            n, d, _ = pl
            hsv = cv2.cvtColor(np.ascontiguousarray(f["img"][ci]), cv2.COLOR_RGB2HSV)
            m = ((hsv[..., 0] >= 95) & (hsv[..., 0] <= 130) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 50)).astype(np.uint8)
            m = cv2.erode(m, np.ones((3, 3), np.uint8))
            mb = m[v448, u448] > 0
            if mb.sum() < 150:
                continue
            fx, fy, cx, cy = (float(x) for x in K)
            z = dep[mb].astype(float)
            ok = np.isfinite(z) & (z > 0.05) & (z < 1.5)
            P = np.stack([(ud[mb][ok] - cx) / fx * z[ok], (vd[mb][ok] - cy) / fy * z[ok], z[ok]], 1)
            h = 1000 * (P @ n + d)
            e1 = np.cross(n, [1.0, 0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            qq = 1000 * np.stack([P @ e1, P @ e2], 1)
            A = np.c_[2 * qq, np.ones(len(qq))]
            sol = np.linalg.lstsq(A, (qq ** 2).sum(1), rcond=None)[0]
            r = np.linalg.norm(qq - sol[:2], axis=1)
            rows.append({"stamp": stamp, "chunk": ci, "tcp_h": 1000 * f["T_now"][ci][2, 3] - TABLE_Z, "blue_px": int(mb.sum()),
                         "top_h95": np.percentile(h, 95), "top_h90": np.percentile(h, 90), "r_out95": np.percentile(r, 95),
                         "r_in5": np.percentile(r, 5)})
    return pd.DataFrame(rows)


def tape(a) -> None:
    """Calibrate 'camera height above the table = H + D cos(a) / phi' on robot pictures (FK + the depth-measured table
    give the left side), then use it to find the table under each demonstration and its TCP heights above it."""
    sys.path.insert(0, str(REPO / "src"))
    out = Path(a.out)
    side = json.loads((REPO / "data" / "lerobot" / "tape-bowl-v3" / "meta" / "iphumi.json").read_text())
    tcp_arkit = np.array(side["tcp_pose_in_arkit_frame"], float)
    tcp_cv = CV_TO_ARKIT @ tcp_arkit  # OpenCV camera <- TCP
    D = pd.read_csv(out / "closes.csv", dtype={"stamp": str})
    # ---- robot pictures
    rows = []
    first_phone_K = []
    stamps = sorted(D.stamp.unique())
    for stamp in stamps:
        fn = OUT / "replay" / f"inputs_{stamp}.npz"
        fn = fn if fn.exists() else RCH / f"inputs_{stamp}.npz"
        if not fn.exists():
            continue
        f = np.load(fn)
        if f["img"].shape[1] < LB:
            continue  # chain-only inputs, no pictures
        Ks = f["depth_K"] if "depth_K" in f.files else None
        for ci in range(len(f["k0"])):
            if f["width_now"][ci] < OPEN:
                continue  # the gripper may hold the tape
            if Ks is not None:
                K = K448(Ks[ci])
                if stamp > "220000":
                    first_phone_K.append(Ks[ci])
            else:
                K = None
            T_cam = f["T_now"][ci] @ np.linalg.inv(tcp_cv)
            down = T_cam[:3, :3].T @ np.array([0, 0, -1.0])
            rows.append({"source": "robot", "stamp": stamp, "chunk": ci, "k0": int(f["k0"][ci]),
                         "phone": "second" if "204000" < stamp < "210000" else "first",
                         "cam_h": 1000 * T_cam[2, 3] - TABLE_Z, "tcp_h": 1000 * f["T_now"][ci][2, 3] - TABLE_Z,
                         "_K": K, "_down": down, "_img": (stamp, ci)})
    Kfirst = K448(np.median(np.array(first_phone_K), 0))
    print(f"first phone, median depth intrinsics -> fx {Kfirst[0, 0]:.1f} in the 448 picture (used for the RGB runs)")
    cache = {}
    res = []
    for r in rows:
        stamp, ci = r.pop("_img")
        if stamp not in cache:
            fn = OUT / "replay" / f"inputs_{stamp}.npz"
            fn = fn if fn.exists() else RCH / f"inputs_{stamp}.npz"
            cache = {stamp: np.load(fn)["img"]}
        K = r.pop("_K")
        K = Kfirst if K is None else K
        m = tape_measure(cache[stamp][ci], K, r.pop("_down"))
        if m:
            res.append({**r, **m, "fx448": K[0, 0]})
    R = pd.DataFrame(res)
    R["x"] = R.cos_down / R.phi
    TD = tape_from_depth(sorted(R[R.phone == "second"].stamp.unique()))
    TD.to_csv(out / "tape_from_depth.csv", index=False, float_format="%.2f")
    good = TD[(TD.tcp_h > 100) & (TD.blue_px > 400) & (TD.r_out95 < 80)]
    H = float(good.top_h95.median())
    D_depth = float(2 * good.r_out95.median())
    print(f"tape from second-phone depth ({len(good)} views): top {H:.1f} mm above the table (middle half "
          f"{good.top_h95.quantile(0.25):.1f}..{good.top_h95.quantile(0.75):.1f}), outer diameter {D_depth:.1f} mm "
          f"(middle half {2 * good.r_out95.quantile(0.25):.1f}..{2 * good.r_out95.quantile(0.75):.1f}), inner "
          f"{2 * good.r_in5.median():.1f} mm")
    R["D_implied"] = (R.cam_h - H) / R.x
    sec = R[(R.phone == "second") & R.D_implied.between(60, 160)]
    Dm = float(sec.D_implied.median())
    rng = np.random.default_rng(0)
    bsD = [float(sec.D_implied.sample(len(sec), replace=True, random_state=int(rng.integers(1e9))).median()) for _ in range(1000)]
    # the second phone's own pictures: leave one run out
    R["pred_cam_h"] = np.nan
    for stamp in R.stamp.unique():
        tr = sec[sec.stamp != stamp]
        R.loc[R.stamp == stamp, "pred_cam_h"] = H + float(tr.D_implied.median()) * R.loc[R.stamp == stamp, "x"]
    R["err"] = R.pred_cam_h - R.cam_h  # + : the camera put too high above the table, so the TCP too
    R.to_csv(out / "tape_robot_pictures.csv", index=False, float_format="%.4f")
    print(f"robot pictures with the tape's width measurable: {len(R)} ({R.stamp.nunique()} runs); "
          f"D from {len(sec)} second-phone pictures given H: {Dm:.1f} mm (bootstrap 5-95%: {np.percentile(bsD, 5):.1f}.."
          f"{np.percentile(bsD, 95):.1f})")
    cal = {"H_mm_depth": H, "D_mm_depth": D_depth, "D_mm_pictures": Dm, "D_p5": np.percentile(bsD, 5),
           "D_p95": np.percentile(bsD, 95), "depth_views": len(good), "second_phone_pictures": len(sec)}
    for ph in ("first", "second"):
        e = R[(R.phone == ph) & R.err.notna()].err
        e = e[e.abs() < 150]
        cal.update({f"err_{ph}_median": e.median(), f"err_{ph}_p10": e.quantile(0.1), f"err_{ph}_p90": e.quantile(0.9),
                    f"err_{ph}_n": len(e)})
    print(json.dumps({k: round(float(v), 2) for k, v in cal.items()}, indent=0))

    # per robot close: the table predicted from the pictures in the 2 s before the half-close
    vrows = []
    for _, c in D[D.step_half >= 0].iterrows():
        pics = R[(R.stamp == c.stamp) & (R.k0 <= c.step_half) & (R.k0 >= c.step_half - 40) & R.pred_cam_h.notna()]
        if len(pics):
            err = float(pics.nsmallest(5, "cam_h").err.median())
            vrows.append({"stamp": c.stamp, "attempt": c.attempt, "pictures": len(pics), "h_half_fk": c.h_half,
                          "phone": pics.phone.iloc[0],
                          "h_half_from_tape": c.h_half + err, "err": err, "lifted": c.lifted})
    V = pd.DataFrame(vrows)
    V.to_csv(out / "tape_method_validation_closes.csv", index=False, float_format="%.2f")
    if len(V):
        for ph, g in V.groupby("phone"):
            print(f"robot closes ({ph} phone) with tape pictures in the 2 s before: {len(g)}; TCP height at the half-close "
                  f"from the tape minus from FK: median {g.err.median():.1f} mm, p10 {g.err.quantile(0.1):.1f}, "
                  f"p90 {g.err.quantile(0.9):.1f}, |err| median {g.err.abs().median():.1f}")
            cal.update({f"close_err_{ph}_median": g.err.median(), f"close_err_{ph}_p10": g.err.quantile(0.1),
                        f"close_err_{ph}_p90": g.err.quantile(0.9), f"close_err_{ph}_n": len(g)})

    # ---- demonstrations
    import av
    import pyarrow.parquet as pq

    from iphumi_vla.geometry import pose9_to_mat

    b08 = load_module_(REPO / "scripts" / "08b_demo_close_events.py")
    root = REPO / "data" / "lerobot" / "tape-bowl-v3"
    action, _, episode, index = b08.load_frames(root)
    demo_by_ep = side["demo_by_episode"]
    if isinstance(demo_by_ep, str):
        import ast
        demo_by_ep = ast.literal_eval(demo_by_ep)
    Kd = side["K_depth_by_demo"]
    if isinstance(Kd, str):
        import ast
        Kd = ast.literal_eval(Kd)
    want = {}
    evinfo = {}
    for e in np.unique(episode):
        m = np.nonzero(episode == e)[0]
        evs, _ = b08.close_events(action[m, 9], action[m, 1])
        if not evs:
            continue
        ev = evs[0]
        evinfo[e] = (m, ev)
        for t in range(max(0, ev["t_half"] - 30), ev["t_half"] + 1):
            want[int(index[m[t]])] = (e, t)
    frames = {}
    cont = av.open(str(root / "videos" / "observation.images.wrist" / "chunk-000" / "file-000.mp4"))
    top = max(want)
    for i, fr in enumerate(cont.decode(video=0)):
        if i in want:
            frames[i] = fr.to_ndarray(format="rgb24")
        if i >= top:
            break
    drows, erows = [], []
    for e, (m, ev) in evinfo.items():
        T_tcp = pose9_to_mat(action[m, :9])
        Km = np.array(Kd[demo_by_ep[e]], float)
        K = K448([Km[0, 0], Km[1, 1], Km[0, 2], Km[1, 2]])
        ests = []
        for t in range(max(0, ev["t_half"] - 30), ev["t_half"] + 1):
            gi = int(index[m[t]])
            if gi not in frames:
                continue
            T_cam = T_tcp[t] @ np.linalg.inv(tcp_arkit)  # ARKit world <- ARKit camera
            down = CV_TO_ARKIT[:3, :3] @ (T_cam[:3, :3].T @ np.array([0, -1.0, 0]))
            mm = tape_measure(frames[gi], K, down)
            if mm:
                cam_h = H + Dm * mm["cos_down"] / mm["phi"]
                table_y = 1000 * T_cam[1, 3] - cam_h
                ests.append((cam_h, table_y))
                drows.append({"episode": int(e), "t": t, "frames_before_half": ev["t_half"] - t, "table_y_mm": table_y,
                              "cam_h": cam_h, **mm})
        if len(ests) < 3:
            continue
        ests = sorted(ests)[:5]  # the closest pictures: the scale error costs the fewest mm there
        ty = float(np.median([t_ for _, t_ in ests]))
        y = 1000 * T_tcp[:, 1, 3] - ty
        tc = ev["t_closed"] if ev["t_closed"] >= 0 else ev["t_half"]
        lo = max(0, ev["t_start"] - 20)
        hi = min(len(m), tc + 21)
        erows.append({"episode": int(e), "pictures": len(ests), "table_y_spread_iqr": float(np.subtract(*np.percentile([t_ for _, t_ in ests], [75, 25]))),
                      "cam_h_used_median": float(np.median([c_ for c_, _ in ests])),
                      "h_start": y[ev["t_start"]], "h_half": y[ev["t_half"]], "h_shut": y[tc], "h_low": float(y[ev["t_start"]: hi].min()),
                      "h_low_any": float(y[lo:hi].min()), "rows_half_to_low": int(np.argmin(y[ev["t_start"]: hi]) + ev["t_start"] - ev["t_half"])})
    pd.DataFrame(drows).to_csv(out / "tape_demo_pictures.csv", index=False, float_format="%.4f")
    E = pd.DataFrame(erows)
    E.to_csv(out / "demo_heights.csv", index=False, float_format="%.2f")
    for k in ("h_start", "h_half", "h_shut", "h_low"):
        x = E[k]
        cal[f"demo_{k}_median"], cal[f"demo_{k}_p10"], cal[f"demo_{k}_p90"] = x.median(), x.quantile(0.1), x.quantile(0.9)
    cal["demo_episodes"] = len(E)
    (out / "tape_calibration.json").write_text(json.dumps({k: float(v) for k, v in cal.items()}, indent=1))
    print(f"demonstrations with the table found from the tape: {len(E)} of {len(evinfo)}")
    print(E.describe(percentiles=[0.1, 0.5, 0.9]).round(1).to_string())


GROUPS = {  # replay folder -> (runs' policy as it ran, the label of that policy's own unguided replay)
    "an_early": ("RGB 15k, 10 steps (17:06-17:12, 5 runs)", "old15k"),
    "an_late": ("RGB 30k, 32 steps (23:45-23:52, 8 runs)", "old30k32"),
    "an_depth": ("depth 15k, 10/32/64 steps (20:44-23:41, 53 runs)", "depth15k"),
}


def plans(a) -> None:
    """The replayed policies' planned close on the robot's own observations, in the terms of the success band: planned
    half-close and lowest point above the table, rows from the half-close to the planned lowest, paired per chunk with
    the policy that ran. Reads the analyze-stage outputs of scripts/10 in outputs/eval/grasp_height/replay/an_*."""
    out = Path(a.out)
    rows, paired = [], []
    for folder, (desc, ref) in GROUPS.items():
        fn = out / "replay" / folder / "chunks_all_models.csv"
        if not fn.exists():
            continue
        C = pd.read_csv(fn, dtype={"run": str})
        C["h_half"] = C.z_half - TABLE_Z
        C["h_low"] = C.z_min - TABLE_Z
        C["rows_half_to_low"] = np.where(C.r_half >= 0, C.r_min - C.r_half, np.nan)
        sets = {"open, close planned": (C.open_now == True) & (C.plans_close == True),
                "2 s before a real close, close planned": (C.close_event >= 0) & (C.plans_close == True)}
        for set_name, sel in sets.items():
            for model, g in C[sel].groupby("model"):
                pool = C[(C.model == model) & ((C.open_now == True) if set_name.startswith("open") else (C.close_event >= 0))]
                rows.append({"group": desc, "set": set_name, "model": model, "plans": len(g), "chunks": g[["run", "chunk"]].drop_duplicates().shape[0],
                             "share_planning_close": len(g) / max(len(pool), 1),
                             "half_above_table_median": g.h_half.median(), "half_p10": g.h_half.quantile(0.1),
                             "half_p90": g.h_half.quantile(0.9), "low_above_table_median": g.h_low.median(),
                             "rows_half_to_low_median": g.rows_half_to_low.median(),
                             "share_half_at_or_below_40": (g.h_half <= 40).mean(),
                             "obs_height_median": (g.z_now - TABLE_Z).median()})
        # paired per chunk against the policy that ran (seed medians, chunks where both plan a close, gripper open)
        O = C[(C.open_now == True) & (C.plans_close == True)]
        M = O.groupby(["model", "run", "chunk"])[["h_half", "h_low", "rows_half_to_low"]].median()
        if ref in M.index.get_level_values(0):
            R0 = M.loc[ref]
            for model in M.index.get_level_values(0).unique():
                if model == ref:
                    continue
                X = M.loc[model].join(R0, rsuffix="_ref", how="inner")
                for k in ("h_half", "h_low", "rows_half_to_low"):
                    dlt = (X[k] - X[k + "_ref"]).dropna()
                    paired.append({"group": desc, "model": model, "minus": ref, "measure": k, "chunks": len(dlt),
                                   "median": dlt.median(), "p10": dlt.quantile(0.1), "p90": dlt.quantile(0.9)})
        vfn = out / "replay" / folder / "validation_vs_logged.csv"
        if vfn.exists():
            V = pd.read_csv(vfn, dtype={"run": str})
            V["group"] = desc
            V.to_csv(out / f"replay_validation_{folder[3:]}.csv", index=False, float_format="%.2f")
            print(desc)
            print(V.groupby("model")[["vs_logged_rows 8-15", "seed_spread_rows 8-15", "vs_logged_rows 16-31",
                                      "seed_spread_rows 16-31", "ratio_rows_8_31", "vs_logged_width", "seed_spread_width"]].median().round(2).to_string())
    P = pd.DataFrame(rows)
    P.to_csv(out / "replay_models.csv", index=False, float_format="%.2f")
    Q = pd.DataFrame(paired)
    Q.to_csv(out / "replay_paired.csv", index=False, float_format="%.2f")
    pd.set_option("display.width", 250)
    print(P.round(1).to_string(index=False))
    print(Q.round(1).to_string(index=False))


def plot(a) -> None:
    """success_vs_height.png: lift rate per height bin (with 95% intervals) at the half-close and at the lowest point,
    with the demonstrations, the robot's lifts and misses and the threshold marked. Drawn with PIL (no matplotlib)."""
    from PIL import Image, ImageDraw, ImageFont

    out = Path(a.out)
    S = pd.read_csv(out / "success_by_height.csv")
    S = S[S.subset == "all labelled"]
    th = pd.read_csv(out / "threshold.csv")
    th = th[th.subset == "all labelled"].set_index("height")
    T = pd.read_csv(out / "heights_by_outcome.csv")
    cal = json.loads((out / "tape_calibration.json").read_text())
    W, Hh = 1400, 620
    img = Image.new("RGB", (W, Hh), "white")
    dr = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 17)
        small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
    except OSError:
        font = small = ImageFont.load_default()
    edges = [0, 20, 30, 40, 50, 60, 80, 120]
    for k, (h, title, demo_key) in enumerate((("h_half", "gripper height above the table when half-closed (mm)", "demo_h_half"),
                                               ("h_low", "lowest gripper height during the close (mm)", "demo_h_low"))):
        x0, y0, pw, ph = 80 + k * 680, 60, 580, 440
        X = lambda v: x0 + pw * min(v, 120) / 120
        Y = lambda r: y0 + ph * (1 - r)
        dr.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(200, 200, 200))
        for r in (0, 0.25, 0.5, 0.75, 1.0):
            dr.line([x0, Y(r), x0 + pw, Y(r)], fill=(235, 235, 235))
            dr.text((x0 - 45, Y(r) - 8), f"{int(r * 100)}%", fill=(60, 60, 60), font=small)
        for v in range(0, 121, 20):
            dr.text((X(v) - 8, y0 + ph + 6), str(v), fill=(60, 60, 60), font=small)
        dr.text((x0, y0 + ph + 30), title, fill=(20, 20, 20), font=font)
        t = th.loc[h]
        dr.rectangle([X(t.boot_p5), y0, X(t.boot_p95), y0 + ph], fill=(255, 238, 220))
        dr.line([X(t.threshold_mm), y0, X(t.threshold_mm), y0 + ph], fill=(230, 120, 30), width=2)
        dr.text((X(t.threshold_mm) + 4, Y(0.62)), f"likely cut-off {t.threshold_mm:.0f} mm (somewhere {t.boot_p5:.0f}-{t.boot_p95:.0f})",
                fill=(200, 90, 10), font=small)
        rows = S[S.height == h].reset_index(drop=True)
        for i, r in rows.iterrows():
            lo, hi = edges[i], edges[i + 1]
            if r.closes == 0:
                continue
            dr.rectangle([X(lo) + 3, Y(r.rate), X(hi) - 3, Y(0)], fill=(37, 99, 235))
            xc = (X(lo) + X(hi)) / 2
            dr.line([xc, Y(r.ci95_lo), xc, Y(r.ci95_hi)], fill=(20, 20, 20), width=2)
            dr.text((xc - 22, Y(0) - 20), f"{int(r.lifted)}/{int(r.closes)}", fill="white" if r.rate > 0.05 else (20, 20, 20), font=small)
        # medians: demonstrations (from the tape's size), robot lifts, robot misses
        med = lambda grp: float(T[(T.label_set == "video") & (T.group == grp) & (T.height == h)]["median"].iloc[0])
        for v, lab, col, yy in ((cal[f"{demo_key}_median"], "human demonstrations", (22, 163, 74), 0.95),
                                (med("lifted"), "robot attempts that worked", (37, 99, 235), 0.87),
                                (med("not lifted"), "robot attempts that failed", (120, 120, 120), 0.79)):
            dr.ellipse([X(v) - 6, Y(yy) - 6, X(v) + 6, Y(yy) + 6], fill=col)
            dr.text((X(v) + 9, Y(yy) - 9), f"{lab}: typical {v:.0f} mm", fill=col, font=small)
    dr.text((80, 18), "Robot grasp attempts of 25 Nov (no hand nearby): share that picked the tape up, by gripper height above the table "
                      "(bars: share; lines: likely range; numbers: worked / attempts)", fill=(10, 10, 10), font=font)
    img.save(out / "success_vs_height.png")
    print(f"wrote {out / 'success_vs_height.png'}")


def load_module_(path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(path.stem.replace(".", "_"), str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["closes", "stats", "timing", "tape", "plans", "plot"])
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    {"closes": closes, "stats": stats, "timing": timing, "tape": tape, "plot": plot, "plans": plans}[a.stage](a)


if __name__ == "__main__":
    main()
