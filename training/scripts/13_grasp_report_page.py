"""Builds outputs/eval/grasp_height/report/index.html: one self-contained page with the full grasp-height results.
Every number on the page is read here from the CSVs that scripts/11_grasp_height.py (and the analyze stage of
scripts/10_rollout_close_height.py, run on the replays of scripts/12_replay_gaps.sh) wrote; the page's script only
draws them. The offline open-loop and smoothness numbers come from outputs/eval/unseen_*.csv and smoothness_*.csv.
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
G = REPO / "outputs" / "eval" / "grasp_height"
RA = REPO / "outputs" / "rollout_analysis_2026-11-25" / "out"
EV = REPO / "outputs" / "eval"
RCH = EV / "rollout_close_height"


def r1(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 1)


def records(df: pd.DataFrame, cols=None) -> list:
    df = df if cols is None else df[cols]
    out = []
    for r in df.to_dict("records"):
        out.append({k: ((None if not np.isfinite(v) else round(float(v), 4)) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, (np.integer,)) else v))
                    for k, v in r.items()})
    return out


def frame_uri(stamp: str, step: int) -> str | None:
    """The robot's own picture (the chunk observed last before `step`), downscaled, as a data URI."""
    import cv2

    for folder in (G / "replay", RCH):
        fn = folder / f"inputs_{stamp}.npz"
        if fn.exists():
            f = np.load(fn)
            if f["img"].shape[1] < 448:
                continue
            idx = np.nonzero(f["k0"] <= step)[0]
            if not len(idx):
                return None
            img = f["img"][int(idx[-1])][56:392]  # the picture without the letterbox bars
            img = cv2.resize(img, (360, 270), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 72])
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    return None


def main() -> None:
    D = pd.read_csv(G / "closes_with_plans.csv", dtype={"stamp": str})
    lab = D[D.lifted.notna() & (D.hand == False) & (D.came_up != "cannot tell") & (D.fingers != "hand / holding")].copy()
    lab["y"] = (lab.lifted == True).astype(int)
    runs = pd.read_csv(RA / "combined" / "run_outcomes.csv", dtype={"run": str})
    # 170659 is "no" in the table but a success in the merged report and in the video notes (tape carried and released
    # into the bowl with no hand, step mode): counted as a success here
    runs.loc[runs.run == "170659", "success_no_hand"] = "yes"
    T = pd.read_csv(G / "heights_by_outcome.csv")
    S = pd.read_csv(G / "success_by_height.csv")
    TH = pd.read_csv(G / "threshold.csv")
    A = pd.read_csv(G / "aim_check.csv")
    PV = pd.read_csv(G / "plan_vs_execution_by_outcome.csv")
    EX = pd.read_csv(G / "excess_height_split.csv")
    PB = pd.read_csv(G / "success_by_plan_height.csv")
    cal = json.loads((G / "tape_calibration.json").read_text())
    E = pd.read_csv(G / "demo_heights.csv")
    RM = pd.read_csv(G / "replay_models.csv") if (G / "replay_models.csv").exists() else pd.DataFrame()
    RP = pd.read_csv(G / "replay_paired.csv") if (G / "replay_paired.csv").exists() else pd.DataFrame()
    VAL = pd.concat([pd.read_csv(p, dtype={"run": str}) for p in sorted(G.glob("replay_validation_*.csv"))]) \
        if list(G.glob("replay_validation_*.csv")) else pd.DataFrame()
    OLD = pd.read_csv(RCH / "summary_by_model.csv")
    OLD = OLD[OLD.runs == "all"]

    th = TH[TH.subset == "all labelled"].set_index("height")
    thw = TH[TH.subset == "wall between fingers"].set_index("height")
    q = lambda grp, h, k="median", ls="video": float(T[(T.label_set == ls) & (T.group == grp) & (T.height == h)][k].iloc[0])
    ex_f = EX[EX.group == "not lifted"].iloc[0]
    pv = PV.set_index(["measure", "group"])
    n_lab, n_lift = len(lab), int(lab.y.sum())
    succ_runs = int((runs.success_no_hand == "yes").sum())

    # ---- runs by policy, phone, steps
    rg = runs.groupby(["model", "phone", "denoise_steps"], dropna=False).agg(
        runs=("run", "count"), successes=("success_no_hand", lambda x: int((x == "yes").sum()))).reset_index()
    cl = lab.groupby(["model", "phone", "denoise_steps"]).agg(closes=("y", "size"), lifted=("y", "sum"),
                                                                  h_half=("h_half", "median"), h_low=("h_low", "median")).reset_index()
    rg = rg.merge(cl, on=["model", "phone", "denoise_steps"], how="left")
    rg["denoise_steps"] = rg.denoise_steps.map(lambda v: "not logged" if not np.isfinite(v) else str(int(v)))
    rg["model"] = rg.model.map({"RGB 15k": "RGB model, step 15000", "depth 15k": "depth model, step 15000",
                                "RGB (probably 30k)": "RGB model, probably step 30000"}).fillna(rg.model)

    # ---- heights table
    hrows = []
    for key, name in (("h_start", "start of the close"), ("h_half", "half-close"), ("h_shut", "full close"),
                      ("h_low", "lowest point")):
        row = {"moment": name}
        for grp, tag in (("lifted", "L"), ("not lifted", "N")):
            for k in ("median", "p10", "p90", "n"):
                row[f"{tag}_{k}"] = q(grp, key, k)
        for grp, tag in (("held", "H"), ("empty", "E")):
            row[f"{tag}_median"] = q(grp, key, "median", "grasps")
        row["demo_median"] = cal.get(f"demo_{key}_median")
        row["demo_p10"] = cal.get(f"demo_{key}_p10")
        row["demo_p90"] = cal.get(f"demo_{key}_p90")
        hrows.append(row)

    bins = S[(S.subset == "all labelled") & S.height.isin(["h_half", "h_low"])].copy()
    # the half-close's lowest bin holds one close: merged with the next for the chart and the table
    hb = bins[bins.height == "h_half"]
    a0, a1 = hb.iloc[0], hb.iloc[1]
    k, n = int(a0.lifted + a1.lifted), int(a0.closes + a1.closes)
    z = 1.96
    c_ = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    h_ = z * np.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    merged = pd.DataFrame([{**a0.to_dict(), "bin_mm": "0-30", "closes": n, "lifted": k, "rate": k / n, "ci95_lo": c_ - h_, "ci95_hi": c_ + h_}])
    bins = pd.concat([merged, hb.iloc[2:], bins[bins.height == "h_low"]])
    binsw = S[(S.subset == "wall between fingers") & S.height.isin(["h_half", "h_low"])]

    # ---- lanes for the main chart: median and middle half
    def lane(x):
        x = pd.Series(x).dropna()
        return {"median": r1(x.median()), "q25": r1(x.quantile(0.25)), "q75": r1(x.quantile(0.75)), "n": int(len(x))}

    lanes = [
        {"name": "Human demonstrations (from the tape's size)", "kind": "demo", **lane(E.h_half)},
        {"name": "Robot attempts that picked the tape up", "kind": "lift", **lane(lab[lab.y == 1].h_half)},
        {"name": "Robot attempts that failed", "kind": "miss", **lane(lab[lab.y == 0].h_half)},
        {"name": "What the policy planned, failed attempts", "kind": "plan", **lane(lab[lab.y == 0].p_half_plan_h_half)},
    ]

    # ---- replay tables
    old_map = {"old15k": "old15k", "old30k": "old30k", "new": "new", "slowft": "slowft", "dp": "dp", "logged": "logged"}
    names = {"logged": "what the robot actually planned (from its log)",
             "old15k": "RGB model, step 15000 (the one that ran)",
             "old30k": "RGB model, step 30000, 10 denoising steps",
             "old30k32": "RGB model, step 30000, 32 denoising steps (the one that ran)",
             "new": "new RGB model, 10 denoising steps", "new32": "new RGB model, 32 denoising steps",
             "slowft": "RGB slow-motion fine-tune, 10 denoising steps", "slowft32": "RGB slow-motion fine-tune, 32 denoising steps",
             "dp": "Diffusion Policy", "depth15k": "depth model, step 15000 (the one that ran)", "newdepth": "new depth model",
             "slowftdepth": "depth slow-motion fine-tune"}
    rep = []
    for _, r in RM.iterrows():
        prev = None
        if r.model in old_map:
            o = OLD[(OLD.model == old_map[r.model]) & (OLD.set.str.startswith("open") == r.set.startswith("open"))]
            if len(o):
                prev = float(o.above_table_median.iloc[0])
        rep.append({"group": r.group, "set": "all open chunks" if r.set.startswith("open") else "2 s before a real close",
                    "model": names.get(r.model, r.model), "plans": int(r.plans), "half": r1(r.half_above_table_median),
                    "p10": r1(r.half_p10), "p90": r1(r.half_p90), "low": r1(r.low_above_table_median),
                    "rows": r1(r.rows_half_to_low_median), "band": r1(100 * r.share_half_at_or_below_40),
                    "prev": r1(prev), "changed": bool(prev is not None and abs(prev - r.half_above_table_median) >= 2)})
    # rows of replays still running: shown as pending
    dg = "depth 15k, 10/32/64 steps (20:44-23:41, 53 runs)"
    for mdl in ("newdepth", "slowftdepth"):
        if not len(RM) or not ((RM.group == dg) & (RM.model == mdl)).any():
            for st in ("all open chunks", "2 s before a real close"):
                rep.append({"group": dg, "set": st, "model": names[mdl] + " (replay still running)", "plans": None,
                            "half": None, "p10": None, "p90": None, "low": None, "rows": None, "band": None,
                            "prev": None, "changed": False})
    pair = [{"group": r.group, "model": names.get(r.model, r.model), "minus": names.get(r.minus, r.minus),
             "measure": {"h_half": "planned half-close height (mm)", "h_low": "planned lowest point (mm)", "rows_half_to_low": "plan steps from half-close to lowest point"}[r.measure],
             "chunks": int(r["chunks"]), "median": r1(r["median"]), "p10": r1(r["p10"]), "p90": r1(r["p90"])} for _, r in RP.iterrows()]
    val = []
    if len(VAL):
        for (grp, mdl), g in VAL.groupby(["group", "model"]):
            vn = {"old15k_logged": "RGB model, step 15000, 10 denoising steps (the one that ran)",
                  "old30k_logged": "RGB model, step 30000, 10 denoising steps",
                  "old30k32_logged": "RGB model, step 30000, 32 denoising steps (the one that ran)",
                  "depth15k_logged": "depth model, step 15000, 10 denoising steps (the one that ran)",
                  "depth15k32_logged": "depth model, step 15000, 32 denoising steps (the one that ran)",
                  "depth15k64_logged": "depth model, step 15000, 64 denoising steps (the one that ran)"}
            val.append({"group": grp, "model": vn.get(mdl, mdl), "runs": int(g.run.nunique()), "chunks": int(g.chunks.sum()),
                        "v07": r1(g["vs_logged_rows 0-7"].median()), "s07": r1(g["seed_spread_rows 0-7"].median()),
                        "v815": r1(g["vs_logged_rows 8-15"].median()), "s815": r1(g["seed_spread_rows 8-15"].median()),
                        "v1631": r1(g["vs_logged_rows 16-31"].median()), "s1631": r1(g["seed_spread_rows 16-31"].median()),
                        "ratio": r1(g.ratio_rows_8_31.median()), "vw": r1(g.vs_logged_width.median()),
                        "sw": r1(g.seed_spread_width.median())})

    short = {"RGB 15k, 10 steps (17:06-17:12, 5 runs)": "early RGB runs, 17:06-17:12",
             "RGB 30k, 32 steps (23:45-23:52, 8 runs)": "late RGB runs, 23:45-23:52",
             "depth 15k, 10/32/64 steps (20:44-23:41, 53 runs)": "depth runs, 20:44-23:41"}
    for lst in (rep, pair, val):
        for r in lst:
            r["group"] = short.get(r["group"], r["group"])
    # ---- offline tables (measured on held-out episodes 196-217, 956 anchors, seed 0)
    offline = [["RGB model, step 30000", 3.36, 5.26, 1.93, 1.32], ["depth model, step 15000", 3.22, 5.04, 1.82, 1.31],
               ["new RGB model, step 30000", 2.90, 4.72, 1.60, 1.29], ["RGB slow-motion fine-tune, step 8000", 2.75, 4.57, 1.42, 1.11],
               ["new depth model, step 30000", 2.69, 4.48, 1.44, 1.28], ["Diffusion Policy, step 60000 (plans of 31 steps)", 2.36, 4.14, 1.36, 1.22]]
    smooth = [["human recording", 2.5, 3.4, 0.0], ["RGB model, step 30000", 11.9, 21.6, 39.7], ["new RGB model, step 30000", 5.3, 9.4, 33.7],
              ["RGB slow-motion fine-tune, step 8000", 4.5, 7.9, 32.8], ["new depth model, step 30000", 3.5, 5.9, 29.5],
              ["Diffusion Policy, step 60000 (16 denoising steps)", 1.7, 1.9, 25.0]]

    # ---- pictures: a lifted close and a high miss, the robot's own view just before the half-close
    good = lab[(lab.y == 1) & (lab.stamp == "231238")].head(1)
    bad = lab[(lab.y == 0) & (lab.h_half.between(75, 95)) & (lab.fingers == "above the roll")].head(1)
    pics = []
    for rr, cap in ((good, "picked the tape up"), (bad, "failed")):
        if len(rr):
            r = rr.iloc[0]
            uri = frame_uri(r.stamp, int(r.step_half))
            if uri:
                pics.append({"uri": uri, "cap": f"Run {r.stamp}, attempt {int(r.attempt)}: {cap}. Gripper half-closed "
                                                f"{r.h_half:.0f} mm above the table; lowest point {r.h_low:.0f} mm."})

    data = {
        "lanes": lanes, "bins": records(bins), "binsw": records(binsw), "heights": hrows,
        "th": {h: {k: r1(th.loc[h, k]) for k in ("threshold_mm", "boot_p5", "boot_p95", "rate_at_or_below", "rate_above",
                                                 "n_at_or_below", "n_above", "lifts_at_or_below", "lifts_above")}
               for h in ("h_half", "h_low", "hc_half", "hc_low")},
        "runs": records(rg), "aim": records(A), "planbins": records(PB),
        "split": {"n": int(ex_f.n), "excess_half": r1(ex_f.excess_half_mean), "plan_half": r1(ex_f.plan_half_minus_ref_mean),
                  "exec_half": r1(ex_f.exec_half_mean), "excess_low": r1(ex_f.excess_low_mean),
                  "plan_low": r1(ex_f.plan_low_minus_ref_mean), "exec_low": r1(ex_f.exec_low_mean)},
        "rep": rep, "pair": pair, "val": val, "offline": offline, "smooth": smooth, "pics": pics,
    }

    # ---- numbers used in the prose
    N = {
        "runs": len(runs), "succ_runs": succ_runs, "n_lab": n_lab, "n_lift": n_lift, "closes": len(D),
        "th_half": th.loc["h_half", "threshold_mm"], "th_half_lo": th.loc["h_half", "boot_p5"], "th_half_hi": th.loc["h_half", "boot_p95"],
        "th_low": th.loc["h_low", "threshold_mm"], "th_low_lo": th.loc["h_low", "boot_p5"], "th_low_hi": th.loc["h_low", "boot_p95"],
        "rate_low_in": 100 * th.loc["h_low", "rate_at_or_below"], "rate_low_out": 100 * th.loc["h_low", "rate_above"],
        "n_low_in": int(th.loc["h_low", "n_at_or_below"]), "k_low_in": int(th.loc["h_low", "lifts_at_or_below"]),
        "n_low_out": int(th.loc["h_low", "n_above"]), "k_low_out": int(th.loc["h_low", "lifts_above"]),
        "rate_half_in": 100 * th.loc["h_half", "rate_at_or_below"], "rate_half_out": 100 * th.loc["h_half", "rate_above"],
        "n_half_in": int(th.loc["h_half", "n_at_or_below"]), "k_half_in": int(th.loc["h_half", "lifts_at_or_below"]),
        "n_half_out": int(th.loc["h_half", "n_above"]), "k_half_out": int(th.loc["h_half", "lifts_above"]),
        "wall_low": thw.loc["h_low", "threshold_mm"], "wall_half": thw.loc["h_half", "threshold_mm"],
        "L_half": q("lifted", "h_half"), "L_low": q("lifted", "h_low"), "M_half": q("not lifted", "h_half"),
        "M_low": q("not lifted", "h_low"), "L_half10": q("lifted", "h_half", "p10"), "L_half90": q("lifted", "h_half", "p90"),
        "L_low10": q("lifted", "h_low", "p10"), "L_low90": q("lifted", "h_low", "p90"),
        "D_half": cal["demo_h_half_median"], "D_low": cal["demo_h_low_median"], "D_n": int(cal["demo_episodes"]),
        "D_half_p10": cal["demo_h_half_p10"], "D_half_p90": cal["demo_h_half_p90"],
        "tapeD": cal["D_mm_pictures"], "tapeDd": cal["D_mm_depth"], "tapeH": cal["H_mm_depth"],
        "err2_med": cal["err_second_median"], "err2_p10": cal["err_second_p10"], "err2_p90": cal["err_second_p90"], "err2_n": int(cal["err_second_n"]),
        "err1_med": cal["err_first_median"], "err1_p10": cal["err_first_p10"], "err1_p90": cal["err_first_p90"], "err1_n": int(cal["err_first_n"]),
        "ex_half": ex_f.excess_half_mean, "ex_plan": ex_f.plan_half_minus_ref_mean, "ex_exec": ex_f.exec_half_mean,
        "ex_low": ex_f.excess_low_mean, "ex_plan_low": ex_f.plan_low_minus_ref_mean, "ex_exec_low": ex_f.exec_low_mean,
        "share_plan_ok": 100 * ex_f.share_plan_ok_meas_high_half, "share_plan_high": 100 * ex_f.share_plan_half_above_ref,
        "pl_low_L": pv.loc[("p_start_plan_h_low", "lifted"), "median"], "pl_low_N": pv.loc[("p_start_plan_h_low", "not lifted"), "median"],
        "pl_low_p": pv.loc[("p_start_plan_h_low", "Mann-Whitney p"), "median"],
        "pl_half_L": pv.loc[("p_half_plan_h_half", "lifted"), "median"], "pl_half_N": pv.loc[("p_half_plan_h_half", "not lifted"), "median"],
        "rows_L": pv.loc[("p_half_rows_half_to_low", "lifted"), "median"], "rows_N": pv.loc[("p_half_rows_half_to_low", "not lifted"), "median"],
        "rows_p": pv.loc[("p_half_rows_half_to_low", "Mann-Whitney p"), "median"],
        "rows0_L": pv.loc[("p_start_rows_half_to_low", "lifted"), "median"], "rows0_N": pv.loc[("p_start_rows_half_to_low", "not lifted"), "median"],
        "rows0_p": pv.loc[("p_start_rows_half_to_low", "Mann-Whitney p"), "median"],
        "exec_L": pv.loc[("exec_half", "lifted"), "median"], "exec_N": pv.loc[("exec_half", "not lifted"), "median"],
        "exec_p": pv.loc[("exec_half", "Mann-Whitney p"), "median"],
        "trk_L": pv.loc[("track_half", "lifted"), "median"], "trk_N": pv.loc[("track_half", "not lifted"), "median"],
        "obs_L": pv.loc[("p_start_obs_h", "lifted"), "median"], "obs_N": pv.loc[("p_start_obs_h", "not lifted"), "median"],
        "plan_th": float(PB[(PB.plan_height == "p_half_plan_h_half") & (PB.bin_mm == "threshold")].rate.iloc[0]),
        "plan_th_lo": float(PB[(PB.plan_height == "p_half_plan_h_half") & (PB.bin_mm == "threshold")].ci95_lo.iloc[0]),
        "plan_th_hi": float(PB[(PB.plan_height == "p_half_plan_h_half") & (PB.bin_mm == "threshold")].ci95_hi.iloc[0]),
    }
    # the tape method's bias on robot pictures taken from the camera heights the demonstrations were measured from
    RP_ = pd.read_csv(G / "tape_robot_pictures.csv")
    lo_, hi_ = E.cam_h_used_median.quantile(0.1), E.cam_h_used_median.quantile(0.9)
    gb = RP_[(RP_.cam_h >= lo_) & (RP_.cam_h <= hi_) & (RP_.err.abs() < 150)]
    N.update({"bias": gb.err.median(), "bias_n": len(gb), "camlo": lo_, "camhi": hi_,
              "D_half_c": cal["demo_h_half_median"] - gb.err.median(), "D_low_c": cal["demo_h_low_median"] - gb.err.median()})
    V_ = pd.read_csv(G / "tape_method_validation_closes.csv")
    for ph in ("first", "second"):
        g_ = V_[V_.phone == ph]
        N.update({f"vc_{ph}_med": g_.err.median(), f"vc_{ph}_abs": g_.err.abs().median(), f"vc_{ph}_n": len(g_)})
    if len(RM):
        def rng_(grp_start, st, models):
            g = RM[RM.group.str.startswith(grp_start) & RM.set.str.startswith(st) & RM.model.isin(models)]
            return g.half_above_table_median
        rgbm = ["old15k", "old30k", "new", "slowft", "old30k32", "new32", "slowft32"]
        e = rng_("RGB 15k", "open", rgbm); l_ = rng_("RGB 30k", "open", rgbm); d_ = rng_("depth", "open", ["depth15k"])
        pre = RM[RM.set.str.startswith("2 s") & (RM.model != "logged")]
        N.update({"e_open_lo": e.min(), "e_open_hi": e.max(), "l_open_lo": l_.min(), "l_open_hi": l_.max(),
                  "d_open": d_.median(), "pre_lo": pre.half_above_table_median.min(), "pre_hi": pre.half_above_table_median.max(),
                  "band_lo": 100 * pre.share_half_at_or_below_40.min(), "band_hi": 100 * pre.share_half_at_or_below_40.max()})
        dep = RM[RM.group.str.startswith("depth")]
        dtxt = []
        for mdl, lab_ in (("newdepth", "the new depth model"), ("slowftdepth", "the depth slow-motion fine-tune")):
            pq_ = RP[(RP.model == mdl) & (RP.measure == "h_half")] if len(RP) else RP
            if len(pq_):
                pre_m = dep[(dep.model == mdl) & dep.set.str.startswith("2 s")].half_above_table_median.iloc[0]
                dtxt.append(f"{lab_} plans the half-close {abs(pq_['median'].iloc[0]):.1f} mm {'lower' if pq_['median'].iloc[0] < 0 else 'higher'} than the depth model that ran "
                            f"(median over frames; typical range from {abs(pq_['p10'].iloc[0]):.0f} mm lower to {pq_['p90'].iloc[0]:.0f} mm higher), and at {pre_m:.0f} mm in the last 2 s before a real grasp")
            else:
                dtxt.append(f"{lab_}: replay still running")
        sh = dep[dep.set.str.startswith("open")].set_index("model").share_planning_close
        if "slowftdepth" in sh.index:
            dtxt.append(f"the depth slow-motion fine-tune also plans a close less often: in {100 * sh['slowftdepth']:.0f}% of frames "
                        f"with the gripper open, against {100 * sh['depth15k']:.0f}% for the depth model that ran")
        d_pre = dep[(dep.model == "depth15k") & dep.set.str.startswith("2 s")].half_above_table_median
        N["deptxt"] = " ".join(t_[0].upper() + t_[1:] + "." for t_ in dtxt) + (
            f" For comparison, the depth model that ran plans at {d_pre.iloc[0]:.0f} mm in the last 2 s." if len(d_pre) else "")
        VL = VAL[VAL.group.str.startswith("RGB 30k")]
        for m_, k_ in (("old30k32_logged", "32"), ("old30k_logged", "10")):
            g_ = VL[VL.model == m_]
            N.update({f"v07_{k_}": g_["vs_logged_rows 0-7"].median(), f"s07_{k_}": g_["seed_spread_rows 0-7"].median()})
    wall = A.set_index("fingers")
    low = lab[lab.h_low <= 45].groupby("fingers").y.agg(["count", "sum"])
    N.update({"low_wall_n": int(low.loc["wall between fingers", "count"]), "low_wall_k": int(low.loc["wall between fingers", "sum"]),
              "low_hole_n": int(low.loc["both in hole", "count"]) if "both in hole" in low.index else 0,
              "low_above_n": int(low.loc["above the roll", "count"]) if "above the roll" in low.index else 0,
              "wall_n": int(wall.loc["wall between fingers", "closes"]), "wall_k": int(wall.loc["wall between fingers", "lifted"])})
    for k in [k for k in N if k.endswith("_p")]:
        N[k + "txt"] = "< 0.001" if N[k] < 0.001 else f"{N[k]:.2f}"
    f = lambda k, d=0: N[k] if isinstance(N[k], str) else f"{N[k]:.{d}f}"
    page = TEMPLATE
    for k in sorted(N, key=len, reverse=True):
        for d in (0, 1):
            page = page.replace("{{" + k + (":1" if d else "") + "}}", f(k, d))
    page = page.replace("/*DATA*/", "const DATA = " + json.dumps(data, separators=(",", ":")).replace("</", "<\\/") + ";")
    assert "{{" not in page, page[page.index("{{") - 80: page.index("{{") + 80]
    out = G / "report" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")


TEMPLATE = (Path(__file__).resolve().parent / "13_grasp_report_page.html").read_text()

if __name__ == "__main__":
    main()
