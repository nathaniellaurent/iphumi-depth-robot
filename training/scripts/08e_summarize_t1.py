"""Summary of 08_validate_relabel_freeze.py's per-anchor table: one row per checkpoint, set, phase and variant.

Every variant is compared with "base" on the same anchors; "seed2" (same input, other start noise) is the noise floor.
  dw_abs_mm         mean over anchors of mean |width change| over rows 0..15
  dw_signed_mm      the same, signed (negative = the policy predicts a narrower gripper)
  dw_row0_mm        mean change of the row-0 width
  gain_row0         dw_row0 / (change applied to the state's width), where a state change was applied
  gain_rows0_15     dw_signed / (change applied)
  half_*            first row with predicted width below the half width: anchors where both cross (n, mean shift)
                    and anchors where one crosses and the other does not
  ddisp8/16_abs_mm  mean |change of net displacement from row 0| at rows 8 and 16
  dpos8/16_mm       mean distance between the variant's and base's positions at rows 8 and 16
  x_floor           dw_abs_mm divided by seed2's dw_abs_mm on the same checkpoint, set and phase
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--per-anchor", default="outputs/eval/relabel_validation/t1_per_anchor.csv")
    p.add_argument("--out", default="outputs/eval/relabel_validation/t1_summary.csv")
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.per_anchor)))
    groups = defaultdict(list)
    for r in rows:
        for ph in (r["phase"], "all"):
            groups[(r["checkpoint"], r["set"], ph, r["variant"])].append(r)
    dose = {"dw-5": -5, "dw-10": -10, "dw-20": -20, "dw-40": -40}

    def applied(r):
        v, s = r["variant"], float(r["state_width_mm"])
        if v == "swap":
            return float(r["swap_to_mm"]) - s
        if v in dose:
            return max(s + dose[v], 0.0) - s
        return np.nan

    out = []
    for (c, s, ph, v), rs in groups.items():
        if v == "base":
            continue
        f = lambda k: np.array([float(r[k]) for r in rs])  # noqa: E731
        hr, hb = np.array([int(r["half_row"]) for r in rs]), np.array([int(r["half_row_base"]) for r in rs])
        both = (hr >= 0) & (hb >= 0)
        app = np.array([applied(r) for r in rs])
        row = {"checkpoint": c, "set": s, "phase": ph, "variant": v, "n_anchors": len(rs),
               "n_episodes": len({r["episode"] for r in rs}),
               "state_width_mm": f("state_width_mm").mean(), "applied_change_mm": np.nanmean(app) if np.isfinite(app).any() else np.nan,
               "dw_abs_mm": f("dw_abs_mm").mean(), "dw_abs_mm_median": float(np.median(f("dw_abs_mm"))),
               "dw_signed_mm": f("dw_signed_mm").mean(), "dw_row0_mm": f("dw_row0_mm").mean(),
               "gain_row0": np.nanmean(f("dw_row0_mm") / np.where(np.abs(app) > 1, app, np.nan)) if np.isfinite(app).any() else np.nan,
               "gain_rows0_15": np.nanmean(f("dw_signed_mm") / np.where(np.abs(app) > 1, app, np.nan)) if np.isfinite(app).any() else np.nan,
               "half_n_both": int(both.sum()), "half_shift_rows": float((hr - hb)[both].mean()) if both.any() else np.nan,
               "half_abs_shift_rows": float(np.abs(hr - hb)[both].mean()) if both.any() else np.nan,
               "half_n_appears": int(((hr >= 0) & (hb < 0)).sum()), "half_n_disappears": int(((hr < 0) & (hb >= 0)).sum()),
               "ddisp8_abs_mm": np.abs(f("ddisp8_mm")).mean(), "ddisp16_abs_mm": np.abs(f("ddisp16_mm")).mean(),
               "dpos8_mm": f("dpos8_mm").mean(), "dpos16_mm": f("dpos16_mm").mean()}
        out.append(row)
    floor = {(r["checkpoint"], r["set"], r["phase"]): r for r in out if r["variant"] == "seed2"}
    for r in out:
        fl = floor[(r["checkpoint"], r["set"], r["phase"])]
        r["x_floor_dw"] = r["dw_abs_mm"] / fl["dw_abs_mm"]
        r["x_floor_dpos16"] = r["dpos16_mm"] / fl["dpos16_mm"]
    order = {"seed2": 0, "vel0": 1, "future20": 2, "swap": 3, "dw-5": 4, "dw-10": 5, "dw-20": 6, "dw-40": 7}
    phases = {"approach": 0, "descent_1s": 1, "bottom": 2, "after_grasp": 3, "all": 4}
    out.sort(key=lambda r: (r["checkpoint"], r["set"], phases[r["phase"]], order[r["variant"]]))
    keys = list(out[0].keys())
    with Path(a.out).open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for r in out:
            w.writerow([f"{v:.3f}" if isinstance(v, (float, np.floating)) else v for v in (r[k] for k in keys)])
    hdr = (f"{'ckpt':6s}{'set':8s}{'phase':12s}{'variant':9s}{'n':>5s}{'applied':>8s}{'dw_abs':>7s}{'xfloor':>7s}"
           f"{'dw_sgn':>7s}{'row0':>7s}{'g_row0':>7s}{'g0_15':>7s}{'half_n':>7s}{'h_shift':>8s}{'app/dis':>8s}"
           f"{'dd8':>6s}{'dd16':>6s}{'dp8':>6s}{'dp16':>6s}")
    print(hdr)
    for r in out:
        print(f"{r['checkpoint']:6s}{r['set']:8s}{r['phase']:12s}{r['variant']:9s}{r['n_anchors']:5d}"
              f"{r['applied_change_mm']:8.1f}{r['dw_abs_mm']:7.2f}{r['x_floor_dw']:7.1f}{r['dw_signed_mm']:7.2f}"
              f"{r['dw_row0_mm']:7.2f}{r['gain_row0']:7.2f}{r['gain_rows0_15']:7.2f}{r['half_n_both']:7d}"
              f"{r['half_shift_rows']:8.2f}{r['half_n_appears']:4d}/{r['half_n_disappears']:<3d}"
              f"{r['ddisp8_abs_mm']:6.1f}{r['ddisp16_abs_mm']:6.1f}{r['dpos8_mm']:6.1f}{r['dpos16_mm']:6.1f}")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
