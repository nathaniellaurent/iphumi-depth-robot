"""Compare dp_iphumi open-loop results with the Evo-1 ones on the same held-out episodes (CSV files of
05_eval_open_loop.py and dp_eval_open_loop.py).

The diffusion policy scores 31 steps (k = 0 .. 30), Evo-1 32, so "whole chunk" is shown for both over k < 31 and,
for Evo-1, also over its own k < 32. The stay-still baseline is checked to be identical step by step, which proves
both evaluations used the same anchors and recorded chunks.

Run:
    python scripts/dp_compare_evals.py --dp outputs/eval_dp/<name>.csv \
        --evo1 ../training/outputs/eval/unseen_badgrab_v3_none_030000.csv ...
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

N_EXEC = 16


def curve(path: str) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def episodes(path: str) -> dict[int, dict[str, float]]:
    stem = Path(path)
    rows = csv.DictReader(open(stem.with_name(stem.stem + "_episodes.csv")))
    return {int(r["episode"]): {k: float(v) for k, v in r.items()} for r in rows}


def summary(c: dict[str, np.ndarray], upto: int) -> dict[str, float]:
    k = N_EXEC - 1
    return {"executed": c["pos_cm"][:N_EXEC].mean(), "whole": c["pos_cm"][:upto].mean(),
            "off_path": c["off_path_cm"][:N_EXEC].mean(), "pace": c["along_path_policy_cm"][k] / c["along_path_recording_cm"][k],
            "rot_exec": c["rot_deg"][:N_EXEC].mean(), "width_exec": c["width_mm"][:N_EXEC].mean(),
            "still_exec": c["still_pos_cm"][:N_EXEC].mean()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dp", nargs="+", required=True, help="dp_eval_open_loop.py CSV files")
    p.add_argument("--evo1", nargs="+", required=True, help="05_eval_open_loop.py CSV files")
    p.add_argument("--paired", nargs="*", default=None, help="Evo-1 files for the per-episode comparison (default: all)")
    a = p.parse_args()

    dp = {Path(f).stem: curve(f) for f in a.dp}
    evo = {Path(f).stem: curve(f) for f in a.evo1}
    n = min(len(c["k"]) for c in dp.values())
    ref = next(iter(dp.values()))
    for name, c in evo.items():
        same = np.allclose(c["still_pos_cm"][:n], ref["still_pos_cm"][:n], atol=1e-3)
        print(f"stay-still baseline identical to {name} over k < {n}: {same}")

    print(f"\n{'checkpoint':48s}{'executed':>9s}{'whole<31':>9s}{'whole<32':>9s}{'off-path':>9s}{'pace':>6s}"
          f"{'rot deg':>8s}{'width mm':>9s}{'still':>7s}")
    for name, c in [*evo.items(), *dp.items()]:
        s, s32 = summary(c, n), (c["pos_cm"].mean() if len(c["k"]) >= 32 else float("nan"))
        print(f"{name:48s}{s['executed']:9.2f}{s['whole']:9.2f}{s32:9.2f}{s['off_path']:9.2f}{s['pace']:6.2f}"
              f"{s['rot_exec']:8.2f}{s['width_exec']:9.2f}{s['still_exec']:7.2f}")

    for dname, dfile in zip(dp, a.dp):
        d_ep = episodes(dfile)
        for efile in (a.paired if a.paired is not None else a.evo1):
            e_ep = episodes(efile)
            eps = sorted(set(d_ep) & set(e_ep))
            assert all(d_ep[e]["anchors"] == e_ep[e]["anchors"] for e in eps), "different anchors per episode"
            print(f"\npaired per episode, executed steps: {dname} minus {Path(efile).stem} ({len(eps)} episodes; "
                  f"negative = diffusion policy better)")
            print(f"{'episode':>8s}{'pos dp':>8s}{'pos evo':>9s}{'diff':>7s}{'off dp':>8s}{'off evo':>9s}{'diff':>7s}"
                  f"{'pace dp':>9s}{'pace evo':>10s}")
            for e in eps:
                x, y = d_ep[e], e_ep[e]
                print(f"{e:8d}{x['pos_cm']:8.2f}{y['pos_cm']:9.2f}{x['pos_cm'] - y['pos_cm']:7.2f}{x['off_path_cm']:8.2f}"
                      f"{y['off_path_cm']:9.2f}{x['off_path_cm'] - y['off_path_cm']:7.2f}{x['pace_ratio']:9.2f}{y['pace_ratio']:10.2f}")
            for key, label in (("pos_cm", "position"), ("off_path_cm", "off-path")):
                diff = np.array([d_ep[e][key] - e_ep[e][key] for e in eps])
                p_val = wilcoxon(diff).pvalue
                print(f"  {label}: mean difference {diff.mean():+.2f} cm (median {np.median(diff):+.2f}), diffusion "
                      f"policy better in {(diff < 0).sum()}/{len(diff)} episodes, Wilcoxon signed-rank p = {p_val:.3g}")


if __name__ == "__main__":
    main()
