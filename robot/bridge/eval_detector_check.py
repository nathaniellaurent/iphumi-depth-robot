"""How well eval_assist.Detector finds "tape let go into the bowl" on the labelled real runs (25 and 27 Nov).

    python bridge/eval_detector_check.py                 # the default settings, with every miss and false alarm
    python bridge/eval_detector_check.py --sweep         # a grid of settings

Each run's log (measured joints, commanded gripper) is played through the detector step by step, as it would see the
bridge live, with the bowl where that run had it. Every release of the gripper is one case:
  positive  the tape went into the bowl at this release (the video labels; 25 Nov: the release that put it there in
            the runs that succeeded without a hand),
  negative  any other release.
Here the detector is never stopped by a freeze; releases after a run's first success are not judged (live, the
episode ends there).

Labels: 27 Nov from the per-close video labels (the recordings page: labels/<run>.json); 25 Nov from
outputs/rollout_analysis_2026-11-25/out/combined/run_outcomes.csv (success without a hand) and
grasps/held_release.csv + attempts.csv (which held release was the carry to the bowl, by its log row).
Bowl positions: 25 Nov scene.json (multi-view fits); 27 Nov eval_layouts_27nov.json (the same fit on that day's
frames; runs whose bowl could not be fitted are left out and counted).
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_assist as ea  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs"

# 27 Nov: (run, close number in the log, counted as the commanded gripper going under 0.5) of every release that put
# the tape into the bowl.
POS_27 = {"150859": [4], "151009": [4], "151054": [0], "151454": [4], "152041": [7], "152320": [0, 5], "152452": [2],
          "152718": [1, 8], "152820": [0], "153222": [1, 2], "153454": [12, 13], "153927": [2]}
# Releases that are not successes but where the tape was over or on the bowl (worth a look by the operator).
NEAR_27 = {"153222": [0], "154154": [42]}  # tape left on the rim; released over the bowl, landed beside it
# 25 Nov, runs that succeeded without a hand: the log row at which the carrying grasp re-opened (attempts.csv
# open_row of the held release noted "carried to/into bowl").
POS_25 = {"204547": [438], "205634": [167], "230340": [567], "230419": [307], "230545": [159],
          "230910": [706, 1654], "231238": [580], "231319": [425], "232116": [338], "232250": [875],
          "233106": [355], "234819": [433], "235016": [515]}
# 25 Nov runs where the tape ended in the bowl with a hand involved somewhere: left out (neither class is sure).
HAND_25 = {"170659", "171123", "171219", "231652", "181601"}


def releases(cmd, closed_below=0.5):
    """[(close number, row it closed, row it opened)] from the commanded gripper."""
    out, shut, n = [], None, 0
    for i in range(1, len(cmd)):
        if shut is None and cmd[i] < closed_below <= cmd[i - 1]:
            shut = i
        elif shut is not None and cmd[i] >= closed_below:
            out.append((n, shut, i))
            n, shut = n + 1, None
    return out


def bowls() -> dict:
    out = {}
    scene = json.loads(ea.SCENE_JSON.read_text())["placements"]
    for k, v in scene.items():
        if v.get("bowl_xy"):
            out["20261125-" + k] = (v["bowl_xy"], v.get("tape_xy"))
    for k, v in json.loads(ea.LAYOUTS_27NOV.read_text()).items():
        if v.get("bowl"):
            out["20261127-" + k] = (v["bowl"]["xy"], v.get("tape", {}).get("xy"))
    return out


def load(path):
    z = np.load(path)
    return z["step"].astype(int), z["measured"], z["target"][:, 6]


def evaluate(params: ea.DetectorParams, arm, table, cache: dict, verbose=False) -> dict:
    B = bowls()
    res = {"tp": 0, "fn": 0, "fp": 0, "tn": 0, "near_fired": 0, "near": 0, "runs": 0, "skipped_no_bowl": 0,
           "misses": [], "false": [], "by_day": {}}
    for f in sorted(glob.glob(str(RUNS / "iphumi_rollout-2026112[57]-*.npz"))):
        rid = Path(f).stem[len("iphumi_rollout-"):]
        day, stamp = rid.split("-")
        if day == "20261125" and stamp in HAND_25:
            continue
        if rid not in B:
            res["skipped_no_bowl"] += 1
            continue
        if f not in cache:
            cache[f] = load(f)
        step, meas, cmd = cache[f]
        det = ea.Detector(arm, table, B[rid][0], B[rid][1], params)
        fired = set()
        first_pos = None
        for i in range(len(step)):
            if det.update((step[i] - step[0]) / 20.0, int(step[i]), meas[i], float(cmd[i])) is not None:
                fired.add(i)
        res["runs"] += 1
        d = res["by_day"].setdefault(day, {"tp": 0, "fn": 0, "fp": 0, "tn": 0})
        rel = releases(cmd, params.closed_below)
        # 25 Nov labels give the log row of the re-opening, found by another script's rule: the release nearest it
        # (within 1.5 s) among the grasps is the one
        pos25 = set()
        for r in POS_25.get(stamp, []) if day == "20261125" else []:
            held = [j for j in range(len(rel)) if rel[j][2] - rel[j][1] >= 16]  # shut 0.8 s or more: a grasp
            j = min(held, key=lambda j: abs(rel[j][2] - r), default=None)
            if j is not None and abs(rel[j][2] - r) <= 30:
                pos25.add(j)
        for n, i_shut, i_open in rel:
            if first_pos is not None:
                break  # live, the episode would have ended at the first success: later releases do not count
            if day == "20261127":
                pos = n in POS_27.get(stamp, [])
                near = n in NEAR_27.get(stamp, [])
            else:
                pos = n in pos25
                near = False
            hit = i_open in fired
            if pos:
                first_pos = n
            if near:
                res["near"] += 1
                res["near_fired"] += hit
                continue
            key = ("tp" if hit else "fn") if pos else ("fp" if hit else "tn")
            res[key] += 1
            d[key] += 1
            where = f"{rid} close {n} (log time {(step[i_open] - step[0]) / 20:.1f} s)"
            if key == "fn":
                res["misses"].append(where)
            if key == "fp":
                res["false"].append(where)
    tp, fp, fn = res["tp"], res["fp"], res["fn"]
    res["precision"] = tp / max(tp + fp, 1)
    res["recall"] = tp / max(tp + fn, 1)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()
    from yam_console import kinematics_core as kc

    arm, table, cache = kc.load_arm(end_effector="umi_phone_plate_20deg"), ea.Table.load(), {}
    if args.sweep:
        print("bowl carry lift shut height | TP FN FP TN | precision recall")
        print("(bowl radius, carry, lift in mm; shut s; lowest release height mm)")
        for br, carry, lift, cs, mh in itertools.product((0.09, 0.10, 0.12, 0.14), (0.0, 0.03, 0.05, 0.08),
                                                         (0.02, 0.04), (0.5, 0.8), (0.0, 0.03)):
            p = ea.DetectorParams(bowl_radius=br, min_carry=carry, min_lift=lift, min_closed_s=cs, min_height=mh)
            r = evaluate(p, arm, table, cache)
            print(f"{br * 1000:5.0f} {carry * 1000:4.0f} {lift * 1000:4.0f} {cs:4.1f} {mh * 1000:3.0f} | "
                  f"{r['tp']:3d} {r['fn']:3d} "
                  f"{r['fp']:3d} {r['tn']:4d} | {r['precision']:.2f} {r['recall']:.2f}", flush=True)
        return
    p = ea.DetectorParams()
    r = evaluate(p, arm, table, cache)
    print(f"settings: {p}")
    print(f"runs judged {r['runs']} (left out: {r['skipped_no_bowl']} without a bowl position, "
          f"{len(HAND_25)} with a hand in the success)")
    for day, d in r["by_day"].items():
        print(f"  {day}: {d['tp']} of {d['tp'] + d['fn']} into-the-bowl releases found; {d['fp']} false alarms "
              f"among {d['fp'] + d['tn']} other releases")
    print(f"all: precision {r['precision']:.2f}, recall {r['recall']:.2f}; near misses (tape on the rim / landed "
          f"beside) fired {r['near_fired']} of {r['near']}")
    print("missed:", *r["misses"], sep="\n  ")
    print("false alarms:", *r["false"], sep="\n  ")


if __name__ == "__main__":
    main()
