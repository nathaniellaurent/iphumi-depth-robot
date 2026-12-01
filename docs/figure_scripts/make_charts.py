"""Data charts for the portfolio README.

Run from anywhere with a Python that has matplotlib, numpy and pandas:
    python docs/portfolio/scripts/make_charts.py
Charts that read evaluation files need the local `outputs/` folder; numbers that only exist in the
written analyses are typed in below, next to the chart that uses them.
"""
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from style import (DP, EVAL, EVO1, GREY, INK, INK2, LIGHT, PI0, REPO, save, setup, wilson)

DP_REPO = REPO.parent / "diffusion_policy"


# ------------------------------------------------------------------ robot success rates
def success_rates():
    # (label, family colour, successes, runs, protocol, depth?)
    rows = [
        ("pi0 RGB, speed mix", PI0, 14, 20, "eval", False),
        ("pi0 + depth, speed mix", PI0, 2, 3, "eval", True),
        ("pi0 RGB, speed mix", PI0, 2, 2, "adhoc", False),
        ("Evo-1 + depth, mixed-speed fine-tune", EVO1, 9, 11, "adhoc", True),
        ("  same model, gravity version 2", EVO1, 5, 6, "adhoc", True),
        ("  same model, gravity refit", EVO1, 1, 4, "adhoc", True),
        ("Evo-1 + depth, 0.33x speed", EVO1, 6, 15, "adhoc", True),
        ("Evo-1 RGB, mixed-speed fine-tune", EVO1, 1, 5, "adhoc", False),
        ("Evo-1 RGB, 0.33x speed", EVO1, 0, 3, "adhoc", False),
        ("Diffusion Policy RGB", DP, 2, 3, "adhoc", False),
        ("Evo-1 + depth, first version", EVO1, 11, 56, "adhoc", True),
        ("Evo-1 RGB, first version (30k steps)", EVO1, 2, 8, "adhoc", False),
        ("Evo-1 RGB, first version (15k steps)", EVO1, 0, 5, "adhoc", False),
    ]
    dates = ["29 Nov", "29 Nov", "29 Nov", "27 Nov", "28-29 Nov", "28 Nov", "28 Nov", "27 Nov", "28 Nov",
             "27 Nov", "25 Nov", "25 Nov", "25 Nov"]
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    y = np.arange(len(rows))[::-1].astype(float)
    y[:2] += 0.6  # gap after the fixed evaluation block
    for yi, (lab, col, k, n, proto, depth), d in zip(y, rows, dates):
        r = k / n
        lo, hi = wilson(k, n)
        solid = proto == "eval"
        ax.barh(yi, r * 100, height=0.62, color=col if solid else "white", edgecolor=col, linewidth=1.4,
                hatch=None if solid else "////", alpha=1.0)
        ax.plot([lo * 100, hi * 100], [yi, yi], color=INK2, lw=1.0, zorder=3)
        ax.text(101, yi, f"{k} / {n}", va="center", ha="left", fontsize=9, color=INK)
        ax.text(-1.5, yi, f"{lab}  ", va="center", ha="right", fontsize=9, color=INK)
        ax.text(-1.5, yi - 0.0, "", va="center")
        ax.text(116, yi, d, va="center", ha="left", fontsize=8.5, color=INK2)
    # operator's marks for the 20-placement evaluation
    ax.plot([85], [y[0]], marker="|", ms=14, mew=2, color=INK)
    ax.text(85, y[0] - 0.42, "operator: 17", fontsize=8, color=INK2, ha="center", va="top")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, y[0] + 1.4)
    ax.set_yticks([])
    ax.set_xlabel("Runs where the tape ended in the bowl (%)")
    ax.set_title("Robot success rate by model", pad=14)
    ax.axhline((y[1] + y[2]) / 2, color=LIGHT, lw=0.8)
    ax.text(0.5, y[0] + 0.62, "Fixed 20-placement evaluation (one episode per placement, 120 s limit, checked on video)", fontsize=8.5,
            color=INK2, va="bottom")
    ax.text(0.5, y[2] + 0.48, "Ad-hoc runs (placements chosen on the day, retries allowed)", fontsize=8.5,
            color=INK2, va="bottom")
    handles = [Patch(facecolor=PI0, edgecolor=PI0, label="pi0"),
               Patch(facecolor=EVO1, edgecolor=EVO1, label="Evo-1"),
               Patch(facecolor=DP, edgecolor=DP, label="Diffusion Policy"),
               Line2D([], [], color=INK2, lw=1, label="95% interval")]
    ax.legend(handles=handles, loc="lower right", ncol=4, bbox_to_anchor=(1.0, -0.17))
    ax.grid(axis="y", visible=False)
    save(fig, "success_rates")


# ------------------------------------------------------------------ offline error vs robot success
def offline_vs_robot():
    pts = [  # label, file, successes, runs, family colour, held-out set, label offsets (panel a, panel b)
        ("Evo-1 RGB 15k", EVAL / "unseen_badgrab_v3_none_015000.csv", 0, 5, EVO1, "last", (-6, 8), (6, 6)),
        ("Evo-1 RGB 30k", EVAL / "unseen_badgrab_v3_none_030000.csv", 2, 8, EVO1, "last", (-8, 8), (6, 6)),
        ("Evo-1 + depth", EVAL / "unseen_badgrab_v3_pointmap_015000_metres.csv", 11, 56, EVO1, "last", (10, -12), (-10, 8)),
        ("Evo-1 RGB, mixed speed", EVAL / "unseen_slowft_none_008000.csv", 1, 5, EVO1, "last", (-6, -12), (6, -10)),
        ("Evo-1 + depth, mixed speed", EVAL / "unseen_slowft_pointmap_008000.csv", 9, 11, EVO1, "last", (6, 6), (6, 6)),
        ("Diffusion Policy", DP_REPO / "outputs/eval_dp/dp_run1_060000.csv", 2, 3, DP, "last", (6, 10), (6, -10)),
        ("Evo-1 RGB, 0.33x", EVAL / "every10_none_030000_heldout_1x.csv", 0, 3, EVO1, "tenth", (-6, 8), (6, 6)),
        ("Evo-1 + depth, 0.33x", EVAL / "every10_pointmap_030000_heldout_1x.csv", 6, 15, EVO1, "tenth", (-8, 0), (6, 6)),
        ("pi0 RGB", EVAL / "speedmix_pi0_030000_heldout_1x.csv", 14, 20, PI0, "tenth", (8, 0), (6, 6)),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for lab, f, k, n, col, held, off_a, off_b in pts:
        d = pd.read_csv(f)
        s = d[d.k <= 15]
        rel, cm, shape = s.pos_cm.mean() / s.still_pos_cm.mean(), s.pos_cm.mean(), s.off_path_cm.mean()
        lo, hi = wilson(k, n)
        for ax, x, off, txt in [(a, rel, off_a, f"{cm:.2f} cm"), (b, shape, off_b, f"{shape:.2f} cm")]:
            ax.plot([x, x], [lo * 100, hi * 100], color=col, lw=1, alpha=0.35, zorder=1)
            ax.scatter(x, k / n * 100, s=30 + 3 * n, marker="o" if held == "last" else "s", color=col,
                       edgecolor="white", linewidth=1.2, zorder=3)
            ax.annotate(f"{lab} ({k}/{n})", (x, k / n * 100), xytext=off, textcoords="offset points", fontsize=7.5,
                        color=INK, ha="left" if off[0] >= 0 else "right", va="center")
    a.set_xlabel("Position error over the played part of each plan,\nrelative to a gripper that stays still (lower is better)")
    b.set_xlabel("Off-path error: distance from the demonstrated path,\nignoring timing (cm, lower is better)")
    a.set_ylabel("Robot success rate (%)")
    a.set_ylim(-6, 106)
    a.set_xlim(0.38, 0.82)
    b.set_xlim(0.85, 2.2)
    a.set_title("Timing-sensitive error: a loose trend")
    b.set_title("Path-shape error: the best-shaped models failed")
    handles = [Line2D([], [], marker="o", ls="", color=GREY, label="held out: last 22 demos"),
               Line2D([], [], marker="s", ls="", color=GREY, label="held out: every tenth demo"),
               Line2D([], [], color=GREY, alpha=0.5, label="95% interval (robot)")]
    b.legend(handles=handles, loc="center right")
    fig.tight_layout(w_pad=2)
    save(fig, "offline_vs_robot")


# ------------------------------------------------------------------ grasp height
def grasp_height():
    sb = pd.read_csv(EVAL / "grasp_height/success_by_height.csv")
    sb = sb[(sb.subset == "all labelled") & (sb.height == "h_half")]
    ch = pd.read_csv(EVAL / "rollouts_28_29nov/close_heights.csv", dtype={"id": str})
    ch = ch[ch.half.notna()]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(len(sb))
    a.bar(x, sb.rate * 100, width=0.7, color=GREY)
    a.errorbar(x, sb.rate * 100, yerr=[(sb.rate - sb.ci95_lo) * 100, (sb.ci95_hi - sb.rate) * 100], fmt="none",
               ecolor=INK2, elinewidth=1)
    for xi, (_, r) in zip(x, sb.iterrows()):
        a.text(xi, -7, f"n={r.closes}", ha="center", fontsize=7.5, color=INK2)
    a.set_xticks(x, [s.replace("-up", "+") for s in sb.bin_mm], fontsize=8.5)
    a.set_ylim(-11, 105)
    a.set_xlabel("Fingertip height above the table at half-close (mm)")
    a.set_ylabel("Closes that lifted the tape (%)")
    a.set_title("Grasps work only when the gripper closes low")
    a.axvline(2.6, color=INK, lw=1, ls="--")
    a.text(2.7, 92, "about 41 mm", fontsize=8.5, color=INK)

    order = [("pi0 RGB speed-mix 30k", "pi0 RGB", PI0), ("pi0 depth speed-mix 30k", "pi0 + depth", PI0),
             ("Depth third-speed 30k", "Evo-1 + depth, 0.33x", EVO1),
             ("Depth slow-motion 8k", "Evo-1 + depth, mixed", EVO1),
             ("RGB slow-motion 8k", "Evo-1 RGB, mixed", EVO1), ("Diffusion Policy 60k", "Diffusion Policy", DP)]
    ch["model"] = ch.model.replace({"060000": "Diffusion Policy 60k"})
    rng = np.random.default_rng(0)
    b.axhspan(0, 41, color="#eef4fc", zorder=0)
    b.text(-0.45, 38, "41 mm or lower", fontsize=8, color=INK2, ha="left", va="top")
    for i, (key, lab, col) in enumerate(order):
        v = ch[ch.model == key].half.values
        b.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=9, color=col, alpha=0.45, linewidth=0)
        m = np.median(v)
        b.plot([i - 0.3, i + 0.3], [m, m], color=INK, lw=2)
        b.text(i + 0.33, m, f"{m:.0f}", fontsize=8.5, va="center", color=INK)
        b.text(i, -14, f"n={len(v)}", fontsize=7.5, ha="center", color=INK2)
    b.set_xticks(range(len(order)), [o[1] for o in order], fontsize=8, rotation=18, ha="right")
    b.set_ylim(-20, 130)
    b.set_ylabel("Height at half-close (mm)")
    b.set_title("Where each model closes on the robot (27-29 Nov)")
    b.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=3)
    save(fig, "grasp_height")


# ------------------------------------------------------------------ depth quality
def depth_quality():
    dc = EVAL / "depth_consistency"
    demo = pd.read_csv(dc / "demo_frames.csv")
    rob = pd.read_csv(dc / "robot_frames.csv")
    fits = pd.read_csv(dc / "fits_per_group.csv")
    panels = [("Demo phone (218 demos)", demo, "all demos", GREY),
              ("Robot phone 1 (same kind as demos)", rob[rob.group == "first phone"], "first phone", EVO1),
              ("Robot phone 2 (accurate depth)", rob[rob.group == "second phone"], "second phone", PI0)]
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.6), sharex=True, sharey=True)
    for ax, (title, d, g, col) in zip(axs, panels):
        d = d[(d.table_predicted_m < 0.35) & d.table_measured_m.notna()]
        if len(d) > 2500:
            d = d.sample(2500, random_state=0)
        ax.scatter(d.table_predicted_m * 100, d.table_measured_m * 100, s=5, alpha=0.25, color=col, linewidth=0)
        ax.plot([5, 35], [5, 35], color=INK, lw=1, ls="--")
        ax.text(34, 40, "perfect reading", fontsize=7.5, color=INK2, ha="right", va="bottom")
        f = fits[(fits.group == g) & (fits.region == "table under 0.35 m")].iloc[0]
        ax.text(0.04, 0.96, f"correlation {f.corr_median:.2f}\nscatter {f.scatter_mm_median:.0f} mm",
                transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("True distance to the table (cm)")
    axs[0].set_ylabel("Distance the phone's depth reports (cm)")
    axs[0].set_ylim(0, 220)
    axs[0].set_xlim(8, 36)
    fig.suptitle("Phone depth near the table: noisy in the demos, accurate on the second robot phone",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "depth_quality")


# ------------------------------------------------------------------ speed copying
def speed_copying():
    pace = []
    for lab, f, col in [("Evo-1 RGB, 0.33x only", "every10_none_030000_heldout_1x.csv", EVO1),
                        ("Evo-1 + depth, 0.33x only", "every10_pointmap_030000_heldout_1x.csv", EVO1),
                        ("Evo-1 + depth, mixed speeds", "unseen_slowft_pointmap_008000.csv", EVO1),
                        ("pi0 RGB, speed mix + motion noise", "speedmix_pi0_030000_heldout_1x.csv", PI0)]:
        d = pd.read_csv(EVAL / f)
        r = d[d.k == 16].iloc[0]
        pace.append((lab, r.along_path_policy_cm / r.along_path_recording_cm, col))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.2), gridspec_kw={"width_ratios": [1.3, 1]})
    y = np.arange(len(pace))[::-1]
    for yi, (lab, p, col) in zip(y, pace):
        a.barh(yi, p, color=col, height=0.6)
        a.text(p + 0.02, yi, f"{p:.2f}", va="center", fontsize=9)
    a.axvline(1, color=INK, lw=1, ls="--")
    a.set_yticks(y, [p[0] for p in pace], fontsize=9)
    a.set_xlim(0, 1.3)
    a.set_xlabel("Planned progress after 0.8 s / the demonstrator's progress")
    a.set_title("Pace on held-out demos played at normal speed")
    a.grid(axis="y", visible=False)
    # simulator diagnosis, standing still: distance planned over one 32-step plan
    rows = [("0.33x-only models", 48, 57, EVO1), ("mixed-speed models", 99, 102, EVO1)]
    for yi, (lab, lo, hi, col) in zip([1, 0], rows):
        b.barh(yi, hi, color=col, height=0.55, alpha=0.35)
        b.barh(yi, lo, color=col, height=0.55)
        b.text(hi + 2, yi, f"{lo}-{hi} mm", va="center", fontsize=9)
    b.set_yticks([1, 0], [r[0] for r in rows], fontsize=9)
    b.set_xlim(0, 125)
    b.set_xlabel("Distance planned over one 1.6 s plan from standstill (mm)")
    b.set_title("Starting still, 0.33x models plan half the motion")
    b.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=3)
    save(fig, "speed_copying")


# ------------------------------------------------------------------ oscillation
def oscillation():
    # wrist swing (commanded rotation, 0.8-1.4 Hz band) and median plan delay, from the 27-29 Nov rollout analysis
    pts = [("Evo-1 + depth, 0.33x", 9, 2.2, EVO1, (8, 0)), ("Evo-1 + depth, mixed", 9, 1.6, EVO1, (8, -4)),
           ("Evo-1 RGB, 0.33x", 6, 1.4, EVO1, (8, -7)), ("Evo-1 RGB, mixed", 6, 1.5, EVO1, (8, 7)),
           ("Diffusion Policy", 3, 1.4, DP, (0, 12)), ("pi0 RGB", 5, 0.7, PI0, (8, 0)),
           ("pi0 + depth (2 runs)", 6, 1.1, PI0, (8, 0))]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
    for lab, d, s, col, off in pts:
        a.scatter(d, s, s=60, color=col, edgecolor="white", linewidth=1.2, zorder=3)
        a.annotate(lab, (d, s), xytext=off, textcoords="offset points", fontsize=8.5, va="center",
                   ha="center" if off[0] == 0 else "left")
    a.set_xlim(2, 12.5)
    a.set_ylim(0, 2.6)
    a.set_xlabel("Inference delay, median (control steps of 50 ms)")
    a.set_ylabel("Wrist swing, median (degrees)")
    a.set_title("Slower models swing the wrist more")
    # share of the previous plan's turn that the next plan undoes (Evo-1 depth 0.33x)
    bars = [("As run (delay 9 steps)", 85), ("Motion input set to zero", 65),
            ("Motion taken from the latest plan", 51), ("One run with a 5-step delay", 15)]
    y = np.arange(len(bars))[::-1]
    for yi, (lab, v) in zip(y, bars):
        b.barh(yi, v, color=EVO1 if yi == y[0] else GREY, height=0.6)
        b.text(v + 1.5, yi, f"{v}%", va="center", fontsize=9)
    b.set_yticks(y, [x[0] for x in bars], fontsize=9)
    b.set_xlim(0, 100)
    b.set_xlabel("Share of the last turn the next plan undoes (%)")
    b.set_title("Evo-1 + depth, 0.33x: each plan reverses the last")
    b.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=3)
    save(fig, "oscillation")


# ------------------------------------------------------------------ gravity and friction
def gravity():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    a.barh(0, 2.3, color=GREY, height=0.5)
    a.barh(0, 7.1, left=2.3, color=EVO1, height=0.5)
    a.text(1.15, 0, "gravity\n2.3", ha="center", va="center", fontsize=8.5, color="white")
    a.text(2.3 + 3.55, 0, "friction 7.1", ha="center", va="center", fontsize=9, color="white")
    a.text(9.6, 0, "9.5 mm", va="center", fontsize=9)
    a.set_xlim(0, 11.5)
    a.set_ylim(-0.6, 0.6)
    a.set_yticks([])
    a.set_xlabel("Arm stops above its target near the table (mm)")
    a.set_title("Near the table the error is mostly friction")
    a.grid(axis="y", visible=False)
    rows = [("Gravity refit (4 runs)", 14.5, "3 of 4 carries hit the bowl", GREY),
            ("Gravity version 2 (6 runs)", 5.8, "0 of 8 carries hit the bowl", EVO1)]
    for yi, (lab, v, note, col) in zip([1, 0], rows):
        b.barh(yi, v, color=col, height=0.55)
        b.text(v + 0.4, yi, f"{v} mm  ({note})", va="center", fontsize=8.5)
    b.set_yticks([1, 0], [r[0] for r in rows], fontsize=9)
    b.set_xlim(0, 30)
    b.set_xlabel("Fingertip below target while carrying, median (mm)")
    b.set_title("Evo-1 + depth: carrying the tape")
    b.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=3)
    save(fig, "gravity")


# ------------------------------------------------------------------ simulator fidelity
def sim_fidelity():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 2.9), gridspec_kw={"width_ratios": [1.2, 1]})
    rows = [("Real pictures", 97, INK2), ("Simulator, first render", 34, LIGHT), ("Simulator, after fixes", 72, GREY)]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, col) in zip(y, rows):
        a.barh(yi, v, color=col, height=0.6)
        a.text(v + 1.5, yi, f"{v}%", va="center", fontsize=9)
    a.set_yticks(y, [r[0] for r in rows], fontsize=9)
    a.set_xlim(0, 110)
    a.set_xlabel("Frames where the policy plans a close (%)")
    a.set_title("Pictures: the policy reacts differently")
    a.grid(axis="y", visible=False)
    rows = [("Real robot", 44.3, INK2), ("Simulator", 44.5, GREY)]
    for yi, (lab, v, col) in zip([1, 0], rows):
        b.barh(yi, v, color=col, height=0.55)
        b.text(v + 1, yi, f"{v} mm", va="center", fontsize=9)
    b.set_yticks([1, 0], [r[0] for r in rows], fontsize=9)
    b.set_xlim(0, 60)
    b.set_xlabel("Close height, median, same RGB model (mm)")
    b.set_title("Physics and control: a close match")
    b.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=3)
    save(fig, "sim_fidelity")


# ------------------------------------------------------------------ training curves
def parse_lerobot(path):
    """Training-loss lines print rounded steps ("2K"); lines sharing one rounded value are spread evenly over it."""
    stages, held = [[]], []
    offset, last = 0, -1
    for line in open(path, errors="ignore"):
        m = re.search(r"step:(\d+(?:\.\d+)?)(K?) .*?loss:([0-9.]+)", line)
        if m:
            raw = float(m.group(1)) * (1000 if m.group(2) else 1)
            if raw < last:  # a new training stage restarts the step counter
                stages.append([])
            last = raw
            stages[-1].append((raw, m.group(2) == "K", float(m.group(3))))
        m = re.search(r"step (\d+): eval_loss=([0-9.]+)", line)
        if m:
            held.append((len(stages) - 1, float(m.group(1)), float(m.group(2))))
    train, offsets = [], []
    for rows in stages:
        offsets.append(offset)
        i, prev = 0, 0.0
        while i < len(rows):
            j = i
            while j < len(rows) and rows[j][0] == rows[i][0]:
                j += 1
            v, rounded = rows[i][0], rows[i][1]
            lo = max(v - 500, prev)
            hi = min(v + 500, rows[-1][0]) if rows[-1][0] > lo else v + 500
            xs = np.linspace(lo, hi, j - i + 1)[1:] if rounded else [v] * (j - i)
            prev = xs[-1]
            train += [(offset + x, rows[k][2]) for x, k in zip(xs, range(i, j))]
            i = j
        offset += rows[-1][0] if rows else 0
    held = [(offsets[st] + s, v) for st, s, v in held]
    return np.array(train), np.array(held)


def smooth(v, k=9):
    if len(v) < k:
        return v
    return np.convolve(np.pad(v, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")


MODAL_LOGS = REPO / "outputs" / "modal_logs"  # every run's logs, pulled from the Modal volume


def modal_metrics(*paths, offsets=None):
    """metrics.jsonl written on the training machine (exact steps); stages joined end to end."""
    train, held = [], []
    for path, off in zip(paths, offsets or [0] * len(paths)):
        for line in open(path):
            r = json.loads(line)
            if r.get("kind") == "train":
                train.append((off + r["step"], r["loss"]))
            elif r.get("kind") == "eval":
                held.append((off + r["step"], r["eval_loss"]))
    return np.array(train), np.array(held)


def trackio_run(prefix, offset=3000):
    """The shared metrics store the earlier runs logged to (stage 1, then stage 2 shifted by its length)."""
    import sqlite3
    db = sqlite3.connect(MODAL_LOGS / "shared_trackio" / "trackio" / "iphumi.db")
    train, held = [], []
    for stage, off in (("stage1", 0), ("stage2", offset)):
        for step, m in db.execute("select step, metrics from metrics where run_name like ? order by step",
                                  (f"{prefix}_{stage}-%",)):
            m = json.loads(m)
            if "train/loss" in m:
                train.append((off + step, m["train/loss"]))
            if "eval/eval_loss" in m:
                held.append((off + step, m["eval/eval_loss"]))
    return np.array(train), np.array(held)


def training_curves():
    logs = REPO / "outputs" / "logs"
    evo_t, evo_h = parse_lerobot(logs / "rowema_rgb_train.log")
    evod_t, evod_h = trackio_run("tape-bowl-v3-rowema_pointmap")
    slow = MODAL_LOGS / "tape-bowl-v3-slow033-every10_pointmap" / "logs"
    slow_t, slow_h = modal_metrics(slow / "stage1/metrics.jsonl", slow / "stage2/metrics.jsonl", offsets=[0, 3000])
    pi_t, pi_h = modal_metrics(MODAL_LOGS / "tape-bowl-v3-speedmix-every10_pi0/logs/train/metrics.jsonl")
    pid_t, pid_h = modal_metrics(MODAL_LOGS / "tape-bowl-v3-speedmix-every10_pi0_pointmap/logs/train/metrics.jsonl")
    dpt, dph = [], []
    for line in open(DP_REPO / "outputs/dp_run1/log.jsonl"):
        r = json.loads(line)
        if r.get("event") == "heldout":
            dph.append((r["step"], r["loss_ema"]))
        elif "loss" in r and "step" in r and "event" not in r:
            dpt.append((r["step"], r["loss"]))
    dpt, dph = np.array(dpt), np.array(dph)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.4))
    axs = axs.ravel()
    for ax, (title, t, h, col, note) in zip(axs, [
            ("Evo-1 RGB (3k + 30k steps)", evo_t, evo_h, EVO1, "dotted"),
            ("Evo-1 + depth (3k + 30k steps)", evod_t, evod_h, EVO1, "dotted"),
            ("Diffusion Policy (60k steps)", dpt, dph, DP, ""),
            ("Evo-1 + depth, 0.33x data (3k + 30k)", slow_t, slow_h, EVO1, "dotted"),
            ("pi0 RGB, speed mix (30k steps)", pi_t, pi_h, PI0, ""),
            ("pi0 + depth, speed mix (30k steps)", pid_t, pid_h, PI0, "")]):
        ax.plot(t[:, 0] / 1000, smooth(t[:, 1]), color=col, lw=1.6, label="training loss")
        ax.plot(h[:, 0] / 1000, h[:, 1], color=INK, lw=1, ls="--", marker="o", ms=3, label="held-out loss")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Training step (thousands)")
        if note == "dotted":
            ax.axvline(3, color=INK2, lw=0.8, ls=":")
    for ax in (axs[0], axs[3]):
        ax.set_ylabel("Loss (log scale)")
    axs[0].legend(loc="upper right")
    fig.text(0.5, 0.005, "Dotted line: end of Evo-1's first stage (large parts frozen).", ha="center", fontsize=8,
             color=INK2)
    fig.tight_layout(w_pad=2, h_pad=1.5, rect=(0, 0.02, 1, 1))
    save(fig, "training_curves")

    # Diffusion Policy: held-out loss rises while the offline error keeps falling
    steps, err = [], []
    for s in [5001, 10000, 20000, 30000, 40000, 50000, 60000]:
        d = pd.read_csv(DP_REPO / f"outputs/eval_dp/dp_run1_{s:06d}.csv")
        steps.append(s / 1000)
        err.append(d[d.k <= 15].pos_cm.mean())
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.4, 4.2), sharex=True)
    keep = dph[:, 0] >= 5000
    a.plot(dph[keep, 0] / 1000, dph[keep, 1], color=INK, lw=1.4, marker="o", ms=3)
    a.set_ylabel("Held-out loss")
    a.set_title("Diffusion Policy: held-out loss rises while real error falls")
    b.plot(steps, err, color=DP, lw=1.8, marker="o", ms=4)
    b.set_ylabel("Offline error (cm)")
    b.set_xlabel("Training step (thousands)")
    fig.tight_layout()
    save(fig, "heldout_loss_vs_error")


if __name__ == "__main__":
    setup()
    success_rates()
    offline_vs_robot()
    grasp_height()
    depth_quality()
    speed_copying()
    oscillation()
    gravity()
    sim_fidelity()
    training_curves()
