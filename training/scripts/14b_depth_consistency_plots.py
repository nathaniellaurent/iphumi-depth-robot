"""Figures for 14_depth_consistency.py, from its CSVs in outputs/eval/depth_consistency.

Needs matplotlib (not in the "vla" environment; run with the "iphumi" environment's Python).
  depth_vs_distance.png      measured depth in the table window against the distance geometry predicts, per demo
                             session, all demos, first and second phone on the arm (median per bin, 10-90% band)
  per_episode_fits.png       per demo episode / robot run: slope, correlation and scatter around the line
  example_descents.png       measured depth against the camera's height above the table, single descents / runs
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "outputs" / "eval" / "depth_consistency"
COL = {"all demos": "#1baf7a", "first phone": "#eb6834", "second phone": "#2a78d6"}
INK, MUTED, SESSION = "#0b0b0b", "#52514e", "#b9b8b3"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})


def fig_curves():
    B = pd.read_csv(OUT / "by_distance_bin.csv")
    B = B[(B.region == "table") & (B.frames >= 10)]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    lim = [0.1, 0.85]
    ax.plot(lim, lim, ls="--", lw=1, color=MUTED)
    ax.text(0.62, 0.57, "measured = true", color=MUTED, rotation=33)
    first_session = True
    for g, b in B.groupby("group"):
        if g.startswith("demo "):
            ax.plot(b.predicted_median_m, b.measured_median_m, color=SESSION, lw=1, marker="o", ms=3,
                    label="each demo session (6)" if first_session else None, zorder=1)
            first_session = False
    for g in ("all demos", "first phone", "second phone"):
        b = B[B.group == g]
        ax.fill_between(b.predicted_median_m, b.measured_p10_m, b.measured_p90_m, color=COL[g], alpha=0.15, lw=0)
        ax.plot(b.predicted_median_m, b.measured_median_m, color=COL[g], lw=2, marker="o", ms=5,
                label={"all demos": "training demos (iPhone 13 Pro), 218 episodes",
                       "first phone": "robot, first phone, 37 runs", "second phone": "robot, second phone, 16 runs"}[g],
                zorder=3)
    ax.set_xlim(*lim)
    ax.set_ylim(0, 2.0)
    ax.set_xlabel("true distance to the table, from the pose (m)")
    ax.set_ylabel("measured depth, middle of the table window (m)")
    ax.set_title("Depth against true distance: median per distance band, shaded 1 in 10 to 9 in 10", color=INK, fontsize=10)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "depth_vs_distance.png", dpi=130)


def fig_fits():
    U = pd.read_csv(OUT / "fits_per_episode_or_run.csv")
    U = U[U.region == "table"].copy()
    U["who"] = np.where(U.source == "demo", "all demos", U.group)
    order = ["all demos", "first phone", "second phone"]
    names = {"all demos": "demos\n(218 episodes)", "first phone": "first phone\n(35 runs)",
             "second phone": "second phone\n(15 runs)"}
    fig, axs = plt.subplots(1, 3, figsize=(11, 4))
    for ax, (col, title, ylim) in zip(axs, (("slope", "slope (1 = moves exactly with distance)", (-1, 4)),
                                            ("corr", "correlation with true distance", (-0.5, 1.0)),
                                            ("scatter_mm", "scatter around the line (mm)", (0, 400)))):
        rng = np.random.default_rng(0)
        for i, w in enumerate(order):
            v = U[U.who == w][col].to_numpy()
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=10, color=COL[w], alpha=0.55, lw=0)
            ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=INK, lw=2)
        if col == "slope":
            ax.axhline(1, ls="--", color=MUTED, lw=1)
        ax.set_xticks(range(3), [names[w] for w in order])
        ax.set_ylim(*ylim)
        ax.set_title(title, color=INK, fontsize=10)
    fig.suptitle("Each dot is one demo descent or one robot run (table window); black bar = median", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "per_episode_fits.png", dpi=130)


def fig_examples():
    D = pd.read_csv(OUT / "demo_frames.csv")
    R = pd.read_csv(OUT / "robot_frames.csv", dtype={"run": str})
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    ax = axs[0]
    sizes = D.groupby("episode").size()
    pal = ["#6250d6", "#e87ba4", "#eda100", "#008300", "#e34948"]
    for e, c in zip([e for e in (0, 40, 100, 150, 200) if e in sizes.index], pal):
        g = D[D.episode == e].sort_values("t")
        ax.plot(1000 * g.cam_height_m, g.table_measured_m, lw=1.2, marker=".", ms=3, color=c, label=f"episode {e}")
    ax.set_title("training demos: single descents (drops near 0.1 m = collapsed pictures)", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for ax, ph in zip(axs[1:], ("first phone", "second phone")):
        r = R[R.group == ph]
        ax.scatter(1000 * r.cam_height_m, r.table_measured_m, s=5, color=COL[ph], alpha=0.4, lw=0, label="every observation")
        ax.set_title(f"robot, {ph}: all observations", color=INK, fontsize=10)
    for ax in axs:
        h = np.linspace(120, 450, 50)
        ax.plot(h, h / 1000 / np.cos(np.radians(30)), ls="--", color=MUTED, lw=1)
        ax.set_xlabel("camera height above the table (mm)")
    axs[0].set_ylabel("measured depth, table window (m)")
    axs[0].text(300, 0.2, "true depth, camera\ntilted 30 degrees", color=MUTED, fontsize=8)
    axs[0].set_ylim(0, 2.2)
    fig.tight_layout()
    fig.savefig(OUT / "example_descents.png", dpi=130)


if __name__ == "__main__":
    fig_curves()
    fig_fits()
    fig_examples()
    print("figures written to", OUT)
