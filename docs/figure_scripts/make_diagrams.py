"""Block diagrams for the portfolio README (data pipeline, model architectures, rollout system, real-time chunking).

    python docs/portfolio/scripts/make_diagrams.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from style import DP, EVO1, GREY, INK, INK2, LIGHT, PI0, TINT, save, setup


def canvas(w, h, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.set_aspect("equal")
    return fig, ax


def box(ax, x, y, w, h, title, sub="", col=GREY, fill=None, fs=9, bold=True, dashed=False):
    fill = fill or TINT.get(col, "#f4f3f1")
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fill, ec=col,
                                lw=1.3, ls="--" if dashed else "-"))
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color=INK)
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=fs - 1.5, color=INK2,
                linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color=INK)


def arrow(ax, p, q, col=INK2, lw=1.2, label="", lpos=0.5, loff=(0, 0.12), fs=7.5, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10, color=col, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        mx, my = p[0] + (q[0] - p[0]) * lpos + loff[0], p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(mx, my, label, ha="center", va="bottom", fontsize=fs, color=INK2)


def plus(ax, x, y, col):
    ax.add_patch(plt.Circle((x, y), 0.17, fc="white", ec=col, lw=1.4))
    ax.text(x, y - 0.01, "+", ha="center", va="center", fontsize=11, color=col, fontweight="bold")


# ------------------------------------------------------------------ data pipeline
def pipeline():
    fig, ax = canvas(15, 3.3, (11, 2.45))
    box(ax, 0.1, 1.6, 2.6, 1.6, "Handheld demos", "iPhone on a gripper\n60 Hz colour, LiDAR depth,\nphone pose, finger width")
    box(ax, 3.3, 1.6, 2.6, 1.6, "iPhUMI processing", "phone pose tracking\nfinger width from video\nbad recordings set aside")
    box(ax, 6.5, 1.6, 2.6, 1.6, "Robot dataset", "218 demos, 20 Hz\ncolour 448x448, depth\nper-demo camera numbers")
    box(ax, 9.7, 1.6, 2.6, 1.6, "Speed mix", "196 demos at 1x\n+ 44 at 0.67x, 44 at 0.33x\nevery 10th demo held out")
    box(ax, 12.9, 1.6, 2.0, 1.6, "Training", "cloud H100\n30,000 steps\nabout 7-13 h")
    for a, b in [(2.7, 3.3), (5.9, 6.5), (9.1, 9.7), (12.3, 12.9)]:
        arrow(ax, (a, 2.4), (b, 2.4))
    ax.text(7.8, 1.25, "keep every 3rd frame", ha="center", fontsize=7.5, color=INK2)
    ax.text(11.0, 1.25, "slow copies keep every 2nd\nor every frame, still\nlabelled 20 Hz",
            ha="center", va="top", fontsize=7.5, color=INK2)
    ax.text(13.9, 1.25, "motion input zeroed\n30% of the time, else\nscaled 0.3x to 1.5x",
            ha="center", va="top", fontsize=7.5, color=INK2)
    save(fig, "pipeline", svg=True)


# ------------------------------------------------------------------ Evo-1
def arch_evo1():
    fig, ax = canvas(15, 7.4, (11, 5.4))
    col = EVO1
    # colour branch
    box(ax, 0.1, 5.3, 2.2, 1.1, "Phone image", "448 x 448 colour", col=GREY)
    box(ax, 2.9, 5.3, 2.5, 1.1, "Vision encoder", "InternViT + projector", col=col)
    arrow(ax, (2.3, 5.85), (2.9, 5.85))
    ax.text(6.55, 6.62, "256 image tokens", ha="center", fontsize=7.5, color=INK2)
    # depth branch
    box(ax, 0.1, 3.2, 2.2, 1.3, "LiDAR depth", "256 x 192, metres\n+ camera numbers", col=GREY)
    box(ax, 2.9, 3.2, 2.5, 1.3, "Point map", "3D point per pixel,\nin the gripper's frame", col=GREY)
    box(ax, 5.9, 3.0, 3.0, 1.6, "Depth encoder", "trainable copy of the vision\nencoder, full precision, +308 M\nlast projector layer starts at 0",
        col=col, dashed=True)
    arrow(ax, (2.3, 3.85), (2.9, 3.85))
    arrow(ax, (5.4, 3.85), (5.9, 3.85))
    plus(ax, 7.4, 5.85, col)
    arrow(ax, (5.4, 5.85), (7.23, 5.85))
    arrow(ax, (7.4, 4.5), (7.4, 5.68), label="added to the\nsame 256 tokens", lpos=0.45, loff=(0.95, -0.2))
    # text
    box(ax, 0.1, 1.2, 2.2, 1.1, "Instruction", '"put the tape\nin the bowl"', col=GREY)
    # language model
    box(ax, 9.5, 3.2, 2.4, 3.2, "Language model", "InternVL3-1B,\nfirst 14 layers\n\nreads image and\ntext tokens", col=col)
    arrow(ax, (7.57, 5.85), (9.5, 5.85))
    arrow(ax, (2.3, 1.75), (9.2, 1.75), style="-")
    arrow(ax, (9.2, 1.75), (9.5, 3.4), rad=0.0)
    # action head
    box(ax, 12.5, 3.2, 2.4, 3.2, "Action head", "flow matching\n8 cross-attention\nblocks, 107 M\n\n10 denoising steps", col=col)
    arrow(ax, (11.9, 4.8), (12.5, 4.8))
    box(ax, 12.5, 1.2, 2.4, 1.1, "State", "last motion (9)\n+ finger width (1)", col=GREY)
    arrow(ax, (13.7, 2.3), (13.7, 3.2))
    ax.text(13.7, 7.0, "32 x 10 plan", ha="center", fontsize=9, fontweight="bold")
    ax.text(13.7, 6.6, "relative gripper poses + width", ha="center", fontsize=7.5, color=INK2)
    arrow(ax, (13.7, 6.4), (13.7, 6.55), style="-")
    ax.text(0.1, 0.4, "Solid: Evo-1 RGB (760 M parameters).  Dashed: the point-map depth branch. At step 0 its output "
            "is zero, so the depth model starts out identical to the RGB model.", fontsize=7.5, color=INK2)
    save(fig, "arch_evo1", svg=True)


# ------------------------------------------------------------------ pi0
def arch_pi0():
    fig, ax = canvas(15, 7.4, (11, 5.4))
    col = PI0
    box(ax, 0.1, 5.3, 2.2, 1.1, "Phone image", "224 x 224 colour", col=GREY)
    box(ax, 2.9, 5.3, 2.5, 1.1, "SigLIP encoder", "+ projector", col=col)
    arrow(ax, (2.3, 5.85), (2.9, 5.85))
    ax.text(6.55, 6.62, "256 image tokens", ha="center", fontsize=7.5, color=INK2)
    box(ax, 0.1, 3.2, 2.2, 1.3, "LiDAR depth", "256 x 192, metres\n+ camera numbers", col=GREY)
    box(ax, 2.9, 3.2, 2.5, 1.3, "Point map", "224 x 224,\ngripper frame", col=GREY)
    box(ax, 5.9, 3.0, 3.0, 1.6, "Depth encoder", "trainable copy of SigLIP,\nfull precision, +0.4 B\nprojector starts at 0", col=col,
        dashed=True)
    arrow(ax, (2.3, 3.85), (2.9, 3.85))
    arrow(ax, (5.4, 3.85), (5.9, 3.85))
    plus(ax, 7.4, 5.85, col)
    arrow(ax, (5.4, 5.85), (7.23, 5.85))
    arrow(ax, (7.4, 4.5), (7.4, 5.68), label="added after\nthe projector", lpos=0.45, loff=(0.9, -0.2))
    box(ax, 0.1, 1.2, 2.2, 1.1, "Instruction", '"put the tape\nin the bowl"', col=GREY)
    box(ax, 9.5, 3.2, 2.4, 3.2, "PaliGemma", "Gemma 2B\nlanguage model\n\nimage + text\ntokens", col=col)
    arrow(ax, (7.57, 5.85), (9.5, 5.85))
    arrow(ax, (2.3, 1.75), (9.2, 1.75), style="-")
    arrow(ax, (9.2, 1.75), (9.5, 3.4))
    box(ax, 12.5, 3.2, 2.4, 3.2, "Action expert", "Gemma 300M\nflow matching\n\nattends to the\nPaliGemma layers\n10 steps", col=col)
    arrow(ax, (11.9, 4.8), (12.5, 4.8))
    box(ax, 12.5, 1.2, 2.4, 1.1, "State", "last motion (9)\n+ finger width (1)", col=GREY)
    arrow(ax, (13.7, 2.3), (13.7, 3.2))
    ax.text(13.7, 7.0, "32 x 10 plan", ha="center", fontsize=9, fontweight="bold")
    ax.text(13.7, 6.6, "relative gripper poses + width", ha="center", fontsize=7.5, color=INK2)
    ax.text(0.1, 0.4, "Solid: pi0 RGB (about 3.3 B parameters, bf16).  Dashed: the same point-map depth method as Evo-1, "
            "added onto the image tokens.", fontsize=7.5, color=INK2)
    save(fig, "arch_pi0", svg=True)


# ------------------------------------------------------------------ Diffusion Policy
def arch_dp():
    fig, ax = canvas(15, 3.6, (11, 2.65))
    col = DP
    box(ax, 0.1, 1.4, 2.4, 1.3, "Two phone images", "now and one step ago\n212 x 212 crop", col=GREY)
    box(ax, 3.1, 1.4, 2.6, 1.3, "ResNet-18", "spatial softmax,\n32 keypoints", col=col)
    box(ax, 3.1, 0.0, 2.6, 1.0, "State", "two steps", col=GREY)
    box(ax, 6.5, 0.7, 3.6, 2.0, "1D U-Net denoiser", "conditioned on the image\nfeatures and state\n263 M parameters", col=col)
    box(ax, 11.0, 0.7, 3.9, 2.0, "32 x 10 plan", "DDIM denoising from noise\nrelative poses + width\n~0.08 s per plan on the Mac",
        col=GREY)
    arrow(ax, (2.5, 2.05), (3.1, 2.05))
    arrow(ax, (5.7, 2.05), (6.5, 2.05))
    arrow(ax, (5.7, 0.5), (6.5, 1.1))
    arrow(ax, (10.1, 1.7), (11.0, 1.7))
    ax.text(0.1, 3.3, "Small, task-only model trained from ImageNet weights; colour only.", fontsize=7.5, color=INK2)
    save(fig, "arch_dp", svg=True)


# ------------------------------------------------------------------ rollout system
def system():
    fig, ax = canvas(15, 7.0, (11, 5.15))
    box(ax, 0.1, 4.0, 2.6, 2.3, "iPhone on the\nrobot's gripper", "colour 960 x 720\nLiDAR depth 256 x 192\nup to 30 frames/s",
        col=GREY)
    # Mac
    ax.add_patch(FancyBboxPatch((3.3, 0.9), 8.0, 5.8, boxstyle="round,pad=0,rounding_size=0.15", fc="#fbfaf8",
                                ec=LIGHT, lw=1.2))
    ax.text(3.5, 6.4, "Mac (Apple M5 Pro, PyTorch on the GPU)", fontsize=9, fontweight="bold", color=INK)
    box(ax, 3.6, 3.5, 4.3, 2.6, "Rollout program", "1. picture + joint readings\n2. ask for a plan\n3. real-time chunking\n"
        "4. smoothing, inverse kinematics,\n    speed and table limits", col=PI0, fill="#ffffff")
    box(ax, 8.4, 3.5, 2.6, 2.6, "Model server", "one model kept\nloaded and warm\n0.08-0.38 s\nper plan", col=PI0, fill="#ffffff")
    box(ax, 3.6, 1.1, 7.4, 1.8, "Bridge server", "20 Hz plan rows, 100 Hz servo loop, joint and speed limits (1 rad/s),\n"
        "jump and stale-plan checks, 1 s watchdog, gravity compensation", col=GREY, fill="#ffffff")
    box(ax, 12.0, 1.1, 2.9, 1.8, "YAM arm", "6 joints + gripper", col=GREY)
    box(ax, 12.0, 4.0, 2.9, 2.3, "Evaluation\nassistant", "detects success,\nfreezes the arm,\nfixed placements", col=GREY,
        dashed=True)
    arrow(ax, (2.7, 5.15), (3.6, 5.15), label="USB", loff=(0, 0.08))
    arrow(ax, (7.9, 5.2), (8.4, 5.2))
    arrow(ax, (8.4, 4.4), (7.9, 4.4))
    ax.text(8.15, 5.32, "socket", ha="center", fontsize=7, color=INK2)
    arrow(ax, (5.2, 3.5), (5.2, 2.9), label="joint plan", lpos=0.5, loff=(0.75, -0.12))
    arrow(ax, (6.6, 2.9), (6.6, 3.5), label="joint log", lpos=0.5, loff=(0.7, -0.12))
    arrow(ax, (11.0, 2.0), (12.0, 2.0), label="CAN", loff=(0, 0.08))
    arrow(ax, (13.45, 4.0), (11.0, 2.6), style="<|-", label="reads the log", lpos=0.55, loff=(0.95, 0.1), rad=-0.15)
    ax.text(0.1, 0.25, "In the simulator, MuJoCo replaces the phone and the arm; the rollout program and the bridge's "
            "control loop run unchanged.", fontsize=7.5, color=INK2)
    save(fig, "system", svg=True)


# ------------------------------------------------------------------ real-time chunking
def rtc():
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    k = np.arange(0, 41)
    old = 0.6 * np.sin(k / 9.0) + 0.02 * k  # the plan being played, made-up path
    t0, d, H, S = 8, 5, 32, 16  # plan requested after 8 rows; 5 rows played while the model thinks
    own = old + 0.5 * (1 - np.exp(-(k - t0) / 6.0)) * (k >= t0)  # where the new plan would go on its own
    w = np.clip(1 - (k - (t0 + d)) / (S - d), 0, 1)
    w[k < t0 + d] = 1
    new = w * old + (1 - w) * own
    kk = k[k <= H]
    a.plot(kk, old[k <= H], color=GREY, lw=2, label="plan being played")
    m = k >= t0
    a.plot(k[m], own[m], color=PI0, lw=1, ls=":", label="new plan, unguided")
    a.plot(k[m], new[m], color=PI0, lw=2.2, label="new plan, guided to the leftover")
    a.axvspan(t0, t0 + d, color="#f1f0ed")
    a.axvline(t0, color=INK2, lw=0.8, ls="--")
    a.text(t0 + 0.2, 1.25, "picture taken,\nplan requested", fontsize=8, color=INK2, va="top")
    a.text(t0 + d / 2, -0.45, f"inference delay\n(d = {d} rows)", fontsize=8, ha="center", color=INK2)
    a.annotate("", xy=(t0 + S, -0.1), xytext=(t0, -0.1), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8))
    a.text(t0 + S - 0.3, -0.05, "guided towards the leftover of the old plan", fontsize=8, ha="right", va="bottom", color=INK2)
    a.set_ylabel("One gripper coordinate\n(schematic)")
    a.set_yticks([])
    a.set_ylim(-0.75, 1.35)
    a.legend(loc="lower right", fontsize=8.5)
    a.set_title("Real-time chunking: the new plan starts where the old one is going")
    b.plot(k[m] - 0, w[m], color=PI0, lw=2)
    b.fill_between(k[m], 0, w[m], color="#e3eefb")
    b.set_ylim(0, 1.15)
    b.set_ylabel("Guidance\nweight")
    b.set_xlabel("Plan row (50 ms each)")
    b.text(0.3, 0.45, "weight 1 for the rows\nplayed while it thinks", fontsize=8, color=INK2)
    b.text(t0 + S + 0.3, 0.12, "new plan's row 16: free", fontsize=8, color=INK2)
    b.set_xlim(0, 40)
    fig.tight_layout()
    save(fig, "rtc", svg=True)


if __name__ == "__main__":
    setup()
    pipeline()
    arch_evo1()
    arch_pi0()
    arch_dp()
    system()
    rtc()
