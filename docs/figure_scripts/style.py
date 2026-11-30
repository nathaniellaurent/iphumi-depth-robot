"""Shared look for every figure: one palette, white surface, light grid, no chart junk."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ASSETS = Path(__file__).resolve().parents[1] / "figures"
REPO = Path(__file__).resolve().parents[2] / "training"  # its outputs/ hold the results the figures read
EVAL = REPO / "outputs" / "eval"

# One colour per model family, in fixed order; grey for references and "other".
PI0 = "#2a78d6"
EVO1 = "#eb6834"
DP = "#1baf7a"
GREY = "#8a8985"
LIGHT = "#d9d8d4"
INK = "#0b0b0b"
INK2 = "#52514e"
SURFACE = "#ffffff"
FAMILY = {"pi0": PI0, "Evo-1": EVO1, "Diffusion Policy": DP}

# Diagram fills: a pale tint of each family colour.
TINT = {PI0: "#e3eefb", EVO1: "#fde8df", DP: "#dcf3ea", GREY: "#efeeeb"}


def setup():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.labelcolor": INK2,
        "axes.edgecolor": LIGHT,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#ecebe8",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "text.color": INK,
        "svg.fonttype": "none",
    })


def save(fig, name, svg=False):
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.12)
    if svg:
        fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", name)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)
