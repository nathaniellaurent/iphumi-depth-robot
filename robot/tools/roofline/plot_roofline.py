"""Plot the measured roofline from tools/roofline/results/*.json -> results/roofline.png."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent / "results"
peak = json.loads((R / "peak.json").read_text())["peaks_TFLOPS"]
bw = json.loads((R / "bw.json").read_text())["bandwidth"]
sweep = json.loads((R / "sweep.json").read_text())["sweep"]
sustain = json.loads((R / "sustain.json").read_text())["sustain_TFLOPS"]
torch_r = json.loads((R / "framework_torch.json").read_text())["float16"]
mlx_r = json.loads((R / "framework_mlx.json").read_text())["float16"]

dram = max(r["read_GBps"] for r in bw if r["MB"] >= 256)  # GB/s
na_burst = max(v for k, v in peak.items() if k.startswith("na_reg_f16"))
na_sust = sorted(sustain[2:])[len(sustain[2:]) // 2]
alu16 = peak["alu_f16"]
sg = max(peak["sgmm2_f16_f32acc"], peak["sgmm2_f16_f16acc"])

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"

fig, ax = plt.subplots(figsize=(10, 6.4), dpi=160, facecolor=SURF)
ax.set_facecolor(SURF)
ax.set_xscale("log"); ax.set_yscale("log")
x = [0.5, 8000]

def roof(ceiling, label, style, below=False):
    ridge = ceiling * 1e12 / (dram * 1e9)
    ax.plot([x[0], ridge, x[1]], [x[0] * dram / 1e3, ceiling, ceiling], color=INK2, lw=1.2, ls=style, zorder=1)
    ax.text(750, ceiling * (0.93 if below else 1.06), f"{label}\n{ceiling:.1f} TFLOPS, ridge {ridge:.0f} FLOP/B",
            ha="left", va="top" if below else "bottom", fontsize=8, color=INK2, linespacing=1.2)

roof(na_burst, "Neural Accel. FP16 burst", "-")
roof(na_sust, "Neural Accel. FP16 sustained", "--", below=True)
roof(alu16, "Shader-core FP16 FMA (pre-M5 path)", ":", below=True)
ax.text(1.6, 1.6 * dram / 1e3 * 1.5, f"DRAM roof {dram:.0f} GB/s", fontsize=8, color=INK2, ha="right", va="bottom")

def series(rows, key_us, color, label, shape="qwen_mlp_up"):
    pts = sorted((r["intensity"], r["TFLOPS"]) for r in rows if r["shape"].startswith(shape))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=2, marker="o", ms=4.5,
            markeredgecolor=SURF, markeredgewidth=1, label=label, zorder=3)

series(sweep, "us", S1, "Hand matmul2d kernel (this repo)")
series(mlx_r, "stream_us", S3, "MLX 0.32 (fp16)")
series(torch_r, "stream_us", S2, "PyTorch 2.15 MPS (fp16)")

for T, txt in [(50, "Evo-1 action head\n50 tokens"), (550, "Evo-1 LM prefill\n~550 tokens")]:
    ax.axvline(T * 896 * 4864 / (896 * 4864 + T * (896 + 4864)), color=GRID, lw=6, zorder=0)
    ax.text(T * 0.93, 0.13, txt, fontsize=8, color=INK2, ha="right", va="bottom")

ax.set_xlim(*x); ax.set_ylim(0.1, 60)
ax.set_xlabel("Arithmetic intensity (FLOP per DRAM byte)  ≈ tokens T for an FP16 linear layer", color=INK)
ax.set_ylabel("Achieved TFLOPS", color=INK)
ax.set_title("M5 Pro (20-core GPU) roofline — Qwen MLP up-proj 896×4864, weights cold in DRAM",
             color=INK, fontsize=11, loc="left")
ax.grid(True, which="major", color=GRID, lw=0.6); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_color(GRID)
ax.tick_params(colors=INK2)
ax.legend(loc="upper left", frameon=False, fontsize=9)
power = json.loads((R / "peak.json").read_text()).get("power", "")
src = "AC power" if "AC Power" in power else "battery"
fig.text(0.01, 0.005, f"Measured on {src} ({' '.join(power.split('|')[-1].split())}). Frameworks: MLX and PyTorch MPS, fp16.", fontsize=7.5, color=INK2)
fig.tight_layout()
fig.savefig(R / "roofline.png", facecolor=SURF)
print("wrote", R / "roofline.png", dram, na_burst, na_sust, alu16, sg)
