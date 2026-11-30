# M5 Pro roofline: measured, with the Neural Accelerators

This measures the two inputs a roofline needs on this Mac's GPU: memory bandwidth and peak FLOP/s.
It uses hand-written Metal kernels, then checks what PyTorch MPS and MLX actually achieve on
Evo-1's layer shapes. The numbers replace spec-sheet guesses in the Evo-1 latency model.

## Run

```bash
swiftc -O tools/roofline/roofline.swift -o /tmp/roofline && /tmp/roofline all
.venv-lerobot/bin/python tools/roofline/framework_sweep.py torch
<venv with mlx + matplotlib>/bin/python tools/roofline/framework_sweep.py mlx
<venv with mlx + matplotlib>/bin/python tools/roofline/plot_roofline.py
```

`roofline` takes one mode argument: `check | bw | peak | launch | mps | sweep | sustain | all`.
Each mode writes `results/<mode>.json`, and each JSON file records the power state at the time
of the run.

Run on AC power with Low Power Mode off. Never run this while the arm bridge is live: it loads
the GPU at 100%.

| File | What it is |
|---|---|
| `kernels.metal` | Kernels for bandwidth, scalar FMA, `simdgroup_matrix`, and Metal 4 `matmul2d` tensor ops. Compiled at runtime, so Xcode isn't needed |
| `roofline.swift` | Driver. Times with GPU timestamps and checks GEMM correctness against the CPU first |
| `framework_sweep.py` | The same linear-layer sweep, run through PyTorch MPS and MLX |
| `plot_roofline.py` | Draws `results/roofline.png` |
| `results/battery_lowpower/` | First run, on battery with Low Power Mode on. Kept for comparison |

## Results (2026-11-23, AC power, power mode automatic)

All runs use the M5 Pro with the 20-core GPU, macOS 27.0.1, PyTorch 2.15, and MLX 0.32.4.

### 1. Memory bandwidth

| Working set | Read (GB/s) | Copy (GB/s) |
|---|---|---|
| 8–16 MB (fits in the System Level Cache) | ~460–500 | ~515 |
| ≥ 64 MB (DRAM) | **288** | 266 |

The DRAM read figure is 94% of the 307 GB/s spec. Battery power doesn't change it.

### 2. Compute ceilings (operands on-chip, no DRAM traffic)

| Path | FP16 TFLOPS | Notes |
|---|---|---|
| Shader-core scalar FMA | 13.9 | FP32 reaches 7.4–7.8 |
| `simdgroup_matrix` 8×8, the pre-M5 matrix path | 8.1 | A naive version reports 64 TFLOPS because the compiler hoists the loop-invariant A·B. `sgmm2_*` prevents that |
| **Neural Accelerators** (`matmul2d`) | **33.0** | BF16: 33.0. INT8: **65.7 TOPS**. Same ceiling for every tile shape tested |
| Neural Accelerators, sustained for 10 s | **31.4** | No throttling on AC. On battery with Low Power Mode, it fell to 23.6 within 0.5 s |
| Best real GEMM: hand-written `matmul2d` | 32.4 | Qwen MLP up-projection at T=4096 |
| Best real GEMM: `MPSMatrixMultiplication` | 32.4 | 2048×896×4864 |
| Best real GEMM: PyTorch MPS / MLX | 30.0 / 29.5 | Qwen up-projection at T≈1024 |

### 3. Ridge points

Each ridge point is in FLOP per DRAM byte. For FP16 weights, that number also equals the token
count T at the knee.

| Ceiling | Ridge |
|---|---|
| Neural Accelerators, burst (33.0 TFLOPS) | **≈114** |
| Neural Accelerators, sustained (31.4 TFLOPS) | ≈108 |
| Shader cores only, which is what an M4-class GPU has | ≈48 |
| INT8 weights and activations (65.7 TOPS) | 227 OP/byte. Intensity is 2T, so the knee is again at T ≈ 114 |

The measured curve has the shape the roofline model predicts. The hand-written kernel runs Qwen's
896×4864 projection in **31–32 µs at every T from 1 to 64**: one full weight read at 280–295 GB/s.
It bends between T=64 and T=128 and levels off at about 31 TFLOPS.

### 4. Launch and sync costs

| Cost | µs |
|---|---|
| GPU side, back-to-back dispatches in one encoder | 0.65 per kernel |
| Framework CPU dispatch per eager op: PyTorch / MLX | 2.7 / 1.9 |
| Round trip for one op plus a sync (`synchronize()`, `.item()`, `mx.eval`) | **~135–145** |

### 5. Linear-layer sweep

Times in µs, FP16, with weights cold in DRAM.

| Shape | T | Hand `matmul2d` | MLX | PyTorch MPS | Ideal at 288 GB/s |
|---|---|---|---|---|---|
| Qwen up-proj 896×4864 | 50 | **32** | 51 | 48 | 30 |
| Qwen down-proj 4864×896 | 50 | 86 | **42** | 71 | 30 |
| Qwen attn q/o 896×896 | 50 | – | **12** | 18 | 6 |
| Qwen up-proj 896×4864 | 512 | 146 | 151 | 152 | 136 (compute-bound) |

How to read this:

- **Large T.** Every implementation reaches the compute roof, so the choice of framework barely
  matters there.
- **Small T, which is the action head's regime.** In the 16–64-token range, the frameworks get
  only 130–220 GB/s, against 288 GB/s achievable. That's a kernel-selection gap, not a hardware
  limit.
- **Qwen down-projection.** N=896 produces only 14 output tiles for 20 cores, so it needs split-K.
  MLX does split-K here; the naive hand kernel and PyTorch don't.
