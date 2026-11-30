"""Linear-layer token sweep through real frameworks (PyTorch MPS, MLX).

    .venv-lerobot/bin/python tools/roofline/framework_sweep.py torch
    <venv with mlx>/bin/python tools/roofline/framework_sweep.py mlx

Same shapes as roofline.swift's sweep: Y[T,N] = X[T,K] W[K,N] in FP16/BF16, with
8 rotating weight copies so W comes from DRAM, not the System Level Cache.
Two timings per point:
  stream_us  ops queued back to back, one sync at the end (steady-state GPU time
             plus whatever per-op CPU dispatch cost the framework cannot hide)
  sync_us    one op then a sync (what a lone kernel costs end to end)
"""

import json
import sys
import time
from pathlib import Path

SHAPES = [("qwen_mlp_up", 896, 4864), ("qwen_mlp_down", 4864, 896), ("qwen_attn_qo", 896, 896),
          ("vit_mlp_up", 1024, 4096), ("square_4096", 4096, 4096)]
TS = [1, 4, 16, 32, 50, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096]
COPIES = 8


def bench_torch(dtype_name):
    import torch
    import torch.nn.functional as F
    dt = getattr(torch, dtype_name)
    dev = torch.device("mps")
    sync = torch.mps.synchronize
    rows = []
    for name, K, N in SHAPES:
        Ws = [torch.randn(N, K, device=dev, dtype=dt) * 0.02 for _ in range(COPIES)]  # nn.Linear layout
        for T in TS:
            x = torch.randn(T, K, device=dev, dtype=dt)
            for w in Ws:
                F.linear(x, w)
            sync()
            reps = 64 if T <= 512 else 16
            best = 1e9
            for _ in range(5):
                t0 = time.perf_counter()
                for i in range(reps):
                    F.linear(x, Ws[i % COPIES])
                sync()
                best = min(best, (time.perf_counter() - t0) / reps)
            single = []
            for i in range(30):
                t0 = time.perf_counter()
                F.linear(x, Ws[i % COPIES])
                sync()
                single.append(time.perf_counter() - t0)
            single.sort()
            rows.append(record(name, K, N, T, best, single[len(single) // 2]))
    return rows


def bench_mlx(dtype_name):
    import mlx.core as mx
    dt = getattr(mx, dtype_name)
    rows = []
    for name, K, N in SHAPES:
        Ws = [(mx.random.normal((N, K)) * 0.02).astype(dt) for _ in range(COPIES)]
        mx.eval(Ws)
        for T in TS:
            x = mx.random.normal((T, K)).astype(dt)
            mx.eval(x)
            mx.eval([x @ w.T for w in Ws])
            reps = 64 if T <= 512 else 16
            best = 1e9
            for _ in range(5):
                t0 = time.perf_counter()
                outs = [x @ Ws[i % COPIES].T for i in range(reps)]
                mx.eval(outs)
                best = min(best, (time.perf_counter() - t0) / reps)
                del outs
            single = []
            for i in range(30):
                t0 = time.perf_counter()
                mx.eval(x @ Ws[i % COPIES].T)
                single.append(time.perf_counter() - t0)
            single.sort()
            rows.append(record(name, K, N, T, best, single[len(single) // 2]))
    return rows


def record(name, K, N, T, stream_s, sync_s):
    flops = 2.0 * T * K * N
    nbytes = 2.0 * (T * K + K * N + T * N)
    r = {"shape": name, "K": K, "N": N, "T": T, "stream_us": stream_s * 1e6, "sync_us": sync_s * 1e6,
         "TFLOPS": flops / stream_s / 1e12, "GBps": nbytes / stream_s / 1e9, "intensity": flops / nbytes}
    print(f"  {name:14s} T={T:5d}  stream {r['stream_us']:8.1f} us  {r['TFLOPS']:6.2f} TFLOPS  "
          f"{r['GBps']:6.1f} GB/s   sync {r['sync_us']:7.1f} us   I={r['intensity']:6.1f}", flush=True)
    return r


if __name__ == "__main__":
    fw = sys.argv[1]
    out = {}
    for dtype_name in ["float16", "bfloat16"]:
        print(f"\n== {fw} {dtype_name} ==", flush=True)
        out[dtype_name] = bench_torch(dtype_name) if fw == "torch" else bench_mlx(dtype_name)
    if fw == "torch":
        import torch
        out["version"] = torch.__version__
    else:
        import mlx.core as mx
        out["version"] = mx.__version__
    res = Path(__file__).resolve().parent / "results"
    res.mkdir(exist_ok=True)
    (res / f"framework_{fw}.json").write_text(json.dumps(out, indent=1))
