"""Timing runs of the diffusion policy (dp_iphumi) on Modal: one on an H100, one on an L4. Not a real training run.

Reads the dataset already on the "iphumi" volume (/data/lerobot/tape-bowl-v3), mounted READ-ONLY, and writes
nothing to the volume. The checkpoint saved at the end (to test save/load on CUDA) stays inside the container.

Every launch first prints its worst case cost (timeout in hours x hourly rate) and adds it to a running total
in outputs/logs/dp_modal_cost_ledger.json; a launch that would take the total above MAX_TOTAL_USD is refused.

Run, from the worktree root:
    modal run infra/modal_dp_test.py --gpu h100
    modal run infra/modal_dp_test.py --gpu l4
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO.parent / "training"  # the shared package (iphumi_vla) and its pyproject
REMOTE = "/root/dp"
VOL = "/vol"
DATASET = f"{VOL}/data/lerobot/tape-bowl-v3"
STATS = "outputs/dp_stats/tape-bowl-v3_h32_obs2.json"
LEDGER = REPO / "outputs/logs/dp_modal_cost_ledger.json"
MAX_TOTAL_USD = 2.0
TIMEOUT_S = 8 * 60
CPU_CORES = 8
MEMORY_MIB = 32768

# $/hour for the GPU + 8 CPU cores + 32 GiB. H100: the figure in infra/modal_train.py. L4: modal.com/pricing
# (read 2026-11-26): L4 $0.000222/s + CPU $0.0000131/core/s x 8 + memory $0.00000222/GiB/s x 32.
USD_PER_HOUR = {
    "h100": 4.58,
    "l4": round((0.000222 + 8 * 0.0000131 + 32 * 0.00000222) * 3600, 4),
}
MODAL_GPU = {"h100": "H100", "l4": "L4"}

image = (
    # the first three layers are the same as infra/modal_train.py's, so Modal reuses its cached build
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .pip_install_from_pyproject(str(TRAINING / "pyproject.toml"))
    .pip_install("diffusers>=0.38.0,<0.40.0")  # lerobot's version range for its diffusion policy
    .add_local_file(str(TRAINING / "src/iphumi_vla/__init__.py"), f"{REMOTE}/src/iphumi_vla/__init__.py", copy=True)
    .add_local_file(str(TRAINING / "src/iphumi_vla/geometry.py"), f"{REMOTE}/src/iphumi_vla/geometry.py", copy=True)
    .add_local_dir(str(REPO / "src/lerobot_policy_dp_iphumi"), f"{REMOTE}/src/lerobot_policy_dp_iphumi",
                   copy=True, ignore=["**/__pycache__"])
    .add_local_file(str(REPO / "scripts/dp_train.py"), f"{REMOTE}/scripts/dp_train.py", copy=True)
    .add_local_file(str(REPO / "scripts/dp_compute_stats.py"), f"{REMOTE}/scripts/dp_compute_stats.py", copy=True)
    .add_local_file(str(REPO / "scripts/dp_check_scheduler.py"), f"{REMOTE}/scripts/dp_check_scheduler.py", copy=True)
    .add_local_file(str(REPO / STATS), f"{REMOTE}/{STATS}", copy=True)
    .env({"PYTHONPATH": f"{REMOTE}/src"})
)

app = modal.App("iphumi-dp-sanity")
vol = modal.Volume.from_name("iphumi")


def run_timing(gpu: str, steps: int, batch_size: int) -> None:
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
    workers = max(1, min(15, (os.cpu_count() or 2) - 1))
    print(f"[modal] {gpu}: os.cpu_count() = {os.cpu_count()}, data loader workers = {workers}", flush=True)
    if gpu == "h100":
        subprocess.run(["python", "scripts/dp_check_scheduler.py"], cwd=REMOTE, check=False)
    t0 = time.time()
    subprocess.run(
        ["python", "scripts/dp_train.py", "--root", DATASET, "--stats", STATS, "--out", "/tmp/dp_run",
         "--device", "cuda", "--batch-size", str(batch_size), "--steps", str(steps), "--timing-warmup", "10",
         "--schedule-steps", "60000", "--loader-only-batches", "10", "--num-workers", str(workers),
         "--log-freq", "10", "--max-seconds", str(TIMEOUT_S - 150)],
        cwd=REMOTE, check=False,
    )
    print(f"[modal] dp_train.py took {time.time() - t0:.0f} s", flush=True)


common = dict(image=image, cpu=CPU_CORES, memory=MEMORY_MIB, volumes={VOL: vol.read_only()}, timeout=TIMEOUT_S,
              retries=0)


@app.function(gpu=MODAL_GPU["h100"], **common)
def timing_h100(steps: int, batch_size: int) -> None:
    run_timing("h100", steps, batch_size)


@app.function(gpu=MODAL_GPU["l4"], **common)
def timing_l4(steps: int, batch_size: int) -> None:
    run_timing("l4", steps, batch_size)


@app.local_entrypoint()
def main(gpu: str, steps: int = 210, batch_size: int = 64) -> None:
    if gpu not in USD_PER_HOUR:
        raise SystemExit(f"--gpu must be one of {list(USD_PER_HOUR)}")
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {"launches": []}
    total = sum(x["worst_case_usd"] for x in ledger["launches"])
    worst = TIMEOUT_S / 3600 * USD_PER_HOUR[gpu]
    print(f"[cost] this launch: {MODAL_GPU[gpu]}, timeout {TIMEOUT_S / 3600:.4f} h x ${USD_PER_HOUR[gpu]}/h "
          f"= ${worst:.4f} worst case")
    print(f"[cost] running total of worst cases: ${total:.4f} before, ${total + worst:.4f} after (limit ${MAX_TOTAL_USD})")
    if total + worst > MAX_TOTAL_USD:
        raise SystemExit("[cost] NOT LAUNCHING: the worst case total would go above the limit")
    ledger["launches"].append({"gpu": MODAL_GPU[gpu], "timeout_s": TIMEOUT_S, "usd_per_hour": USD_PER_HOUR[gpu],
                               "worst_case_usd": round(worst, 4), "launched_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, indent=1))
    t0 = time.time()
    fn = {"h100": timing_h100, "l4": timing_l4}[gpu]
    try:
        fn.remote(steps, batch_size)
    finally:
        print(f"[cost] call returned after {time.time() - t0:.0f} s of wall time (includes container start)")
