"""Full training run of the diffusion policy (dp_iphumi) on a Modal H100, in two legs that share one run folder.

  leg "measure"  a short first leg: trains a few minutes, then stops cleanly and saves a checkpoint. It measures
                 start-up, step time, held-out evaluation and checkpoint writes on the volume, and proves resume.
  leg "main"     resumes from that checkpoint and trains to the end (60,000 steps).

Budget: CAP_USD for both legs together. Every leg's hard timeout is part of it: before a launch the worst case
(timeout in hours x USD_PER_HOUR) is added to outputs/logs/dp_train_cost_ledger.json, and a launch that would take
the total above CAP_USD is refused. Retries are off, so a preemption cannot bill a second attempt. Inside the leg,
training stops at (start + timeout - MARGIN_S) and saves a final checkpoint before the timeout can hit.

Reads the dataset at /vol/data/lerobot/tape-bowl-v3 (never written). Writes only to /vol/runs/dp_tape-bowl-v3_<tag>/:
    log.jsonl                                        training log (loss, lr, held-out loss, checkpoints)
    checkpoints/last.json                            which state slot holds the newest training state
    checkpoints/state_a|state_b/training_state.pt    live weights, optimizer, lr schedule, EMA (for resuming)
    checkpoints/<step>/pretrained_model/             averaged (EMA) weights + processors, every 10,000 steps and at the end

Run, from diffusion_policy/ (--detach: keeps running if this Mac disconnects):
    modal run --detach infra/modal_dp_train.py --leg measure --tag run1
    modal run --detach infra/modal_dp_train.py --leg main --tag run1
Download the final averaged weights (the local folder must exist first, or every file lands on one path):
    mkdir -p outputs/dp_run1/060000
    modal volume get iphumi /runs/dp_tape-bowl-v3_run1/checkpoints/060000/pretrained_model outputs/dp_run1/060000/
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO.parent / "training"  # the shared package (iphumi_vla) and its pyproject
REMOTE = "/root/dp"
VOL = "/vol"
DATASET = f"{VOL}/data/lerobot/tape-bowl-v3"
STATS = "outputs/dp_stats/tape-bowl-v3_h32_obs2.json"
LEDGER = REPO / "outputs/logs/dp_train_cost_ledger.json"

USD_PER_HOUR = 4.58  # H100 + 8 CPU cores + 32 GiB, the figure in infra/modal_train.py (= modal billing rates)
STEPS = 60_000
# Estimate (seconds of H100 time), see the report for where each number comes from:
ESTIMATE_S = {
    "training steps: 60,000 x (0.0583 s measured + 0.0015 s EMA)": 60_000 * (0.0583 + 0.0015),
    "start-up, 2 legs x 80 s": 2 * 80,
    "held-out loss: 25 evaluations x 3 s + 2 x 20 s first load": 25 * 3 + 2 * 20,
    "checkpoints: 12 x 4.2 GB + 6 x 1.05 GB + leg-1 stop save, at 150 MB/s": (12 * 4.2 + 6 * 1.05 + 5.25) * 1000 / 150,
}
ESTIMATE_USD = sum(ESTIMATE_S.values()) / 3600 * USD_PER_HOUR
CAP_USD = round(1.5 * ESTIMATE_USD, 2)
LEG_TIMEOUT_S = {"measure": 540}
LEG_TIMEOUT_S["main"] = int(CAP_USD / USD_PER_HOUR * 3600) - LEG_TIMEOUT_S["measure"]
MARGIN_S = {"measure": 180, "main": 300}  # stop training this long before the timeout, to save cleanly

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .pip_install_from_pyproject(str(TRAINING / "pyproject.toml"))
    .pip_install("diffusers>=0.38.0,<0.40.0")
    .add_local_file(str(TRAINING / "src/iphumi_vla/__init__.py"), f"{REMOTE}/src/iphumi_vla/__init__.py", copy=True)
    .add_local_file(str(TRAINING / "src/iphumi_vla/geometry.py"), f"{REMOTE}/src/iphumi_vla/geometry.py", copy=True)
    .add_local_dir(str(REPO / "src/lerobot_policy_dp_iphumi"), f"{REMOTE}/src/lerobot_policy_dp_iphumi",
                   copy=True, ignore=["**/__pycache__"])
    .add_local_file(str(REPO / "scripts/dp_train.py"), f"{REMOTE}/scripts/dp_train.py", copy=True)
    .add_local_file(str(REPO / "scripts/dp_train_full.py"), f"{REMOTE}/scripts/dp_train_full.py", copy=True)
    .add_local_file(str(REPO / "scripts/dp_compute_stats.py"), f"{REMOTE}/scripts/dp_compute_stats.py", copy=True)
    .add_local_file(str(REPO / STATS), f"{REMOTE}/{STATS}", copy=True)
    .env({"PYTHONPATH": f"{REMOTE}/src:{REMOTE}/scripts"})
)

app = modal.App("iphumi-dp-train")
vol = modal.Volume.from_name("iphumi")


def run_leg(leg: str, tag: str) -> None:
    start = time.time()
    from dp_train_full import Run, parser

    workers = max(1, min(15, (os.cpu_count() or 2) - 1))
    run_dir = f"{VOL}/runs/dp_tape-bowl-v3_{tag}"
    deadline = start + LEG_TIMEOUT_S[leg] - MARGIN_S[leg]
    print(f"[modal] leg {leg}: timeout {LEG_TIMEOUT_S[leg]} s, training stops by {MARGIN_S[leg]} s before it; "
          f"{workers} data loader workers; run folder {run_dir}", flush=True)
    args = parser().parse_args([
        "--root", DATASET, "--stats", f"{REMOTE}/{STATS}", "--run-dir", run_dir, "--device", "cuda",
        "--steps", str(STEPS), "--batch-size", "64", "--num-workers", str(workers), "--save-freq", "5000",
        "--keep-freq", "10000", "--eval-freq", "2500", "--log-freq", "100", "--deadline", str(deadline),
    ])
    status = Run(args, on_save=vol.commit).train()
    vol.commit()
    print(f"[modal] leg {leg} ended: {status}, {time.time() - start:.0f} s in the function", flush=True)


common = dict(image=image, gpu="H100", cpu=8, memory=32768, volumes={VOL: vol}, retries=0)


@app.function(timeout=LEG_TIMEOUT_S["measure"], **common)
def leg_measure(tag: str) -> None:
    run_leg("measure", tag)


@app.function(timeout=LEG_TIMEOUT_S["main"], **common)
def leg_main(tag: str) -> None:
    run_leg("main", tag)


@app.local_entrypoint()
def main(leg: str, tag: str = "run1") -> None:
    if leg not in LEG_TIMEOUT_S:
        raise SystemExit(f"--leg must be one of {list(LEG_TIMEOUT_S)}")
    print("[cost] estimate for the whole run (H100 seconds):")
    for what, s in ESTIMATE_S.items():
        print(f"[cost]   {s:7.0f} s  {what}")
    total_s = sum(ESTIMATE_S.values())
    print(f"[cost]   {total_s:7.0f} s = {total_s / 3600:.3f} h x ${USD_PER_HOUR}/h = ${ESTIMATE_USD:.2f}; "
          f"cap 1.5 x = ${CAP_USD:.2f}")
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {"cap_usd": CAP_USD, "launches": []}
    total = sum(x["worst_case_usd"] for x in ledger["launches"])
    worst = LEG_TIMEOUT_S[leg] / 3600 * USD_PER_HOUR
    print(f"[cost] this launch: leg {leg}, timeout {LEG_TIMEOUT_S[leg]} s = {LEG_TIMEOUT_S[leg] / 3600:.4f} h "
          f"x ${USD_PER_HOUR}/h = ${worst:.2f} worst case")
    print(f"[cost] running total of worst cases: ${total:.2f} before, ${total + worst:.2f} after (cap ${CAP_USD:.2f})")
    if total + worst > CAP_USD + 1e-6:
        raise SystemExit("[cost] NOT LAUNCHING: the worst case total would go above the cap")
    ledger["launches"].append({"leg": leg, "tag": tag, "timeout_s": LEG_TIMEOUT_S[leg], "usd_per_hour": USD_PER_HOUR,
                               "worst_case_usd": round(worst, 4), "launched_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, indent=1))
    fn = {"measure": leg_measure, "main": leg_main}[leg]
    call = fn.spawn(tag)  # spawned: keeps running if this machine disconnects (with --detach)
    print(f"[modal] function call {call.object_id}", flush=True)
    call.get()
