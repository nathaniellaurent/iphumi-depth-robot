"""Show the loss curve of a Modal training run (infra/modal_train.py) from the logs it keeps on the volume.

Downloads /runs/<run>/logs/<stage>/train.log and metrics.jsonl from the Modal volume into outputs/logs/<run>/<stage>/,
prints a table of held-out loss and smoothed training loss by step, and saves outputs/logs/<run>/curve.png when
matplotlib is installed. It is a snapshot: run it again to refresh.

    conda activate vla
    python scripts/show_train_curve.py tape-bowl-v3-rowema_none
    python scripts/show_train_curve.py tape-bowl-v3-slow_none_finetune --stage stage2 --smooth 20

The vla env has the modal command but no matplotlib. For the picture, rerun on the copy already downloaded with an
env that has matplotlib:
    conda run -n iphumi python scripts/show_train_curve.py tape-bowl-v3-rowema_none --no-download
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STAGES = ["stage1", "stage2"]
FILES = ["metrics.jsonl", "train.log"]


def run_name(text: str) -> str:
    """Accept tape-bowl-v3_none, /runs/tape-bowl-v3_none or /vol/runs/tape-bowl-v3_none/."""
    name = text.rstrip("/")
    for prefix in ("/vol/runs/", "/runs/", "runs/"):
        name = name.removeprefix(prefix)
    return name.split("/")[0]


def modal(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)  # MODAL_PROFILE, if set, picks the Modal profile
    return subprocess.run(["modal", *args], env=env, capture_output=True, text=True, check=False)


def download(volume: str, run: str, dest: Path, stages: list[str]) -> list[str]:
    """Copy each stage's log files from the volume; returns the stages that have logs there."""
    listing = modal("volume", "ls", "--json", volume, f"/runs/{run}/logs")
    if listing.returncode != 0:
        raise SystemExit(f"Nothing at /runs/{run}/logs on volume '{volume}':\n{listing.stderr.strip()}")
    found = {Path(e["filename"]).name for e in json.loads(listing.stdout)}
    have = [s for s in stages if s in found]
    for stage in have:
        folder = dest / stage
        folder.mkdir(parents=True, exist_ok=True)  # must exist, or modal writes the file at this path
        for name in FILES:
            got = modal("volume", "get", "--force", volume, f"/runs/{run}/logs/{stage}/{name}", f"{folder}/")
            if got.returncode != 0:
                print(f"  {stage}/{name}: not on the volume yet")
    return have


def read_curve(path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Train records, eval records and start/end events. A resumed attempt replaces the steps after its checkpoint."""
    train, evals, events = [], [], []
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line cut off by a container that died mid-write
        if "event" in r:
            events.append(r)
            if r["event"] == "start":
                train = [t for t in train if t["step"] <= r["resume_from"]]
                evals = [e for e in evals if e["step"] <= r["resume_from"]]
        elif r.get("kind") == "train" and "loss" in r:
            train.append(r)
        elif r.get("kind") == "eval":
            evals.append(r)
    return train, evals, events


def smoothed(train: list[dict], upto: int, window: int) -> float | None:
    losses = [t["loss"] for t in train if t["step"] <= upto][-window:]
    return sum(losses) / len(losses) if losses else None


def fmt(x: float | None, spec: str) -> str:
    return "-" if x is None else format(x, spec)


def print_table(stage: str, train: list[dict], evals: list[dict], events: list[dict], window: int, rows: int) -> None:
    print(f"\n== {stage} ==")
    for e in events:
        when = e.get("time")
        stamp = "" if when is None else datetime.fromtimestamp(when).strftime("%Y-%m-%d %H:%M")
        if e["event"] == "start":
            print(f"  {stamp}  start at step {e['resume_from']} (of {e.get('steps')})")
        else:
            print(f"  {stamp}  end: {e.get('status')}, last checkpoint step {e.get('last_checkpoint')}")
    if not train and not evals:
        print("  no loss lines yet")
        return
    if evals:
        steps = [e["step"] for e in evals]
    else:
        every = max(1, len(train) // rows)
        steps = [t["step"] for t in train[every - 1 :: every]]
        if train and steps[-1:] != [train[-1]["step"]]:
            steps.append(train[-1]["step"])
    eval_at = {e["step"]: e["eval_loss"] for e in evals}
    lr_at = {t["step"]: t.get("lr") for t in train}
    print(f"  {'step':>8}  {'eval loss':>10}  {'train loss (avg of last ' + str(window) + ')':>28}  {'lr':>9}")
    for s in steps:
        lrs = [lr for st, lr in lr_at.items() if st <= s and lr is not None]
        print(
            f"  {s:>8}  {fmt(eval_at.get(s), '.4f'):>10}  {fmt(smoothed(train, s, window), '.4f'):>28}"
            f"  {fmt(lrs[-1] if lrs else None, '.1e'):>9}"
        )
    if train:
        last = train[-1]
        approx = "" if last.get("step_exact", True) else " (step rounded, as printed)"
        print(f"  latest train line: step {last['step']}{approx}, loss {last['loss']:.4f}")


def plot(run: str, curves: dict, window: int, out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"\nmatplotlib is not installed in this env, so no picture. For one: "
              f"conda run -n iphumi python scripts/show_train_curve.py {run} --no-download")
        return
    blue, orange, ink, muted = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, len(curves), figsize=(6.5 * len(curves), 4.2), squeeze=False)
    for ax, (stage, (train, evals)) in zip(axes[0], curves.items()):
        if train:
            steps = [t["step"] for t in train]
            losses = [t["loss"] for t in train]
            avg = [sum(losses[max(0, i - window + 1) : i + 1]) / len(losses[max(0, i - window + 1) : i + 1])
                   for i in range(len(losses))]
            ax.plot(steps, losses, color=blue, alpha=0.25, linewidth=1)
            ax.plot(steps, avg, color=blue, linewidth=2, label=f"train loss (avg of last {window})")
        if evals:
            ax.plot([e["step"] for e in evals], [e["eval_loss"] for e in evals], color=orange, linewidth=2,
                    marker="o", markersize=4, label="held-out loss")
        ax.set_yscale("log")
        ax.set_title(f"{run} {stage}", color=ink, fontsize=11)
        ax.set_xlabel("step", color=muted)
        ax.set_ylabel("loss (log scale)", color=muted)
        ax.grid(True, which="major", color="#e6e5e1", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=muted)
        if train or evals:
            ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"\nplot: {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="run folder on the volume, e.g. tape-bowl-v3-rowema_none")
    p.add_argument("--stage", choices=STAGES, help="only this stage (default: every stage that has logs)")
    p.add_argument("--smooth", type=int, default=10, help="train-loss lines averaged per table row and in the plot")
    p.add_argument("--rows", type=int, default=25, help="table rows when the run has no held-out loss")
    p.add_argument("--no-download", action="store_true", help="use the copy already in outputs/logs/<run>/")
    p.add_argument("--volume", default="iphumi")
    p.add_argument("--dest", type=Path, help="download folder (default outputs/logs/<run>)")
    a = p.parse_args()

    run = run_name(a.run)
    dest = a.dest or REPO / "outputs/logs" / run
    stages = [a.stage] if a.stage else STAGES
    if not a.no_download:
        print(f"Downloading the logs of {run} from volume '{a.volume}' into {dest}/ ...")
        stages = download(a.volume, run, dest, stages)
    stages = [s for s in stages if (dest / s / "metrics.jsonl").is_file()]
    if not stages:
        raise SystemExit(f"No metrics.jsonl under {dest}/ (runs started before the logs were kept have none).")

    curves = {}
    for stage in stages:
        train, evals, events = read_curve(dest / stage / "metrics.jsonl")
        print_table(stage, train, evals, events, a.smooth, a.rows)
        curves[stage] = (train, evals)
        print(f"  full log: {dest / stage / 'train.log'}")
    print(f"\nTrackio dashboard of a stage: modal volume get iphumi /runs/{run}/logs/<stage>/trackio <empty folder>/, "
          f"then TRACKIO_DIR=<the folder holding iphumi.db> trackio show --project iphumi")
    plot(run, curves, a.smooth, dest / "curve.png")


if __name__ == "__main__":
    main()
