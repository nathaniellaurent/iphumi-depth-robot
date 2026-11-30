"""Run scripts/04_train.sh (stage 1, then stage 2) on a Modal H100.

One-time setup, from the repo root with the vla env active:
    pip install modal && modal setup
    modal volume create iphumi
    modal volume put iphumi data/lerobot/test-task-1 /data/lerobot/test-task-1

Run (--detach: keeps training if your laptop sleeps or the terminal closes):
    modal run --detach infra/modal_train.py --repo-id local/iphumi-test-task-1 --dataset test-task-1

Options for both stages: --ema-type warmup (also keep an average of the weights; warmup | constant | power),
--action-scaling per_row_q01_q99 (pooled_minmax | per_row_q01_q99) and --state-scaling q01_q99 (min_max | q01_q99).
--motion-noise (Evo-1 and pi0) turns on the training-only motion noise on the state (MOTION_NOISE=true in
scripts/04_train.sh). Leave them out for the old behaviour.

Download the final checkpoint:
    modal volume get iphumi /runs/test-task-1_none/stage2/checkpoints/last/pretrained_model outputs/test-task-1_none_stage2
With --ema-type, also download .../checkpoints/last/pretrained_model_ema and keep it next to pretrained_model:
05_eval_open_loop.py and 06_deploy_client.py, given the pretrained_model path, then load the averaged weights.

Fine-tune a finished run on another dataset: --init-from <checkpoint folder on the volume> skips stage 1 and runs
--stage2-steps stage-2 steps from those weights, with a new optimizer and learning-rate schedule (warm-up, then
cosine decay over those steps). It writes to /vol/runs/<dataset>_<depth_mode>_finetune/. The checkpoint's config
comes along; the normalization, per-row action scaling and state scaling are rebuilt from the dataset's
meta/stats.json, so give the new dataset a copy of the original dataset's stats.json to keep the checkpoint's scaling.
    modal run --detach infra/modal_train.py --repo-id local/iphumi-tape-bowl-v3-slow --dataset tape-bowl-v3-slow \
        --init-from /vol/runs/tape-bowl-v3-rowema_none/stage2/checkpoints/030000/pretrained_model_ema --stage2-steps 8000 ...

pi0 instead of Evo-1 (--policy pi0_iphumi): one stage of --steps steps, every weight trained from the pi0 base
(lerobot/pi0_base), settings in scripts/04_train.sh; --batch-size, --save-freq, --eval-split, --max-cost and
--init-from (a pi0_iphumi checkpoint) work as above, the stage and Evo-1 options do not apply. It writes to
/vol/runs/<dataset>_pi0/train/ and runs on an H100 with 64 GiB of memory (loading the 14 GB base needs more than 32).
--depth-mode pointmap adds the depth the way Evo-1 uses it; that run writes to /vol/runs/<dataset>_pi0_pointmap/train/.
Its text tokenizer (google/paligemma-3b-pt-224) is gated: the Hugging Face account of the token in the Modal secret
`huggingface` must have accepted its licence.
    modal run --detach infra/modal_train.py --policy pi0_iphumi --repo-id local/iphumi-tape-bowl-v3-slow033-every10 \
        --dataset tape-bowl-v3-slow033-every10 --steps 30000 --batch-size 32 --eval-split 0.18 --eval-steps 2500 \
        --log-freq 100 --max-cost 57
Each held-out check runs over all held-out frames (~3 min for pi0), hence --eval-steps 2500 rather than 500.

Volume layout (mounted at /vol in the container):
    /vol/data/lerobot/<dataset>/        datasets you uploaded with `modal volume put`
    /vol/runs/<dataset>_<depth_mode>/   stage1/ and stage2/ outputs (checkpoints)
    /vol/runs/<dataset>_<depth_mode>_finetune/stage2/   outputs of a run started with --init-from
    /vol/runs/<run>/logs/<stage>/       the stage's log, kept on the volume (see below)
    /vol/hf/                            Hugging Face cache, so InternVL3-1B downloads once

Logs and loss curves stay on the volume, so nothing is lost when the local window closes:
    logs/<stage>/train.log       everything training prints (the local window shows the same)
    logs/<stage>/metrics.jsonl   one JSON record per loss line (step, loss, grad_norm, lr, ...) and per eval_loss line
    logs/<stage>/trackio/        this stage's Trackio database, local only (no Hugging Face Space)
A resumed or restarted stage appends to these files after a "start" record; every attempt ends with an "end"
record (finished, cost cap, failed). The volume is committed every minute and whenever a stage stops.
They live next to the stage folder, not in it: lerobot-train refuses to start in a folder that already exists.
Print the curve, and plot it where matplotlib is installed:
    python scripts/show_train_curve.py <dataset>_<depth_mode>
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]  # local repo root
REMOTE_REPO = "/root/training"  # training/ copied into the container
VOL = "/vol"
USD_PER_HOUR = 4.58  # estimate for H100 + 8 CPUs + 32 GiB; used only to turn --max-cost into a time limit
PI0_USD_PER_HOUR = 4.84  # the same with 64 GiB (train_pi0)
PI0_TOKENIZER = "google/paligemma-3b-pt-224"  # gated on Hugging Face
COMMIT_EVERY_S = 60  # while a stage trains, commit the volume this often so the logs survive a dead container

image = (
    modal.Image.debian_slim(python_version="3.12")
    # git: pip installs lerobot from a git commit; ffmpeg: LeRobot decodes the mp4 videos with it
    .apt_install("git", "ffmpeg")
    # heavy dependencies (torch, lerobot, ...) from pyproject: cached, rebuilt only when pyproject changes
    .pip_install_from_pyproject(str(REPO / "pyproject.toml"))
    # the rest of LeRobot's "pi" extra (transformers and scipy come with the line above): pi0's tokenizer
    .pip_install("sentencepiece>=0.2.0,<0.3.0")
    # your code: rebuilt (seconds) whenever a file changes
    .add_local_dir(
        REPO,
        REMOTE_REPO,
        copy=True,
        ignore=["data", "outputs", "third_party", ".git", "**/__pycache__", "**/*.egg-info"],
    )
    # install the package itself so LeRobot's plugin discovery finds lerobot_policy_evo1_depth
    .run_commands(f"pip install --no-deps -e {REMOTE_REPO}")
    # flash-attn is not installed in this image; Evo-1 uses standard attention instead
    .env({"HF_HOME": f"{VOL}/hf", "USE_FLASH_ATTN": "false"})
)

app = modal.App("iphumi-train")
vol = modal.Volume.from_name("iphumi", create_if_missing=True)


class BudgetReached(Exception):
    """The --max-cost limit was hit. Caught in train(), so Modal does not retry."""


def last_saved_step(out: Path) -> int:
    """Step of the newest checkpoint in a run folder (0 if there is none)."""
    f = out / "checkpoints/last/training_state/training_step.json"
    return json.loads(f.read_text())["step"] if f.exists() else 0


# lerobot-train's loss line: "INFO ... ot_train.py:894 step:30K smpl:960K ep:6K epch:29.01 loss:0.020 grdn:1.495 ..."
TRAIN_LINE = re.compile(r"\.py:\d+ (step:\S+(?: \S+:\S+)*)")
# its held-out line: "INFO ... ot_train.py:928 step 27000: eval_loss=0.0588"
EVAL_LINE = re.compile(r"\.py:\d+ step (\d+): eval_loss=(\S+)")
# its progress bar: "Training:  64%|######4   | 14342/22500 [...]"; the count restarts at 0 on a resumed run
PROGRESS_BAR = re.compile(r"Training:\s*\d+%\|[^|]*\|\s*(\d+)/\d+")
METRIC_NAMES = {"grdn": "grad_norm", "epch": "epoch"}
NOT_METRICS = {"step", "smpl", "ep"}  # counters printed rounded ("960K"), not useful as curves


def format_big_number(num: float) -> str:
    """lerobot's own rounding of the step it prints (30000 -> "30K")."""
    for suffix in ["", "K", "M", "B", "T", "Q"]:
        if abs(num) < 1000.0:
            return f"{num:.0f}{suffix}"
        num /= 1000.0
    return str(num)


def parse_big_number(text: str) -> int:
    scale = {"K": 10**3, "M": 10**6, "B": 10**9, "T": 10**12, "Q": 10**15}.get(text[-1:], 1)
    return round(float(text[:-1] if scale > 1 else text) * scale)


class StageLog:
    """Appends one stage's output to train.log and its loss and eval_loss lines to metrics.jsonl."""

    def __init__(self, folder: Path, start_step: int, log_freq: int):
        folder.mkdir(parents=True, exist_ok=True)
        self.log = open(folder / "train.log", "a", encoding="utf-8")
        self.metrics = open(folder / "metrics.jsonl", "a", encoding="utf-8")
        self.start_step = start_step
        self.log_freq = log_freq
        self.bar_step = None  # step of the latest progress-bar update
        self.started = time.time()
        self.lock = threading.Lock()  # lines come from the reader thread, start/end markers from the main one

    def _record(self, record: dict) -> None:
        now = time.time()
        record = {**record, "time": round(now, 3), "elapsed_s": round(now - self.started, 1)}
        self.metrics.write(json.dumps(record) + "\n")
        self.metrics.flush()

    def event(self, event: str, text: str, **fields) -> None:
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self.lock:
            self.log.write(f"===== {stamp} {text} =====\n")
            self.log.flush()
            self._record({"event": event, **fields})

    def line(self, text: str) -> None:
        with self.lock:
            if self.log.closed:
                return
            self.log.write(text + "\n")
            self.log.flush()
            try:
                self._parse(text)
            except Exception as e:  # noqa: BLE001  (an odd line must not stop the thread that drains the pipe)
                self.log.write(f"===== could not read metrics from the line above: {e!r} =====\n")

    def _parse(self, text: str) -> None:
        if bar := PROGRESS_BAR.search(text):
            self.bar_step = self.start_step + int(bar.group(1))
        if m := EVAL_LINE.search(text):
            self._record({"kind": "eval", "step": int(m.group(1)), "step_exact": True, "eval_loss": float(m.group(2))})
        elif m := TRAIN_LINE.search(text):
            fields = dict(token.split(":", 1) for token in m.group(1).split(" "))
            step, exact = self._exact_step(fields["step"])
            record = {"kind": "train", "step": step, "step_exact": exact, "step_shown": fields["step"]}
            for name, value in fields.items():
                if name in NOT_METRICS:
                    continue
                try:
                    record[METRIC_NAMES.get(name, name)] = float(value)
                except ValueError:
                    pass
            self._record(record)

    def _exact_step(self, shown: str) -> tuple[int, bool]:
        """The printed step is rounded ("30K"); loss lines come every log_freq steps, so snap the progress bar's
        count to the nearest multiple of log_freq and keep it if it rounds to what was printed."""
        if self.bar_step is not None:
            step = round(self.bar_step / self.log_freq) * self.log_freq if self.log_freq > 0 else self.bar_step
            if format_big_number(step) == shown:
                return step, True
        return parse_big_number(shown), False

    def close(self) -> None:
        with self.lock:
            self.log.close()
            self.metrics.close()


def pump(pipe, echo, stage_log: StageLog) -> None:
    """Pass a pipe's bytes on to echo unchanged and give its lines (split at \\n and at tqdm's \\r) to stage_log."""
    echo_bytes = getattr(echo, "buffer", None)
    pending = b""
    while chunk := os.read(pipe.fileno(), 65536):
        if echo_bytes is not None:
            echo.flush()  # text printed by this process first, so the window keeps the order
            echo_bytes.write(chunk)
        else:
            echo.write(chunk.decode("utf-8", "replace"))
        echo.flush()
        *lines, pending = re.split(rb"\r\n|\r|\n", pending + chunk)
        for line in lines:
            if line:
                stage_log.line(line.decode("utf-8", "replace"))
    if pending:
        stage_log.line(pending.decode("utf-8", "replace"))


def commit_quietly() -> None:
    """A commit that only warns: a failed periodic commit must not stop the training."""
    try:
        vol.commit()
    except Exception as e:  # noqa: BLE001
        print(f"warning: volume commit failed ({e}); the next one will retry")


def run_stage(stage: str, out: Path, steps: int, args: dict, init_from: str | None = None) -> None:
    """Run one stage, skipping it if it already finished and resuming it if it was cut off."""
    done = last_saved_step(out)
    if done >= steps:
        print(f"[{stage}] already finished ({done} steps), skipping")
        return

    logs = out.parent / "logs" / stage
    env = {
        **os.environ,
        "STAGE": stage,
        "DEPTH_MODE": args["depth_mode"],
        "STEPS": str(steps),
        "BATCH_SIZE": str(args["batch_size"]),
        "SAVE_FREQ": str(args["save_freq"]),
        "LOG_FREQ": str(args["log_freq"]),
        "OUTPUT_DIR": str(out),
        "EMA_TYPE": args["ema_type"],
        "ACTION_SCALING": args["action_scaling"],
        "STATE_SCALING": args["state_scaling"],
        # one Trackio database per stage, on the volume: runs that share one file overwrite each other's commits
        "TRACKIO_DIR": str(logs / "trackio"),
    }
    if "policy" in args:
        env["POLICY"] = args["policy"]
    if args.get("motion_noise"):
        env["MOTION_NOISE"] = "true"
    extra = []
    if done > 0:
        # A retry after the 24 h timeout or a preemption: continue from the last checkpoint.
        print(f"[{stage}] resuming from step {done}")
        extra = ["--resume=true", f"--config_path={out}/checkpoints/last/pretrained_model/train_config.json"]
    else:
        # No checkpoint yet: start clean (lerobot-train refuses an existing output folder).
        shutil.rmtree(out, ignore_errors=True)
        if init_from:
            env["INIT_FROM"] = init_from
        extra = [
            "--trackio.enable=true",
            "--trackio.project=iphumi",
            f"--job_name={out.parent.name}_{stage}",
        ]
        if args["eval_split"] > 0:
            # hold out the last eval_split of the episodes and log eval_loss on them every eval_steps
            extra += [f"--dataset.eval_split={args['eval_split']}", f"--eval_steps={args['eval_steps']}"]

    # cost cap: args["deadline"] is a clock time fixed at launch, so retries share one budget
    remaining = args["deadline"] - time.time() if args["deadline"] else None
    if remaining is not None and remaining <= 0:
        raise BudgetReached(f"[{stage}] budget already used up, not starting")

    dataset_root = f"{VOL}/data/lerobot/{args['dataset']}"
    stage_log = StageLog(logs, done, args["log_freq"])
    how = "resuming from" if done else "starting at"
    stage_log.event("start", f"[{stage}] {how} step {done}", resume_from=done, steps=steps)
    proc = subprocess.Popen(
        ["bash", "scripts/04_train.sh", args["repo_id"], dataset_root, *extra],
        cwd=REMOTE_REPO,
        env=env,
        start_new_session=True,  # own process group, so the whole training can be stopped at the deadline
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,  # one pipe keeps lerobot's prints and its log lines in the order written
    )
    reader = threading.Thread(target=pump, args=(proc.stdout, sys.stdout, stage_log), daemon=True)
    reader.start()

    def end(status: str, text: str, wait_s: float = 30, **fields) -> None:
        reader.join(timeout=wait_s)  # the rest of the output; a leftover process holding the pipe must not block
        stage_log.event("end", f"[{stage}] {text}", status=status, last_checkpoint=last_saved_step(out), **fields)
        stage_log.close()

    stop_at = time.time() + remaining if remaining is not None else None
    try:
        while True:
            wait = COMMIT_EVERY_S if stop_at is None else max(0.0, min(COMMIT_EVERY_S, stop_at - time.time()))
            try:
                proc.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                if stop_at is not None and time.time() >= stop_at:
                    break
                commit_quietly()
    except BaseException:
        end("interrupted", "interrupted", wait_s=1)
        commit_quietly()
        raise
    code = proc.poll()
    if code is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        end("cost_cap", "stopped at the cost cap")
        vol.commit()  # keep the checkpoints saved so far
        raise BudgetReached(f"[{stage}] stopped at the cost cap; last checkpoint: step {last_saved_step(out)}")
    if code != 0:
        end("failed", f"failed with exit code {code}", exit_code=code)
        commit_quietly()
        raise subprocess.CalledProcessError(code, proc.args)
    end("finished", "finished")
    vol.commit()


@app.function(
    image=image,
    gpu="H100",
    cpu=8,  # dataloader workers decode video on the CPU
    memory=32768,  # MiB
    volumes={VOL: vol},
    timeout=24 * 60 * 60,  # Modal's maximum per attempt
    retries=modal.Retries(max_retries=3, initial_delay=10.0),  # timeouts/preemptions rerun and resume
    secrets=[modal.Secret.from_name("huggingface")],
)
def train(
    repo_id: str,
    dataset: str,
    depth_mode: str = "none",
    stage1_steps: int = 10,
    stage2_steps: int = 10,
    batch_size: int = 2,
    save_freq: int = 5000,
    log_freq: int = 1,
    eval_split: float = 0.1,  # 0 = no held-out episodes (needed for a one-episode test dataset)
    eval_steps: int = 500,
    deadline: float = 0.0,  # clock time (time.time()) after which training is stopped; 0 = no limit
    ema_type: str = "",  # "" = no weight averaging
    action_scaling: str = "",  # "" = the policy config's default
    init_from: str = "",  # "" = stage 1 then stage 2; a checkpoint folder = stage 2 only, from those weights
    state_scaling: str = "",  # "" = the policy config's default
    motion_noise: bool = False,
) -> None:
    args = dict(
        repo_id=repo_id,
        dataset=dataset,
        depth_mode=depth_mode,
        batch_size=batch_size,
        save_freq=save_freq,
        log_freq=log_freq,
        eval_split=eval_split,
        eval_steps=eval_steps,
        deadline=deadline,
        ema_type=ema_type,
        action_scaling=action_scaling,
        state_scaling=state_scaling,
        motion_noise=motion_noise,
    )
    if init_from and not (Path(init_from) / "model.safetensors").is_file():
        # returning, not raising: Modal would retry a failed call
        print(f"--init-from {init_from}: no model.safetensors there, nothing started")
        return
    run = Path(f"{VOL}/runs/{dataset}_{depth_mode}" + ("_finetune" if init_from else ""))
    try:
        if init_from:
            run_stage("stage2", run / "stage2", stage2_steps, args, init_from=init_from)
        else:
            run_stage("stage1", run / "stage1", stage1_steps, args)
            if stage2_steps > 0:
                stage1_ckpt = str(run / "stage1/checkpoints/last/pretrained_model")
                run_stage("stage2", run / "stage2", stage2_steps, args, init_from=stage1_ckpt)
    except BudgetReached as e:
        # returning normally (not raising) ends the function, so Modal does not retry and bill more
        print(f"COST CAP REACHED: {e}. Rerun the same command (with a new --max-cost) to resume.")


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=65536,  # MiB
    volumes={VOL: vol},
    timeout=24 * 60 * 60,
    retries=modal.Retries(max_retries=3, initial_delay=10.0),
    secrets=[modal.Secret.from_name("huggingface")],
)
def train_pi0(
    repo_id: str,
    dataset: str,
    steps: int = 10,
    batch_size: int = 2,
    save_freq: int = 5000,
    log_freq: int = 1,
    eval_split: float = 0.1,
    eval_steps: int = 500,
    deadline: float = 0.0,
    init_from: str = "",
    motion_noise: bool = False,
    depth_mode: str = "none",  # none | pointmap
) -> None:
    """pi0_iphumi: one stage through scripts/04_train.sh (POLICY=pi0_iphumi)."""
    from huggingface_hub import auth_check

    try:
        auth_check(PI0_TOKENIZER)
    except Exception as e:  # noqa: BLE001  (returning, not raising: Modal would retry)
        print(f"No access to {PI0_TOKENIZER} ({type(e).__name__}): accept its licence on Hugging Face with the account "
              "of the token in the Modal secret 'huggingface'. Nothing started.")
        return
    if init_from and not (Path(init_from) / "model.safetensors").is_file():
        print(f"--init-from {init_from}: no model.safetensors there, nothing started")
        return
    args = dict(
        repo_id=repo_id, dataset=dataset, depth_mode=depth_mode, batch_size=batch_size, save_freq=save_freq,
        log_freq=log_freq, eval_split=eval_split, eval_steps=eval_steps, deadline=deadline, ema_type="",
        action_scaling="", state_scaling="", policy="pi0_iphumi", motion_noise=motion_noise,
    )
    depth_part = "" if depth_mode == "none" else f"_{depth_mode}"
    run = Path(f"{VOL}/runs/{dataset}_pi0{depth_part}" + ("_finetune" if init_from else ""))
    try:
        run_stage("train", run / "train", steps, args, init_from=init_from or None)
    except BudgetReached as e:
        print(f"COST CAP REACHED: {e}. Rerun the same command (with a new --max-cost) to resume.")


@app.local_entrypoint()
def main(
    repo_id: str,
    dataset: str,
    depth_mode: str = "none",
    stage1_steps: int = 10,
    stage2_steps: int = 10,
    batch_size: int = 2,
    save_freq: int = 5000,
    log_freq: int = 1,
    eval_split: float = 0.1,  # 0 = no held-out episodes (needed for a one-episode test dataset)
    eval_steps: int = 500,
    max_cost: float = 0.0,  # dollars; 0 = no limit. Converted to a time limit with USD_PER_HOUR.
    ema_type: str = "",  # warmup | constant | power; "" = no weight averaging
    action_scaling: str = "",  # pooled_minmax | per_row_q01_q99; "" = the policy config's default
    init_from: str = "",  # checkpoint folder on the volume (/vol/runs/...): fine-tune it, stage 2 only
    state_scaling: str = "",  # min_max | q01_q99; "" = the policy config's default
    policy: str = "evo1_depth",  # evo1_depth | pi0_iphumi
    steps: int = 10,  # pi0_iphumi only: its one stage
    motion_noise: bool = False,  # training-only motion noise on the state (both policies)
) -> None:
    if policy not in ("evo1_depth", "pi0_iphumi"):
        raise SystemExit(f"--policy {policy!r}: expected evo1_depth or pi0_iphumi")
    usd_per_hour = PI0_USD_PER_HOUR if policy == "pi0_iphumi" else USD_PER_HOUR
    deadline = 0.0
    if max_cost > 0:
        hours = max_cost / usd_per_hour
        deadline = time.time() + hours * 3600
        print(f"Cost cap: ${max_cost:.2f} at ${usd_per_hour}/h = {hours:.2f} h of GPU time, then training is stopped.")
    if policy == "pi0_iphumi":
        train_pi0.spawn(
            repo_id, dataset, steps, batch_size, save_freq, log_freq, eval_split, eval_steps, deadline, init_from,
            motion_noise,
            depth_mode=depth_mode,
        ).get()
        return
    # spawn, not remote: a .remote() call is cancelled within two minutes of this machine disconnecting
    # (closing the laptop), even with --detach. A spawned call keeps running; .get() only streams the logs.
    train.spawn(
        repo_id, dataset, depth_mode, stage1_steps, stage2_steps, batch_size, save_freq, log_freq, eval_split, eval_steps,
        deadline, ema_type, action_scaling, init_from, state_scaling, motion_noise,
    ).get()