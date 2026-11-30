"""Real training run of the diffusion policy (dp_iphumi), on Modal or on the Mac.

- Trains on episodes 0 .. HELDOUT_FROM-1 only; episodes HELDOUT_FROM .. end are held out for evaluation.
- EMA of the weights (lerobot's "warmup" schedule = the Diffusion Policy reference: inv_gamma 1, power 0.75,
  max decay 0.9999). Saved models hold the AVERAGED weights; the live weights are kept only for resuming.
- Every --save-freq steps: the full training state (live weights, optimizer, lr schedule, EMA, step) goes into one of
  two slots, checkpoints/state_a or state_b, taking turns, and checkpoints/last.json then points at it. A slot is only
  overwritten while last.json points at the other one, so a run stopped mid-write still resumes from the last good one.
  Every --keep-freq steps and at the end, the averaged-weights model is also kept in checkpoints/<step>/pretrained_model.
- Restart with the same command: it resumes from checkpoints/last.json, with the same data order.
- Every --eval-freq steps: loss on the held-out episodes (fixed anchors and noise), for the averaged weights, the live
  weights, and the averaged weights with the images shuffled across the batch (equal to the normal loss = the model
  ignores the image).
- --deadline (unix time): stop cleanly before it, saving a final checkpoint.

Run (Mac test):
    PYTHONPATH=$PWD/src python scripts/dp_train_full.py --root data/lerobot/tape-bowl-v3 \
        --stats outputs/dp_stats/tape-bowl-v3_h32_obs2.json --run-dir outputs/dp_full_test --steps 200 \
        --batch-size 16 --save-freq 100 --keep-freq 100 --eval-freq 100 --log-freq 20
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lerobot_policy_dp_iphumi  # noqa: F401,E402
from dp_compute_stats import load_stats  # noqa: E402
from dp_train import build_config, sync, to_device  # noqa: E402
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402
from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.sampler import EpisodeAwareSampler, compute_sampler_state  # noqa: E402
from lerobot.optim.ema import EMA, WarmupEMAConfig  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot_policy_dp_iphumi import DpIphumiPolicy  # noqa: E402
from lerobot_policy_dp_iphumi.schedulers import cosine_with_warmup  # noqa: E402

HELDOUT_FROM = 196  # the last 22 of 218 episodes, as the Evo-1 runs held out (LeRobot eval_split 0.1)
IMAGE_KEY = "observation.images.wrist"


def open_dataset(root: str, cfg, episodes: list[int]) -> LeRobotDataset:
    meta = LeRobotDatasetMetadata("local/dp", root=root)
    delta = resolve_delta_timestamps(cfg, meta)
    delta.pop(cfg.depth_key, None)
    ds = LeRobotDataset("local/dp", root=root, episodes=episodes, delta_timestamps=delta, return_uint8=True)
    ds.meta.info.features.pop(cfg.depth_key, None)  # in memory only: skip decoding the unused depth video
    return ds


def episode_sampler(ds: LeRobotDataset, cfg, shuffle: bool, seed: int = 0) -> EpisodeAwareSampler:
    return EpisodeAwareSampler(ds.meta.episodes["dataset_from_index"], ds.meta.episodes["dataset_to_index"],
                               episode_indices_to_use=ds.episodes, drop_n_last_frames=cfg.drop_n_last_frames,
                               shuffle=shuffle, seed=seed, absolute_to_relative_idx=ds.absolute_to_relative_idx)


class Run:
    def __init__(self, a, on_save=None):
        self.a, self.on_save = a, on_save or (lambda: None)
        self.dir = Path(a.run_dir)
        self.ck = self.dir / "checkpoints"
        self.ck.mkdir(parents=True, exist_ok=True)
        self.log_file = self.dir / "log.jsonl"

    def log(self, row: dict) -> None:
        print("[dp] " + json.dumps(row), flush=True)
        with self.log_file.open("a") as f:
            f.write(json.dumps(row) + "\n")

    # ----- checkpoints -----
    def last(self) -> dict | None:
        f = self.ck / "last.json"
        return json.loads(f.read_text()) if f.exists() else None

    def save(self, step: int, keep: bool) -> float:
        t0 = time.perf_counter()
        last = self.last()
        slot = "state_b" if last and last["slot"] == "state_a" else "state_a"
        (self.ck / slot).mkdir(exist_ok=True)
        torch.save({
            "step": step,
            "model": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.lr_sched.state_dict(),
            "ema": self.ema.state_dict(),
            "batch_size": self.a.batch_size,
        }, self.ck / slot / "training_state.pt")
        kept = None
        if keep:
            kept = self.ck / f"{step:06d}" / "pretrained_model"
            with self.ema.average_parameters(self.policy):
                self.policy.save_pretrained(kept)
            self.pre.save_pretrained(kept)
            self.post.save_pretrained(kept)
        tmp = self.ck / "last.json.tmp"
        tmp.write_text(json.dumps({"step": step, "slot": slot}))
        os.replace(tmp, self.ck / "last.json")
        self.on_save()
        dt = time.perf_counter() - t0
        self.log({"event": "checkpoint", "step": step, "slot": slot, "kept": str(kept) if kept else None,
                  "save_s": round(dt, 1)})
        return dt

    def resume(self) -> int:
        last = self.last()
        if last is None:
            return 0
        t0 = time.perf_counter()
        st = torch.load(self.ck / last["slot"] / "training_state.pt", map_location=self.a.device, weights_only=False)
        assert st["step"] == last["step"], (st["step"], last)
        assert st["batch_size"] == self.a.batch_size, "resume with the same batch size (data order depends on it)"
        self.policy.load_state_dict(st["model"])
        self.optimizer.load_state_dict(st["optimizer"])
        self.lr_sched.load_state_dict(st["scheduler"])
        self.ema.load_state_dict(st["ema"])
        self.log({"event": "resumed", "step": st["step"], "slot": last["slot"], "ema_updates": self.ema.num_updates,
                  "lr": self.lr_sched.get_last_lr()[0], "load_s": round(time.perf_counter() - t0, 1)})
        return st["step"]

    # ----- held-out loss -----
    def heldout_batches(self) -> list[dict]:
        if getattr(self, "_heldout", None) is None:
            anchors = list(episode_sampler(self.eval_ds, self.cfg, shuffle=False))[:: self.a.eval_anchor_stride]
            # fixed shuffle: batch neighbours come from different episodes, so rolling the images in
            # heldout_loss pairs each sample with an unrelated frame
            anchors = [anchors[i] for i in torch.randperm(len(anchors), generator=torch.Generator().manual_seed(0))]
            loader = torch.utils.data.DataLoader(self.eval_ds, batch_size=self.a.batch_size, sampler=anchors,
                                                 num_workers=min(4, self.a.num_workers))
            self._heldout = list(loader)  # kept in memory (uint8 frames), so later evaluations only cost GPU time
            n = sum(len(b["index"]) for b in self._heldout)
            eps = sorted({int(e) for b in self._heldout for e in b["episode_index"]})
            assert eps[0] >= HELDOUT_FROM, eps
            self.log({"event": "heldout_set", "samples": n, "episodes": f"{eps[0]}..{eps[-1]} ({len(eps)})"})
        return self._heldout

    @torch.no_grad()
    def heldout_loss(self, step: int) -> dict:
        t0 = time.perf_counter()
        batches = self.heldout_batches()
        self.policy.eval()

        def mean_loss(shuffle_images: bool) -> float:
            total, n = 0.0, 0
            for j, raw in enumerate(batches):
                b = self.pre(to_device(raw, self.a.device))
                if shuffle_images:
                    b[IMAGE_KEY] = b[IMAGE_KEY].roll(1, dims=0)
                torch.manual_seed(1000 + j)  # same noise and timesteps at every evaluation
                loss, _ = self.policy.forward(b)
                total += float(loss) * len(raw["index"])
                n += len(raw["index"])
            return total / n

        live = mean_loss(False)
        with self.ema.average_parameters(self.policy):
            ema = mean_loss(False)
            ema_shuffled = mean_loss(True)
        self.policy.train()
        torch.manual_seed(self.a.seed + step)  # training noise continues from a known seed
        row = {"event": "heldout", "step": step, "loss_ema": round(ema, 5), "loss_live": round(live, 5),
               "loss_ema_images_shuffled": round(ema_shuffled, 5), "eval_s": round(time.perf_counter() - t0, 1)}
        self.log(row)
        return row

    # ----- main loop -----
    def train(self) -> str:
        a = self.a
        t_start = time.time()
        torch.manual_seed(a.seed)
        if a.device == "cuda":  # lerobot-train's defaults on CUDA
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.cfg = cfg = build_config(a.root, a.device, a.lr_warmup)
        n_episodes = LeRobotDatasetMetadata("local/dp", root=a.root).total_episodes
        train_eps, heldout_eps = list(range(HELDOUT_FROM)), list(range(HELDOUT_FROM, n_episodes))
        self.train_ds = open_dataset(a.root, cfg, train_eps)
        self.eval_ds = open_dataset(a.root, cfg, heldout_eps)
        assert max(self.train_ds.episodes) < HELDOUT_FROM and min(self.eval_ds.episodes) >= HELDOUT_FROM
        sampler = episode_sampler(self.train_ds, cfg, shuffle=True, seed=a.seed)

        stats = load_stats(a.stats)
        self.pre, self.post = make_pre_post_processors(cfg, dataset_stats=stats)
        self.policy = DpIphumiPolicy(cfg).to(a.device)
        self.policy.train()
        opt_cfg = cfg.get_optimizer_preset()
        self.optimizer = opt_cfg.build(self.policy.get_optim_params())
        self.lr_sched = cosine_with_warmup(self.optimizer, cfg.scheduler_warmup_steps, a.steps)
        self.ema = EMA(self.policy, WarmupEMAConfig())

        step = self.resume()
        if step == 0:
            self.log({"event": "start", "train_episodes": f"0..{HELDOUT_FROM - 1}", "train_frames": self.train_ds.num_frames,
                      "heldout_episodes": f"{HELDOUT_FROM}..{n_episodes - 1}", "steps": a.steps,
                      "batch_size": a.batch_size, "device": a.device, "params_M": round(
                          sum(p.numel() for p in self.policy.parameters()) / 1e6, 1),
                      "scheduler": type(self.policy.diffusion.noise_scheduler).__name__,
                      "lr_warmup": cfg.scheduler_warmup_steps})
        if step >= a.steps:
            self.log({"event": "already_finished", "step": step})
            return "finished"
        sampler.load_state_dict(compute_sampler_state(step, len(sampler), a.batch_size, 1))
        torch.manual_seed(a.seed + step)
        loader = torch.utils.data.DataLoader(
            self.train_ds, batch_size=a.batch_size, sampler=sampler, num_workers=a.num_workers, drop_last=False,
            pin_memory=a.device == "cuda", persistent_workers=a.num_workers > 0,
            prefetch_factor=2 if a.num_workers > 0 else None,
        )
        it = iter(loader)
        if step == 0 and a.eval_freq:
            self.heldout_loss(0)

        win = {"loss": [], "grad": [], "data": [], "update": []}
        t_win = time.perf_counter()
        status = "finished"
        while step < a.steps:
            t0 = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:  # end of an epoch: the sampler moves on to the next permutation
                it = iter(loader)
                batch = next(it)
            data_s = time.perf_counter() - t0
            assert int(batch["episode_index"].max()) < HELDOUT_FROM, "a held-out episode reached training"

            t0 = time.perf_counter()
            b = self.pre(to_device(batch, a.device))
            loss, _ = self.policy.forward(b)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), opt_cfg.grad_clip_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.lr_sched.step()
            self.ema.step(self.policy)
            loss_v = loss.item()
            sync(a.device)
            step += 1
            if not math.isfinite(loss_v):
                self.log({"event": "error", "step": step, "msg": f"loss is {loss_v}; stopping without saving"})
                raise RuntimeError(f"non-finite loss at step {step}")
            win["loss"].append(loss_v)
            win["grad"].append(float(grad))
            win["data"].append(data_s)
            win["update"].append(time.perf_counter() - t0)

            if step % a.log_freq == 0 or step == a.steps:
                dt = time.perf_counter() - t_win
                self.log({"step": step, "loss": round(statistics.mean(win["loss"]), 5),
                          "lr": float(f"{self.lr_sched.get_last_lr()[0]:.3e}"),
                          "grad_norm": round(statistics.mean(win["grad"]), 3),
                          "steps_per_s": round(len(win["loss"]) / dt, 2),
                          "data_s": round(statistics.mean(win["data"]), 4),
                          "update_s": round(statistics.mean(win["update"]), 4),
                          "ema_decay": round(self.ema.decay or 0.0, 5), "elapsed_s": round(time.time() - t_start)})
                win = {k: [] for k in win}
                t_win = time.perf_counter()
            if a.eval_freq and step % a.eval_freq == 0:
                self.heldout_loss(step)
            stop = a.deadline and time.time() > a.deadline
            if step % a.save_freq == 0 or step == a.steps or stop:
                self.save(step, keep=(step % a.keep_freq == 0 or step == a.steps or bool(stop)))
            if stop:
                status = "stopped_at_deadline"
                self.log({"event": "stopped", "step": step, "msg": "time limit reached; final checkpoint saved"})
                break
        if status == "finished" and a.eval_freq and step % a.eval_freq != 0:
            self.heldout_loss(step)
        self.log({"event": status, "step": step, "elapsed_s": round(time.time() - t_start)})
        return status


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--stats", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    p.add_argument("--steps", type=int, default=60000, help="total steps; also the length of the cosine schedule")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--lr-warmup", type=int, default=500)
    p.add_argument("--save-freq", type=int, default=5000)
    p.add_argument("--keep-freq", type=int, default=10000)
    p.add_argument("--eval-freq", type=int, default=2500)
    p.add_argument("--eval-anchor-stride", type=int, default=5)
    p.add_argument("--log-freq", type=int, default=100)
    p.add_argument("--deadline", type=float, default=0.0, help="unix time; stop and save before it. 0 = none")
    p.add_argument("--seed", type=int, default=0)
    return p


if __name__ == "__main__":
    Run(parser().parse_args()).train()
