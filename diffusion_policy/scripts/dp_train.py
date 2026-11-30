"""Sanity and timing run for the diffusion policy (dp_iphumi). Not a real training run.

Builds the policy, trains --steps steps, times every step (waiting for data vs. the update itself), saves a
checkpoint, loads it back and checks the loaded copy gives the same loss on a fixed batch.

Run (Mac):
    PYTHONPATH=$PWD/src python scripts/dp_train.py --root data/lerobot/tape-bowl-v3 \
        --stats outputs/dp_stats/tape-bowl-v3_h32_obs2.json --out outputs/dp_sanity --batch-size 8 --steps 20
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lerobot_policy_dp_iphumi  # noqa: F401,E402  (registers dp_iphumi and its processor step)
from dp_compute_stats import load_stats  # noqa: E402
from lerobot.configs.types import FeatureType  # noqa: E402
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402
from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.sampler import EpisodeAwareSampler  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.utils.feature_utils import dataset_to_policy_features  # noqa: E402
from lerobot_policy_dp_iphumi import DpIphumiConfig, DpIphumiPolicy  # noqa: E402
from lerobot_policy_dp_iphumi.schedulers import cosine_with_warmup  # noqa: E402

IMAGE_KEY = "observation.images.wrist"
IDENTITY_POSE9 = torch.tensor([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=torch.float32)


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def make_dataset(root: str, cfg: DpIphumiConfig) -> LeRobotDataset:
    meta = LeRobotDatasetMetadata("local/dp", root=root)
    delta = resolve_delta_timestamps(cfg, meta)
    delta.pop(cfg.depth_key, None)
    ds = LeRobotDataset("local/dp", root=root, delta_timestamps=delta, return_uint8=True)
    # in memory only: without this the depth video is decoded for every sample although nothing uses it
    ds.meta.info.features.pop(cfg.depth_key, None)
    return ds


def build_config(root: str, device: str, warmup: int) -> DpIphumiConfig:
    meta = LeRobotDatasetMetadata("local/dp", root=root)
    feats = dataset_to_policy_features(meta.features)
    inputs = {k: f for k, f in feats.items() if k in (IMAGE_KEY, "observation.state")}
    outputs = {k: f for k, f in feats.items() if f.type is FeatureType.ACTION}
    return DpIphumiConfig(input_features=inputs, output_features=outputs, device=device,
                          scheduler_warmup_steps=warmup, push_to_hub=False)


def to_device(batch: dict, device: str) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            v = v.to(device, non_blocking=True)
            if v.dtype == torch.uint8:
                v = v.float() / 255.0
        out[k] = v
    return out


def fixed_loss(policy, batch: dict, seed: int = 0) -> float:
    """Loss on one fixed batch with fixed noise and timesteps (eval mode: centre crop, frozen batch norm)."""
    was_training = policy.training
    policy.eval()
    torch.manual_seed(seed)
    with torch.no_grad():
        loss, _ = policy.forward(batch)
    policy.train(was_training)
    return float(loss)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--stats", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--timing-warmup", type=int, default=5, help="first steps left out of the timing summary")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--lr-warmup", type=int, default=500, help="lerobot's default is 500")
    p.add_argument("--schedule-steps", type=int, default=0, help="length of the cosine schedule; 0 = --steps")
    p.add_argument("--loader-only-batches", type=int, default=0, help="first time the data loader on its own")
    p.add_argument("--max-seconds", type=float, default=0, help="stop training early after this long; 0 = no limit")
    p.add_argument("--log-freq", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-save", action="store_true")
    a = p.parse_args()
    t_start = time.perf_counter()
    torch.manual_seed(a.seed)
    if a.device == "cuda":  # lerobot-train's defaults on CUDA
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = build_config(a.root, a.device, a.lr_warmup)
    ds = make_dataset(a.root, cfg)
    delta = ds.delta_timestamps
    print(f"[dp] {ds.num_episodes} episodes, {ds.num_frames} frames, device {a.device}, batch {a.batch_size}, "
          f"workers {a.num_workers}")
    print(f"[dp] frame offsets loaded per sample: { {k: (round(v[0] * 20), round(v[-1] * 20), len(v)) for k, v in delta.items()} }")
    sampler = EpisodeAwareSampler(ds.meta.episodes["dataset_from_index"], ds.meta.episodes["dataset_to_index"],
                                  episode_indices_to_use=ds.episodes, drop_n_last_frames=cfg.drop_n_last_frames,
                                  shuffle=True, seed=a.seed, absolute_to_relative_idx=ds.absolute_to_relative_idx)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=a.batch_size, sampler=sampler, num_workers=a.num_workers, drop_last=True,
        pin_memory=a.device == "cuda", persistent_workers=a.num_workers > 0,
        prefetch_factor=2 if a.num_workers > 0 else None,
    )

    stats = load_stats(a.stats)
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    print(f"[dp] preprocessor: {[type(s).__name__ for s in pre.steps]}")
    policy = DpIphumiPolicy(cfg).to(a.device)
    policy.train()
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"[dp] {n_params / 1e6:.1f} M parameters, scheduler {type(policy.diffusion.noise_scheduler).__name__}, "
          f"image {cfg.resize_shape} -> crop {cfg.crop_shape}")
    opt_cfg = cfg.get_optimizer_preset()
    optimizer = opt_cfg.build(policy.get_optim_params())
    lr_sched = cosine_with_warmup(optimizer, cfg.scheduler_warmup_steps, a.schedule_steps or a.steps)

    it = iter(loader)
    t0 = time.perf_counter()
    first = next(it)
    print(f"[dp] first batch (workers starting) {time.perf_counter() - t0:.1f} s")

    if a.loader_only_batches:
        # the workers already hold up to 2 batches each: take those first so only fresh loading is timed
        for _ in range(2 * a.num_workers):
            next(it)
        t0 = time.perf_counter()
        for _ in range(a.loader_only_batches):
            next(it)
        s = (time.perf_counter() - t0) / a.loader_only_batches
        print(f"[dp] LOADER ONLY: {s:.3f} s per batch of {a.batch_size} ({a.batch_size / s:.0f} samples/s)")

    # checks on the first batch: relative actions and scaling
    fixed = pre(to_device(first, a.device))
    act = fixed["action"]
    assert act.shape[1:] == (cfg.horizon, 10), act.shape
    back = post(act.clone())
    anchor = cfg.n_obs_steps - 1
    err = (back[:, anchor, :9] - IDENTITY_POSE9).abs().max().item()
    print(f"[dp] scaled action range [{act.min():.3f}, {act.max():.3f}], outside [-1,1]: "
          f"{(act.abs() > 1.0001).float().mean() * 100:.2f}%; unscaled row {anchor} (current pose) max |err| from identity {err:.2e}")
    assert err < 1e-4
    print(f"[dp] unscaled positions span {back[..., :3].min():.3f} .. {back[..., :3].max():.3f} m")
    loss_before = fixed_loss(policy, fixed)
    print(f"[dp] fixed-batch loss before training {loss_before:.4f}")

    data_s, update_s, losses = [], [], []
    step, batch = 0, first
    while step < a.steps:
        if step > 0:
            t0 = time.perf_counter()
            batch = next(it)
            data_s.append(time.perf_counter() - t0)
        else:
            data_s.append(0.0)
        t0 = time.perf_counter()
        b = pre(to_device(batch, a.device))
        loss, _ = policy.forward(b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), opt_cfg.grad_clip_norm)
        optimizer.step()
        optimizer.zero_grad()
        lr_sched.step()
        loss_v = loss.item()  # also waits for the device
        sync(a.device)
        update_s.append(time.perf_counter() - t0)
        losses.append(loss_v)
        step += 1
        if step % a.log_freq == 0 or step == a.steps:
            print(f"[dp] step {step:4d} loss {loss_v:.4f} lr {lr_sched.get_last_lr()[0]:.2e} "
                  f"data {data_s[-1]:.3f}s update {update_s[-1]:.3f}s", flush=True)
        if a.max_seconds and time.perf_counter() - t_start > a.max_seconds:
            print(f"[dp] stopping early at step {step}: --max-seconds {a.max_seconds} reached")
            break

    loss_after = fixed_loss(policy, fixed)
    print(f"[dp] fixed-batch loss after {step} steps {loss_after:.4f} (before {loss_before:.4f})")
    w = a.timing_warmup
    timed = list(zip(data_s[w:], update_s[w:], strict=True))
    summary = {"device": a.device, "batch_size": a.batch_size, "steps": step, "timed_steps": len(timed),
               "loss_first5": losses[:5], "loss_last5": losses[-5:],
               "fixed_loss_before": loss_before, "fixed_loss_after": loss_after}
    if timed:
        d = [x for x, _ in timed]
        u = [y for _, y in timed]
        tot = [x + y for x, y in timed]
        summary.update(data_s_mean=statistics.mean(d), data_s_median=statistics.median(d),
                       update_s_mean=statistics.mean(u), update_s_median=statistics.median(u),
                       step_s_mean=statistics.mean(tot), step_s_median=statistics.median(tot))
        print(f"[dp] TIMING over {len(timed)} steps after {w} warm-up: step {summary['step_s_mean']:.3f} s mean "
              f"({summary['step_s_median']:.3f} median) = waiting for data {summary['data_s_mean']:.3f} s mean "
              f"({summary['data_s_median']:.3f} median) + update {summary['update_s_mean']:.3f} s mean "
              f"({summary['update_s_median']:.3f} median)")
    if a.device == "cuda":
        summary["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        print(f"[dp] peak GPU memory {summary['peak_gpu_mem_gb']:.1f} GB")

    if not a.no_save:
        ckpt = out / "pretrained_model"
        policy.save_pretrained(ckpt)
        pre.save_pretrained(ckpt)
        post.save_pretrained(ckpt)
        print(f"[dp] saved {ckpt}: {sorted(f.name for f in ckpt.iterdir())}")
        loaded = DpIphumiPolicy.from_pretrained(ckpt).to(a.device)
        pre2, post2 = make_pre_post_processors(
            loaded.config, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": a.device}}
        )
        print(f"[dp] loaded preprocessor: {[type(s).__name__ for s in pre2.steps]}")
        same_pre = torch.allclose(pre2(to_device(first, a.device))["action"], fixed["action"], atol=1e-6)
        sd1, sd2 = policy.state_dict(), loaded.state_dict()
        same_w = all(torch.equal(sd1[k].cpu(), sd2[k].cpu()) for k in sd1)
        loss_loaded = fixed_loss(loaded, fixed)
        print(f"[dp] LOAD CHECK: weights equal {same_w}, preprocessor output equal {same_pre}, "
              f"fixed-batch loss {loss_loaded:.4f} vs {loss_after:.4f}")
        summary.update(load_weights_equal=same_w, load_pre_equal=same_pre, load_fixed_loss=loss_loaded)
        assert same_w and same_pre and abs(loss_loaded - loss_after) < 1e-4
    summary["wall_s"] = time.perf_counter() - t_start
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[dp] SUMMARY {json.dumps(summary)}")


if __name__ == "__main__":
    main()
