"""The demos at three speeds in one LeRobot dataset, every 10th demo held out, every episode labelled 20 Hz.

The recordings are 60 Hz. 02_convert.py keeps every 3rd frame and labels it 20 Hz (stride 3, real speed).
Keeping every 2nd frame (stride 2) or every frame (stride 1) under the same 20 Hz label plays the same demo
at 0.67x or 0.33x speed (see convert_slow_mix.py).

Episodes, in this order:
  1. train_1x       every training demo at real speed, identical to the source's episode
  2. train_0.67x    0.67x copies of --n-stride2 training demos, picked at random (--seed)
  3. train_0.33x    0.33x copies of --n-stride1 other training demos (no demo gets both)
  4. heldout_1x     the held-out demos (source episodes 0, N, 2N, ... with --heldout-every N) at real speed
  5. heldout_0.33x  the same held-out demos at 0.33x
Blocks 4 and 5 are the last 2 * (number held out) episodes, so lerobot-train's eval_split holds out exactly them.
No held-out demo is in blocks 1-3.

meta/stats.json is computed fresh on blocks 1-3 only (iphumi_vla.data.stats, as 03_compute_stats.py --episodes):
per-row action q01 / q99 and the state's stats with its q01 / q99. LeRobot's own stats are in
meta/stats_absolute.json. meta/iphumi.json has demo_by_episode for every episode (the depth policy looks up each
episode's intrinsics) and the block ranges under "speedmix".

Run:
    python scripts/convert_speedmix.py --zarr data/zarr/replay_buffer_tape-bowl-v3.zarr.zip \
        --demos-dir data/iphumi/sessions/tape-bowl-v3/demos --source data/lerobot/tape-bowl-v3 \
        --out data/lerobot/tape-bowl-v3-speedmix-every10 --repo-id local/iphumi-tape-bowl-v3-speedmix-every10
    add --plan-only to print the episode plan and frame counts without writing anything.
"""

from __future__ import annotations

import argparse
import math
import shutil
import time
from pathlib import Path

import numpy as np
from convert_slow_mix import FPS, SOURCE_STRIDE, eval_split_for, source_episodes

from iphumi_vla.data.convert import SOURCE_HZ, add_episode, create_dataset, kept_segments, open_zarr, write_sidecar
from iphumi_vla.data.stats import compute_stats

CHUNK_SIZE = 32  # --policy.chunk_size at training
SPEED = {3: "1x", 2: "0.67x", 1: "0.33x"}


def make_plan(n_source: int, heldout_every: int, n_stride2: int, n_stride1: int, seed: int):
    """(source episode index, stride) for every new episode, in order, each block's episode range, the held-out
    source episodes."""
    heldout = list(range(0, n_source, heldout_every))
    train = [i for i in range(n_source) if i not in set(heldout)]
    if n_stride2 + n_stride1 > len(train):
        raise ValueError(f"{n_stride2} + {n_stride1} slow copies but only {len(train)} training demos")
    picked = np.random.default_rng(seed).permutation(train)
    stride2, stride1 = sorted(picked[:n_stride2].tolist()), sorted(picked[n_stride2 : n_stride2 + n_stride1].tolist())
    parts = [
        ("train_1x", [(i, 3) for i in train]),
        ("train_0.67x", [(i, 2) for i in stride2]),
        ("train_0.33x", [(i, 1) for i in stride1]),
        ("heldout_1x", [(i, 3) for i in heldout]),
        ("heldout_0.33x", [(i, 1) for i in heldout]),
    ]
    plan, blocks = [], {}
    for name, eps in parts:
        blocks[name] = [len(plan), len(plan) + len(eps) - 1]
        plan += eps
    return plan, blocks, heldout


def build(a: argparse.Namespace) -> None:
    t0 = time.time()
    source, out = Path(a.source), Path(a.out)
    if out.resolve() == source.resolve():
        raise ValueError("--out must be a new folder, not the source dataset")
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new folder")

    root = open_zarr(a.zarr)
    data = root["data"]
    # the source's own conversion options (02_convert.py defaults), so its episodes come back exactly
    segments, _ = kept_segments(root, None, SOURCE_STRIDE, False, 32)
    names, lengths = source_episodes(source)
    if [s.episode_name for s in segments] != names or [len(range(s.start, s.end, SOURCE_STRIDE)) for s in segments] != lengths:
        raise ValueError(f"{source} does not match {a.zarr} converted with 02_convert.py's defaults")

    plan, blocks, heldout = make_plan(len(segments), a.heldout_every, a.n_stride2, a.n_stride1, a.seed)
    print(f"[speedmix] held out: source episodes {heldout}")
    frames = [len(range(segments[i].start, segments[i].end, s)) for i, s in plan]
    frames_by_block = {name: sum(frames[lo : hi + 1]) for name, (lo, hi) in blocks.items()}
    n_train = sum(frames_by_block[k] for k in ("train_1x", "train_0.67x", "train_0.33x"))
    for name, (lo, hi) in blocks.items():
        share = f", {100 * frames_by_block[name] / n_train:5.1f}% of training frames" if name.startswith("train") else ""
        print(f"[speedmix] {name:13s}: episodes {lo}-{hi} ({hi - lo + 1}), {frames_by_block[name]} frames{share}")
    total = sum(frames)
    print(f"[speedmix] total {len(plan)} episodes, {total} frames = {total / sum(lengths):.2f}x the source")
    n_eval = blocks["heldout_0.33x"][1] - blocks["heldout_1x"][0] + 1
    eval_split = eval_split_for(len(plan), n_eval)
    print(f"[speedmix] eval_split={eval_split} holds out the last {math.ceil(len(plan) * eval_split)} episodes "
          f"(both held-out blocks)")
    if a.plan_only:
        return

    ds = create_dataset(data, a.side, out, a.repo_id, FPS, (a.depth_min, a.depth_max))
    for k, (i, stride) in enumerate(plan):
        n = add_episode(ds, data, a.side, segments[i], stride)
        if k % 10 == 0 or k == len(plan) - 1:
            print(f"[speedmix] episode {k + 1}/{len(plan)}: source {i} stride {stride}, {n} frames, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    ds.finalize()

    depth_hw = tuple(data[f"camera_{a.side}_depth"].shape[1:3])
    write_sidecar(
        out, Path(a.demos_dir), a.side, [names[i] for i, _ in plan], depth_hw, tuple(a.main_hw),
        {
            "source_zarr": str(Path(a.zarr).resolve()),
            "source_hz": SOURCE_HZ,
            "stride_by_episode": [s for _, s in plan],
            "source_dataset": str(source.resolve()),
            "source_episode_by_episode": [i for i, _ in plan],
            "speedmix": {
                "seed": a.seed,
                "heldout_every": a.heldout_every,
                "n_heldout": len(heldout),
                "heldout_source_episodes": heldout,
                "episode_blocks": blocks,
                "frames_by_block": frames_by_block,
                "eval_split": eval_split,
                "total_frames": total,
            },
        },
    )
    shutil.move(out / "meta/stats.json", out / "meta/stats_absolute.json")
    lo, hi = blocks["train_1x"][0], blocks["train_0.33x"][1]
    compute_stats(out, CHUNK_SIZE, list(range(lo, hi + 1)))
    print(f"[speedmix] wrote {out} in {(time.time() - t0) / 60:.1f} min; meta/stats.json from episodes {lo}-{hi}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zarr", required=True, help="iPhUMI dataset .zarr.zip the source was converted from")
    p.add_argument("--demos-dir", required=True, help="<session>/demos, for meta/iphumi.json")
    p.add_argument("--source", required=True, help="the stride-3 LeRobot dataset made by 02_convert.py")
    p.add_argument("--out", required=True, help="new output folder")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--heldout-every", type=int, default=10, help="hold out source episodes 0, N, 2N, ...")
    p.add_argument("--n-stride2", type=int, default=44, help="training demos that get a 0.67x copy")
    p.add_argument("--n-stride1", type=int, default=44, help="other training demos that get a 0.33x copy")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--side", default="right")
    p.add_argument("--depth-min", type=float, default=0.05)
    p.add_argument("--depth-max", type=float, default=3.0)
    p.add_argument("--main-hw", type=int, nargs=2, default=[1440, 1920], metavar=("H", "W"))
    p.add_argument("--plan-only", action="store_true")
    build(p.parse_args(argv))


if __name__ == "__main__":
    main()
