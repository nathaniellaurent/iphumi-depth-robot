"""The demos at 0.33x speed in one LeRobot dataset: every 60 Hz frame of each demo, labelled 20 Hz.

The recordings are 60 Hz. 02_convert.py keeps every 3rd frame and labels it 20 Hz (real speed). Keeping every
frame under the same 20 Hz label plays the demo at a third of its speed, so a 32-step action chunk spans
0.53 s of the demo instead of 1.6 s.

Episodes, in this order:
  1. the training demos, at 0.33x, in source order
  2. the held-out demos, at 0.33x
  3. the same held-out demos at real speed, identical to the source's episodes
The held-out demos are the source dataset's last --n-heldout episodes, or with --heldout-every N its episodes
0, N, 2N, ... Blocks 2 and 3 are the last 2 * (number held out) episodes, so lerobot-train's eval_split holds out
exactly them. No held-out demo is in block 1.

meta/stats.json is a copy of the source dataset's (not recomputed), so a policy trained on the source keeps
its exact action scaling. With --heldout-every it is instead computed fresh on block 1 only
(iphumi_vla.data.stats, as 03_compute_stats.py --episodes), for a model trained from scratch on this dataset.
LeRobot's own stats for this dataset are kept in meta/stats_absolute.json either way.
meta/iphumi.json has demo_by_episode for every episode (the depth policy looks up each episode's intrinsics).

Run:
    python scripts/convert_slow033.py --zarr data/zarr/replay_buffer_tape-bowl-v3.zarr.zip \
        --demos-dir data/iphumi/sessions/tape-bowl-v3/demos --source data/lerobot/tape-bowl-v3 \
        --out data/lerobot/tape-bowl-v3-slow033 --repo-id local/iphumi-tape-bowl-v3-slow033
    add --plan-only to print the episode plan and frame counts without writing anything.
Every 10th demo held out, fresh stats:
    python scripts/convert_slow033.py ... --out data/lerobot/tape-bowl-v3-slow033-every10 \
        --repo-id local/iphumi-tape-bowl-v3-slow033-every10 --heldout-every 10
"""

from __future__ import annotations

import argparse
import math
import shutil
import time
from pathlib import Path

from convert_slow_mix import FPS, SOURCE_STRIDE, eval_split_for, source_episodes

from iphumi_vla.data.convert import SOURCE_HZ, add_episode, create_dataset, kept_segments, open_zarr, write_sidecar
from iphumi_vla.data.stats import compute_stats

CHUNK_SIZE = 32  # --policy.chunk_size at training


def make_plan(n_source: int, n_heldout: int, heldout_every: int = 0) -> tuple[list[tuple[int, int]], dict, list[int]]:
    """(source episode index, stride) for every new episode, in order, each block's episode range, the held-out
    source episodes."""
    if heldout_every > 0:
        heldout = list(range(0, n_source, heldout_every))
    else:
        heldout = list(range(n_source - n_heldout, n_source))
    train = [i for i in range(n_source) if i not in set(heldout)]
    n_heldout = len(heldout)
    plan = [(i, 1) for i in train] + [(i, 1) for i in heldout] + [(i, SOURCE_STRIDE) for i in heldout]
    n_train = len(train)
    blocks = {
        "train_0.33x": [0, n_train - 1],
        "heldout_0.33x": [n_train, n_train + n_heldout - 1],
        "heldout_1x": [n_train + n_heldout, n_train + 2 * n_heldout - 1],
    }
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

    plan, blocks, heldout = make_plan(len(segments), a.n_heldout, a.heldout_every)
    n_heldout = len(heldout)
    print(f"[slow033] held out: source episodes {heldout}")
    frames = [len(range(segments[i].start, segments[i].end, s)) for i, s in plan]
    for name, (lo, hi) in blocks.items():
        print(f"[slow033] {name}: episodes {lo}-{hi} ({hi - lo + 1}), {sum(frames[lo : hi + 1])} frames")
    total = sum(frames)
    print(f"[slow033] total {len(plan)} episodes, {total} frames = {total / sum(lengths):.2f}x the source")
    eval_split = eval_split_for(len(plan), 2 * n_heldout)
    eval_split_1x_only = eval_split_for(len(plan), n_heldout)
    print(f"[slow033] eval_split={eval_split} holds out the last {math.ceil(len(plan) * eval_split)} episodes "
          f"(both held-out blocks); {eval_split_1x_only} would hold out only the last {n_heldout}")
    if a.plan_only:
        return

    ds = create_dataset(data, a.side, out, a.repo_id, FPS, (a.depth_min, a.depth_max))
    for k, (i, stride) in enumerate(plan):
        n = add_episode(ds, data, a.side, segments[i], stride)
        if k % 10 == 0 or k == len(plan) - 1:
            print(f"[slow033] episode {k + 1}/{len(plan)}: source {i} stride {stride}, {n} frames, "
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
            "slow033": {
                "n_heldout": n_heldout,
                "heldout_source_episodes": heldout,
                "episode_blocks": blocks,
                "eval_split": eval_split,
                "total_frames": total,
            },
        },
    )
    shutil.move(out / "meta/stats.json", out / "meta/stats_absolute.json")
    if a.heldout_every > 0:
        lo, hi = blocks["train_0.33x"]
        compute_stats(out, CHUNK_SIZE, list(range(lo, hi + 1)))
        print(f"[slow033] wrote {out} in {(time.time() - t0) / 60:.1f} min; meta/stats.json from episodes {lo}-{hi}")
        return
    shutil.copyfile(source / "meta/stats.json", out / "meta/stats.json")
    print(f"[slow033] wrote {out} in {(time.time() - t0) / 60:.1f} min; meta/stats.json copied from {source}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zarr", required=True, help="iPhUMI dataset .zarr.zip the source was converted from")
    p.add_argument("--demos-dir", required=True, help="<session>/demos, for meta/iphumi.json")
    p.add_argument("--source", required=True, help="the stride-3 LeRobot dataset made by 02_convert.py")
    p.add_argument("--out", required=True, help="new output folder")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--n-heldout", type=int, default=22, help="the source's last episodes, held out for eval")
    p.add_argument("--heldout-every", type=int, default=0,
                   help="hold out source episodes 0, N, 2N, ... instead (overrides --n-heldout) and compute fresh stats")
    p.add_argument("--side", default="right")
    p.add_argument("--depth-min", type=float, default=0.05)
    p.add_argument("--depth-max", type=float, default=3.0)
    p.add_argument("--main-hw", type=int, nargs=2, default=[1440, 1920], metavar=("H", "W"))
    p.add_argument("--plan-only", action="store_true")
    build(p.parse_args(argv))


if __name__ == "__main__":
    main()
