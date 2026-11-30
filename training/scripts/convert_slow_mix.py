"""The same demos at three speeds in one LeRobot dataset, every episode labelled 20 Hz.

The recordings are 60 Hz. 02_convert.py keeps every 3rd frame and labels it 20 Hz (stride 3, real speed).
Keeping every 2nd frame (stride 2) or every frame (stride 1) under the same 20 Hz label plays the same demo
at 0.67x or 0.33x speed. The robot moves at about 0.33-0.5x demo speed in the final descent, so the slow
copies show the policy states like the ones it is really in. It sees its own speed in observation.state
(the pose change since the last tick), so it can learn to keep going at that speed.

Episodes, in this order:
  1. every original (stride 3) episode of the source dataset except the held-out ones
  2. stride-2 copies of --n-stride2 training demos, picked at random (--seed)
  3. stride-1 copies of --n-stride1 other training demos (no demo gets both)
  4. the --n-heldout held-out originals: the source dataset's last ones, unchanged and last here too, so
     lerobot-train's eval_split holds out exactly them. No slow copy of a held-out demo exists.

meta/stats.json is a copy of the source dataset's (not recomputed), so a policy trained on the source keeps
its exact action scaling. LeRobot's own stats for this dataset are kept in meta/stats_absolute.json.
meta/iphumi.json has demo_by_episode for every episode (the depth policy looks up each episode's intrinsics).

Run:
    python scripts/convert_slow_mix.py --zarr data/zarr/replay_buffer_tape-bowl-v3.zarr.zip \
        --demos-dir data/iphumi/sessions/tape-bowl-v3/demos --source data/lerobot/tape-bowl-v3 \
        --out data/lerobot/tape-bowl-v3-slow --repo-id local/iphumi-tape-bowl-v3-slow
    add --plan-only to print the episode plan and frame counts without writing anything.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np

from iphumi_vla.data.convert import SOURCE_HZ, add_episode, create_dataset, kept_segments, open_zarr, write_sidecar

SOURCE_STRIDE = 3
FPS = SOURCE_HZ // SOURCE_STRIDE  # 20: the label of every episode, whatever its stride


def source_episodes(source: Path) -> tuple[list[str], list[int]]:
    """Recording name and length of each episode of the source dataset, in episode order."""
    import pandas as pd

    names = json.loads((source / "meta/iphumi.json").read_text())["demo_by_episode"]
    episodes = pd.concat(pd.read_parquet(f) for f in sorted((source / "meta/episodes").glob("*/*.parquet")))
    lengths = episodes.sort_values("episode_index")["length"].tolist()
    assert len(names) == len(lengths), "meta/iphumi.json and meta/episodes disagree on the number of episodes"
    return names, lengths


def make_plan(n_source: int, n_heldout: int, n_stride2: int, n_stride1: int, seed: int) -> list[tuple[int, int]]:
    """(source episode index, stride) for every new episode, in order."""
    train = list(range(n_source - n_heldout))
    heldout = list(range(n_source - n_heldout, n_source))
    if n_stride2 + n_stride1 > len(train):
        raise ValueError(f"{n_stride2} + {n_stride1} slow copies but only {len(train)} training demos")
    picked = np.random.default_rng(seed).permutation(train)
    stride2, stride1 = sorted(picked[:n_stride2].tolist()), sorted(picked[n_stride2 : n_stride2 + n_stride1].tolist())
    return [(i, 3) for i in train] + [(i, 2) for i in stride2] + [(i, 1) for i in stride1] + [(i, 3) for i in heldout]


def print_plan(plan: list[tuple[int, int]], segment_frames: list[int], source_frames: int) -> dict:
    """Frames per speed and their shares; segment_frames[i] = 60 Hz frames of source episode i."""
    frames = {s: 0 for s in (3, 2, 1)}
    episodes = {s: 0 for s in (3, 2, 1)}
    for i, s in plan:
        frames[s] += math.ceil(segment_frames[i] / s)
        episodes[s] += 1
    total = sum(frames.values())
    speed = {3: "1.00x", 2: "0.67x", 1: "0.33x"}
    for s in (3, 2, 1):
        print(f"[slow-mix] stride {s} ({speed[s]}): {episodes[s]:4d} episodes {frames[s]:7d} frames "
              f"{100 * frames[s] / total:5.1f}%")
    print(f"[slow-mix] total {len(plan)} episodes, {total} frames = {total / source_frames:.2f}x the source")
    return {"frames_by_stride": frames, "episodes_by_stride": episodes, "total_frames": total}


def eval_split_for(n_episodes: int, n_heldout: int) -> float:
    """A short decimal eval_split with ceil(n_episodes * eval_split) == n_heldout, as LeRobot computes it."""
    for digits in range(2, 10):
        x = math.floor(n_heldout / n_episodes * 10**digits) / 10**digits
        if x > 0 and math.ceil(n_episodes * x) == n_heldout:
            return x
    raise ValueError(f"no eval_split gives exactly {n_heldout} of {n_episodes} episodes")


def build(a: argparse.Namespace) -> None:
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

    plan = make_plan(len(segments), a.n_heldout, a.n_stride2, a.n_stride1, a.seed)
    summary = print_plan(plan, [s.end - s.start for s in segments], sum(lengths))
    eval_split = eval_split_for(len(plan), a.n_heldout)
    print(f"[slow-mix] eval_split={eval_split} holds out the last {math.ceil(len(plan) * eval_split)} episodes")
    if a.plan_only:
        return

    ds = create_dataset(data, a.side, out, a.repo_id, FPS, (a.depth_min, a.depth_max))
    for k, (i, stride) in enumerate(plan):
        n = add_episode(ds, data, a.side, segments[i], stride)
        if k % 10 == 0 or k == len(plan) - 1:
            print(f"[slow-mix] episode {k + 1}/{len(plan)}: source {i} stride {stride}, {n} frames", flush=True)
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
            "slow_mix": {"seed": a.seed, "n_heldout": a.n_heldout, "eval_split": eval_split, **summary},
        },
    )
    shutil.move(out / "meta/stats.json", out / "meta/stats_absolute.json")
    shutil.copyfile(source / "meta/stats.json", out / "meta/stats.json")
    print(f"[slow-mix] wrote {out}; meta/stats.json copied from {source}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zarr", required=True, help="iPhUMI dataset .zarr.zip the source was converted from")
    p.add_argument("--demos-dir", required=True, help="<session>/demos, for meta/iphumi.json")
    p.add_argument("--source", required=True, help="the stride-3 LeRobot dataset made by 02_convert.py")
    p.add_argument("--out", required=True, help="new output folder")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--n-heldout", type=int, default=22, help="the source's last episodes, held out for eval")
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
