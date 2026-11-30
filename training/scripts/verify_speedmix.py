"""Checks of the speed-mix dataset made by convert_speedmix.py against its source dataset and the recordings.

  counts   episodes and frames per block, the training frames' shares per speed
  speed    per-tick motion of each slowed episode against its real-speed original (0.67 / 0.33 expected); every
           real-speed copy identical to the source episode; the slowed episodes' actions on the shared 60 Hz ticks
           identical to the original's
  heldout  no held-out recording in the training blocks; block contents and order; meta/iphumi.json for every
           episode; eval_split; features, fps, task
  stats    meta/stats.json equal to a fresh computation on the training blocks (and different from one that includes
           the held-out blocks); how its scaling compares with the source's and the 0.33x dataset's
  decode   every frame of every video through LeRobot's decoder (depth in metres), compared with the zarr (every
           real-speed episode and every 10th other one), and a few frames with the raw recordings (verify_slow033.py)
  load     LeRobotDataset with the training delta_timestamps (chunk 32) at the start, middle and end of every
           episode (verify_slow033.py)

Run:
    python scripts/verify_speedmix.py --root data/lerobot/tape-bowl-v3-speedmix-every10 \
        --source data/lerobot/tape-bowl-v3 --zarr data/zarr/replay_buffer_tape-bowl-v3.zarr.zip \
        --demos-dir data/iphumi/sessions/tape-bowl-v3/demos --out-dir outputs/speedmix_every10
    add --only <check> [<check> ...] to run some of them.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from convert_speedmix import CHUNK_SIZE, make_plan
from verify_slow033 import decode, episodes_meta, load, lowdim

CHECKS = ["counts", "speed", "heldout", "stats", "decode", "load"]
TRAIN_BLOCKS = ("train_1x", "train_0.67x", "train_0.33x")


class Ctx:
    def __init__(self, a):
        self.a = a
        self.root, self.source = Path(a.root), Path(a.source)
        self.side = json.loads((self.root / "meta/iphumi.json").read_text())
        self.src_side = json.loads((self.source / "meta/iphumi.json").read_text())
        self.mix = self.side["speedmix"]
        self.blocks = {k: list(range(lo, hi + 1)) for k, (lo, hi) in self.mix["episode_blocks"].items()}
        self.train_eps = [e for k in TRAIN_BLOCKS for e in self.blocks[k]]
        self.stride = self.side["stride_by_episode"]
        self.src_ep = self.side["source_episode_by_episode"]
        self._new = self._old = None

    @property
    def new(self):
        if self._new is None:
            self._new = lowdim(self.root)
        return self._new

    @property
    def old(self):
        if self._old is None:
            self._old = lowdim(self.source)
        return self._old


def counts(c: Ctx) -> dict:
    meta, src_meta = episodes_meta(c.root), episodes_meta(c.source)
    info = json.loads((c.root / "meta/info.json").read_text())
    out = {"episodes": int(info["total_episodes"]), "frames": int(info["total_frames"]),
           "source_episodes": len(src_meta), "source_frames": int(src_meta["length"].sum())}
    n_train = int(meta["length"].iloc[c.train_eps].sum())
    for name, eps in c.blocks.items():
        n = int(meta["length"].iloc[eps].sum())
        out[name] = {"episodes": f"{eps[0]}-{eps[-1]} ({len(eps)})", "frames": n}
        if name in TRAIN_BLOCKS:
            out[name]["share_of_training_frames_pct"] = round(100 * n / n_train, 1)
    out["training_frames"] = n_train
    out["heldout_frames"] = out["frames"] - n_train
    out["ratio_to_source_frames"] = round(out["frames"] / out["source_frames"], 3)
    out["frames_by_block_match_iphumi_json"] = {k: v["frames"] for k, v in out.items() if k in c.blocks} == c.mix["frames_by_block"]
    assert out["episodes"] == len(c.stride) == sum(len(v) for v in c.blocks.values())
    assert out["frames"] == int(meta["length"].sum()) == c.mix["total_frames"]
    return out


def speed(c: Ctx) -> dict:
    ratios = {1: [], 2: []}
    shared_equal = {1: 0, 2: 0}
    exact_1x = {"train_1x": 0, "heldout_1x": 0}
    for e, (i, s) in enumerate(zip(c.src_ep, c.stride)):
        new, old = c.new[e], c.old[i]
        if s == 3:
            block = "train_1x" if e in c.blocks["train_1x"] else "heldout_1x"
            if all(np.array_equal(new[k], old[k]) for k in ("action", "state", "frame_index", "timestamp")):
                exact_1x[block] += 1
            continue
        step_new = np.linalg.norm(np.diff(new["action"][:, :3], axis=0), axis=1)
        step_old = np.linalg.norm(np.diff(old["action"][:, :3], axis=0), axis=1)
        ratios[s].append(np.median(step_new) / np.median(step_old))
        # 60 Hz ticks both copies keep: every lcm(s, 3) ticks
        lcm = s * 3 // math.gcd(s, 3)
        a, b = new["action"][:: lcm // s], old["action"][:: lcm // 3]
        n = min(len(a), len(b))
        if n >= len(b) - 1 and np.array_equal(a[:n], b[:n]):
            shared_equal[s] += 1
    return {
        "median_per_tick_motion_ratio_0.67x_to_1x": round(float(np.median(ratios[2])), 4),
        "ratio_0.67x_5th_95th_percentile": np.percentile(ratios[2], [5, 95]).round(4).tolist(),
        "median_per_tick_motion_ratio_0.33x_to_1x": round(float(np.median(ratios[1])), 4),
        "ratio_0.33x_5th_95th_percentile": np.percentile(ratios[1], [5, 95]).round(4).tolist(),
        "train_1x_episodes_identical_to_source": f"{exact_1x['train_1x']}/{len(c.blocks['train_1x'])}",
        "heldout_1x_episodes_identical_to_source": f"{exact_1x['heldout_1x']}/{len(c.blocks['heldout_1x'])}",
        "0.67x_episodes_equal_to_original_on_shared_ticks": f"{shared_equal[2]}/{len(ratios[2])}",
        "0.33x_episodes_equal_to_original_on_shared_ticks": f"{shared_equal[1]}/{len(ratios[1])}",
    }


def heldout(c: Ctx) -> dict:
    names = c.side["demo_by_episode"]
    src_names = c.src_side["demo_by_episode"]
    n_src = len(src_names)
    plan, blocks, held_ep = make_plan(n_src, c.mix["heldout_every"], len(c.blocks["train_0.67x"]),
                                      len(c.blocks["train_0.33x"]), c.mix["seed"])
    train_ep = [i for i in range(n_src) if i not in set(held_ep)]
    held_names = {src_names[i] for i in held_ep}
    train_names = [names[e] for e in c.train_eps]
    src_of = lambda k: [c.src_ep[e] for e in c.blocks[k]]  # noqa: E731
    out = {
        "heldout_source_episodes": held_ep,
        "heldout_source_episodes_match_iphumi_json": held_ep == c.mix["heldout_source_episodes"],
        "heldout_recordings_in_training_blocks": len(held_names & set(train_names)),
        "heldout_source_episodes_in_training_blocks": len(set(held_ep) & {c.src_ep[e] for e in c.train_eps}),
        "distinct_recordings_in_training_blocks": len(set(train_names)),
        "plan_rebuilt_from_seed_equals_dataset": [i for i, _ in plan] == c.src_ep and [s for _, s in plan] == c.stride
        and blocks == c.mix["episode_blocks"],
        "train_1x_is_source_non_heldout_in_order": src_of("train_1x") == train_ep,
        "slowed_copies_disjoint": not set(src_of("train_0.67x")) & set(src_of("train_0.33x")),
        "slowed_copies_are_training_demos": set(src_of("train_0.67x")) | set(src_of("train_0.33x")) <= set(train_ep),
        "heldout_1x_is_heldout_in_order": src_of("heldout_1x") == held_ep,
        "heldout_0.33x_is_heldout_in_order": src_of("heldout_0.33x") == held_ep,
        "heldout_blocks_are_last": c.blocks["heldout_1x"][0] == len(c.train_eps)
        and c.blocks["heldout_0.33x"][-1] == len(names) - 1,
        "strides_by_block": {k: sorted({c.stride[e] for e in v}) for k, v in c.blocks.items()},
        "demo_by_episode_length": len(names),
        "demo_by_episode_is_source_name_for_every_episode": all(names[e] == src_names[i] for e, i in enumerate(c.src_ep)),
        "every_episode_has_K_depth_by_demo": all(n in c.side["K_depth_by_demo"] for n in names),
    }
    same = {}
    for k in ("side", "depth_hw", "main_hw", "K_depth", "K_main", "K_depth_by_demo", "tcp_pose_in_arkit_frame",
              "source_zarr", "source_hz"):
        same[k] = c.side[k] == c.src_side[k]
    out["iphumi_json_fields_equal_to_source"] = same
    ev = c.mix["eval_split"]
    n = len(names)
    tasks = episodes_meta(c.root)["tasks"].apply(lambda x: tuple(x)).unique().tolist()
    # LeRobot's split (datasets/factory.py): per task, the last ceil(n * eval_split) episodes
    n_eval = math.ceil(n * ev)
    out["eval_split"] = ev
    out["eval_split_holds_out_episodes"] = f"{n - n_eval}-{n - 1} ({n_eval})"
    out["eval_split_holds_out_exactly_the_heldout_blocks"] = (
        len(tasks) == 1 and list(range(n - n_eval, n)) == c.blocks["heldout_1x"] + c.blocks["heldout_0.33x"])
    i_new, i_src = (json.loads((r / "meta/info.json").read_text()) for r in (c.root, c.source))
    out["features_equal_to_source"] = i_new["features"] == i_src["features"]
    out["fps"] = [i_new["fps"], i_src["fps"]]
    t_new, t_src = (pd.read_parquet(r / "meta/tasks.parquet") for r in (c.root, c.source))
    out["tasks"] = [list(t_new.index), list(t_src.index)]
    out["task_strings_of_episodes"] = [list(x) for x in tasks]
    out["stats_absolute_json_present"] = (c.root / "meta/stats_absolute.json").exists()
    return out


def stats(c: Ctx) -> dict:
    from iphumi_vla.data.stats import load_lowdim, load_state, per_row_quantiles, valid_chunk_starts
    from iphumi_vla.steps import PER_ROW_KEYS, STATE_SCALING_KEYS

    saved = json.loads((c.root / "meta/stats.json").read_text())
    action, ep = load_lowdim(c.root)
    state, _ = load_state(c.root)
    starts = valid_chunk_starts(ep, CHUNK_SIZE)

    def fresh(episodes):
        s = starts[np.isin(ep[starts], episodes)]
        q = per_row_quantiles(action, s, CHUNK_SIZE)
        sq = np.quantile(state[np.isin(ep, episodes)], [0.01, 0.99], axis=0)
        return q, sq, len(s)

    q, sq, n_chunks = fresh(c.train_eps)
    q_all, sq_all, _ = fresh(list(range(len(c.stride))))
    a, st = saved["action"], saved["observation.state"]
    close = lambda x, y: bool(np.allclose(np.asarray(x), np.asarray(y), rtol=1e-6, atol=1e-9))  # noqa: E731
    out = {
        "training_chunks": n_chunks,
        "per_row_q01_q99_equal_fresh_training_blocks": all(close(a[k], q[k]) for k in PER_ROW_KEYS),
        "state_q01_q99_equal_fresh_training_blocks": all(close(st[k], v) for k, v in zip(STATE_SCALING_KEYS, sq)),
        "per_row_differs_from_one_with_heldout": not all(close(a[k], q_all[k]) for k in PER_ROW_KEYS),
        "state_q01_q99_differs_from_one_with_heldout": not all(close(st[k], v) for k, v in zip(STATE_SCALING_KEYS, sq_all)),
        "state_count": int(np.asarray(st["count"]).ravel()[0]) if "count" in st else None,
        "training_frames": int(np.isin(ep, c.train_eps).sum()),
        "keys": {"action": sorted(a), "observation.state": sorted(st)},
    }
    # one scaled unit (half the q01..q99 range) of the last row and of the state, mm, against the other datasets
    def units(path):
        s = json.loads(Path(path).read_text())
        half = (np.asarray(s["action"]["per_row_q99"]) - np.asarray(s["action"]["per_row_q01"])) / 2
        out = {"action_row31_xyz_mm": (1000 * half[31, :3]).round(1).tolist(),
               "action_row8_xyz_mm": (1000 * half[8, :3]).round(1).tolist()}
        st = s["observation.state"]
        if "scaling_q99" in st:  # absent from stats made before the state scaling existed
            out["state_motion_xyz_mm"] = (1000 * (np.asarray(st["scaling_q99"]) - np.asarray(st["scaling_q01"]))[:3] / 2).round(3).tolist()
        return out

    out["scaled_unit"] = {"this": units(c.root / "meta/stats.json")}
    for name in ("tape-bowl-v3", "tape-bowl-v3-slow033-every10"):
        p = c.root.parent / name / "meta/stats.json"
        if p.exists():
            out["scaled_unit"][name] = units(p)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--zarr", required=True)
    p.add_argument("--demos-dir", required=True)
    p.add_argument("--out-dir", default="outputs/speedmix_every10")
    p.add_argument("--only", nargs="+", choices=CHECKS, default=CHECKS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--compare-every", type=int, default=10, help="compare every n-th episode's frames with the zarr")
    a = p.parse_args(argv)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    c = Ctx(a)
    for name in a.only:
        t = time.time()
        res = globals()[name](c)
        print(f"[verify] {name} ({time.time() - t:.0f} s):\n{json.dumps(res, indent=2, default=str)}", flush=True)
        (Path(a.out_dir) / f"verify_{name}.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
