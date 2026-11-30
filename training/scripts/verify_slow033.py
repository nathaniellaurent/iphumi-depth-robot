"""Checks of the 0.33x dataset made by convert_slow033.py (with or without --heldout-every) against its source
dataset and the recordings.

  counts      episodes and frames per block, against the source
  speed       per-tick motion of each 0.33x episode against its real-speed original; the real-speed held-out
              copies equal the originals; every 3rd step of a 0.33x episode equals the original's step
  chunks      real time a 32-step chunk spans; at the grasp, the hand's height above its lowest point when the
              close first enters a 32-step chunk, at real speed and at 0.33x
  heldout     no held-out recording in the training block; meta/iphumi.json, stats, features, task
  decode      every frame of every video through LeRobot's decoder (depth in metres), compared with the zarr,
              and a few frames compared with the raw recordings
  load        LeRobotDataset with the training delta_timestamps (chunk 32): items at the start, middle and end
              of every episode

Run:
    python scripts/verify_slow033.py --root data/lerobot/tape-bowl-v3-slow033 --source data/lerobot/tape-bowl-v3 \
        --zarr data/zarr/replay_buffer_tape-bowl-v3.zarr.zip --demos-dir data/iphumi/sessions/tape-bowl-v3/demos
    add --only <check> [<check> ...] to run some of them.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

from iphumi_vla.data.convert import kept_segments, open_zarr

CHECKS = ["counts", "speed", "chunks", "heldout", "stats", "decode", "load"]
CHUNK = 32


def lowdim(root: Path) -> dict[int, dict[str, np.ndarray]]:
    t = pads.dataset(root / "data", format="parquet").to_table(
        columns=["index", "episode_index", "frame_index", "timestamp", "action", "observation.state"]).sort_by("index")
    n = t.num_rows
    ep = np.asarray(t.column("episode_index"))
    cols = {
        "action": np.asarray(t.column("action").combine_chunks().flatten(), dtype=np.float32).reshape(n, -1),
        "state": np.asarray(t.column("observation.state").combine_chunks().flatten(), dtype=np.float32).reshape(n, -1),
        "frame_index": np.asarray(t.column("frame_index")),
        "timestamp": np.asarray(t.column("timestamp")),
    }
    out = {}
    for e in np.unique(ep):
        m = ep == e
        out[int(e)] = {k: v[m] for k, v in cols.items()}
    return out


def episodes_meta(root: Path) -> pd.DataFrame:
    return pd.concat(pd.read_parquet(f) for f in sorted((root / "meta/episodes").glob("*/*.parquet"))).sort_values(
        "episode_index").reset_index(drop=True)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Ctx:
    def __init__(self, a):
        self.a = a
        self.root, self.source = Path(a.root), Path(a.source)
        self.side = json.loads((self.root / "meta/iphumi.json").read_text())
        self.src_side = json.loads((self.source / "meta/iphumi.json").read_text())
        b = self.side["slow033"]["episode_blocks"]
        self.blocks = {k: list(range(lo, hi + 1)) for k, (lo, hi) in b.items()}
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
    for name, eps in c.blocks.items():
        out[name] = {"episodes": f"{eps[0]}-{eps[-1]} ({len(eps)})", "frames": int(meta["length"].iloc[eps].sum())}
    out["ratio_to_source_frames"] = round(out["frames"] / out["source_frames"], 3)
    n_slow = sum(out[k]["frames"] for k in ("train_0.33x", "heldout_0.33x"))
    out["ratio_0.33x_frames_to_source_frames"] = round(n_slow / out["source_frames"], 3)
    assert out["episodes"] == len(c.stride) == sum(len(v) for v in c.blocks.values())
    return out


def speed(c: Ctx) -> dict:
    ratios, exact_1x, every3rd_equal, n_slow = [], 0, 0, 0
    for e, (i, s) in enumerate(zip(c.src_ep, c.stride)):
        new, old = c.new[e], c.old[i]
        if s == 3:
            if np.array_equal(new["action"], old["action"]) and np.array_equal(new["state"], old["state"]):
                exact_1x += 1
            continue
        n_slow += 1
        step_new = np.linalg.norm(np.diff(new["action"][:, :3], axis=0), axis=1)
        step_old = np.linalg.norm(np.diff(old["action"][:, :3], axis=0), axis=1)
        ratios.append(np.median(step_new) / np.median(step_old))
        if np.array_equal(new["action"][::3], old["action"]):
            every3rd_equal += 1
    n_1x = c.stride.count(3)
    return {
        "median_per_tick_motion_ratio_0.33x_to_1x": round(float(np.median(ratios)), 4),
        "ratio_5th_95th_percentile": np.percentile(ratios, [5, 95]).round(4).tolist(),
        "1x_heldout_episodes_with_state_and_action_identical": f"{exact_1x}/{n_1x}",
        "0.33x_episodes_whose_every_3rd_action_equals_the_original": f"{every3rd_equal}/{n_slow}",
    }


def chunks(c: Ctx) -> dict:
    mod = load_module(Path(__file__).parent / "08b_demo_close_events.py", "close_events_08b")
    spans = {1: [], 3: []}
    for e, s in enumerate(c.stride):
        n = len(c.new[e]["action"])
        k = np.arange(n)
        steps = np.minimum(CHUNK, n - k)  # chunks near the end are cut by the episode end (padded)
        spans[s].append(steps * s / 60.0)
    span = {f"{'0.33x' if s == 1 else '1x'}": round(float(np.median(np.concatenate(v))), 4) for s, v in spans.items()}

    mod.FPS = 60.0  # 08b's time windows are in frames of this rate; the 0.33x episodes are 60 Hz ticks
    rows = []
    for e, (i, s) in enumerate(zip(c.src_ep, c.stride)):
        if s != 1:
            continue
        a = c.new[e]["action"].astype(np.float64)
        ev, _ = mod.close_events(a[:, 9], a[:, 1])
        grasp = [x for x in ev if x["carried"]]
        if not grasp:
            continue
        g = grasp[0]
        if g["t_closed"] < 0:
            continue
        # close start, found again here: 08b's half-close search can miss when the 60 Hz width lands just
        # between its two thresholds. Start = last frame, in the 3 s before the full close, still within 5% of
        # the travel from open, before the width first gets halfway closed.
        w = a[:, 9]
        lo_w, hi_w, tc = g["local_open_mm"] / 1000, g["local_closed_mm"] / 1000, g["t_closed"]
        tr = lo_w - hi_w
        a0 = max(0, tc - 180)
        t_half = a0 + int(np.argmax(w[a0 : tc + 1] < lo_w - 0.5 * tr))
        above = np.nonzero(w[a0 : t_half + 1] >= lo_w - 0.05 * tr)[0]
        t0 = a0 + int(above[-1]) if len(above) else a0
        bot = g["t_bottom"]
        y60, y20 = a[:, 1], c.old[i]["action"][:, 1].astype(np.float64)
        k_slow = max(0, t0 - (CHUNK - 1))  # first 0.33x chunk whose last step reaches the close start
        k_fast = max(0, math.ceil((t0 - 3 * (CHUNK - 1)) / 3))  # same for a real-speed chunk
        rows.append({
            "episode": e, "source_episode": i, "close_start_tick": t0, "half_close_tick": t_half, "bottom_tick": bot,
            "h_half_close_mm": 1000 * (y60[t_half] - y60[bot]), "start_at_window_edge": t0 == a0,
            "h_close_start_mm": 1000 * (y60[t0] - y60[bot]),
            "h_first_in_chunk_0.33x_mm": 1000 * (y60[k_slow] - y60[bot]),
            "h_first_in_chunk_1x_mm": 1000 * (y20[k_fast] - y60[bot]),
            "h_half_first_in_chunk_0.33x_mm": 1000 * (y60[max(0, t_half - (CHUNK - 1))] - y60[bot]),
            "h_half_first_in_chunk_1x_mm": 1000 * (y20[max(0, math.ceil((t_half - 3 * (CHUNK - 1)) / 3))] - y60[bot]),
            "lead_0.33x_s": (t0 - k_slow) / 60.0, "lead_1x_s": (t0 - 3 * k_fast) / 60.0,
            "cut_by_episode_start_0.33x": k_slow == 0, "cut_by_episode_start_1x": k_fast == 0,
        })
    df = pd.DataFrame(rows)
    df.to_csv(Path(c.a.out_dir) / "grasp_chunk_heights.csv", index=False)

    def q(col):
        return np.percentile(df[col], [25, 50, 75]).round(1).tolist()

    return {
        "median_real_time_span_of_a_32_step_chunk_s": span,
        "recordings_with_a_grasp_close_found": f"{len(df)}/{c.stride.count(1)}",
        "hand_height_above_lowest_point_at_close_start_mm_q25_50_75": q("h_close_start_mm"),
        "hand_height_above_lowest_point_at_half_close_mm_q25_50_75": q("h_half_close_mm"),
        "close_start_at_edge_of_its_3_s_window": int(df["start_at_window_edge"].sum()),
        "hand_height_above_lowest_point_when_close_first_in_chunk_1x_mm_q25_50_75": q("h_first_in_chunk_1x_mm"),
        "hand_height_above_lowest_point_when_close_first_in_chunk_0.33x_mm_q25_50_75": q("h_first_in_chunk_0.33x_mm"),
        "hand_height_above_lowest_point_when_half_close_first_in_chunk_1x_mm_q25_50_75": q("h_half_first_in_chunk_1x_mm"),
        "hand_height_above_lowest_point_when_half_close_first_in_chunk_0.33x_mm_q25_50_75": q("h_half_first_in_chunk_0.33x_mm"),
        "median_time_from_close_start_to_half_close_s": round(float(((df["half_close_tick"] - df["close_start_tick"]) / 60).median()), 3),
        "real_time_before_close_start_1x_s_median": round(float(df["lead_1x_s"].median()), 3),
        "real_time_before_close_start_0.33x_s_median": round(float(df["lead_0.33x_s"].median()), 3),
        "chunk_start_cut_by_episode_start_1x": int(df["cut_by_episode_start_1x"].sum()),
        "chunk_start_cut_by_episode_start_0.33x": int(df["cut_by_episode_start_0.33x"].sum()),
    }


def heldout(c: Ctx) -> dict:
    names = c.side["demo_by_episode"]
    src_names = c.src_side["demo_by_episode"]
    n_src = len(src_names)
    n_h = c.side["slow033"]["n_heldout"]
    held_ep = c.side["slow033"].get("heldout_source_episodes", list(range(n_src - n_h, n_src)))
    train_ep = [i for i in range(n_src) if i not in set(held_ep)]
    held_names = [src_names[i] for i in held_ep]
    held = set(held_names)
    train_names = [names[e] for e in c.blocks["train_0.33x"]]
    out = {
        "heldout_source_episodes": held_ep,
        "heldout_recordings_in_training_block": len(held & set(train_names)),
        "distinct_recordings_in_training_block": len(set(train_names)),
        "training_block_is_source_non_heldout_in_order": train_names == [src_names[i] for i in train_ep]
        and [c.src_ep[e] for e in c.blocks["train_0.33x"]] == train_ep,
        "block2_is_source_heldout_in_order": [names[e] for e in c.blocks["heldout_0.33x"]] == held_names
        and [c.src_ep[e] for e in c.blocks["heldout_0.33x"]] == held_ep,
        "block3_is_source_heldout_in_order": [names[e] for e in c.blocks["heldout_1x"]] == held_names
        and [c.src_ep[e] for e in c.blocks["heldout_1x"]] == held_ep,
        "strides_by_block": {k: sorted({c.stride[e] for e in v}) for k, v in c.blocks.items()},
        "demo_by_episode_length": len(names),
    }
    same = {}
    for k in ("side", "depth_hw", "main_hw", "K_depth", "K_main", "K_depth_by_demo", "tcp_pose_in_arkit_frame", "source_zarr", "source_hz"):
        same[k] = c.side[k] == c.src_side[k]
    out["iphumi_json_fields_equal_to_source"] = same
    out["every_episode_has_K_depth_by_demo"] = all(n in c.side["K_depth_by_demo"] for n in names)
    # the training split LeRobot will make
    ev = c.side["slow033"]["eval_split"]
    n = len(names)
    n_eval = math.ceil(n * ev)
    out["eval_split"] = ev
    out["eval_split_holds_out_episodes"] = f"{n - n_eval}-{n - 1} ({n_eval})"
    out["eval_split_0.09_holds_out"] = math.ceil(n * 0.09)
    b = (c.root / "meta/stats.json").read_bytes() == (c.source / "meta/stats.json").read_bytes()
    out["stats_json_byte_identical_to_source"] = b  # expected only without --heldout-every (fresh stats then)
    out["stats_absolute_json_present"] = (c.root / "meta/stats_absolute.json").exists()
    i_new, i_src = (json.loads((r / "meta/info.json").read_text()) for r in (c.root, c.source))
    out["features_equal_to_source"] = i_new["features"] == i_src["features"]
    out["fps"] = [i_new["fps"], i_src["fps"]]
    t_new, t_src = (pd.read_parquet(r / "meta/tasks.parquet") for r in (c.root, c.source))
    out["tasks"] = [list(t_new.index), list(t_src.index)]
    tasks_per_ep = episodes_meta(c.root)["tasks"].apply(lambda x: tuple(x)).unique().tolist()
    out["task_strings_of_episodes"] = [list(x) for x in tasks_per_ep]
    return out


def stats(c: Ctx) -> dict:
    """How the copied (real-speed) action and state scaling sits on the 0.33x training data."""
    from iphumi_vla.data.stats import load_lowdim, per_row_quantiles, valid_chunk_starts

    action, ep = load_lowdim(c.root)
    train = np.isin(ep, c.blocks["train_0.33x"])
    starts = valid_chunk_starts(ep, CHUNK)
    starts = starts[train[starts]]
    q = per_row_quantiles(action, starts, CHUNK)
    keys = list(q)
    src = json.loads((c.source / "meta/stats.json").read_text())["action"]
    half_new = (np.asarray(q[keys[1]]) - np.asarray(q[keys[0]])) / 2
    half_src = (np.asarray(src[keys[1]]) - np.asarray(src[keys[0]])) / 2
    ratio = half_new[1:, :3] / half_src[1:, :3]  # rows 1.. (row 0 is the identity), x y z
    st = json.loads((c.source / "meta/stats.json").read_text())["observation.state"]
    s_new = np.concatenate([c.new[e]["state"][:, :3] for e in c.blocks["train_0.33x"]])
    st_ratio = (np.percentile(s_new, 99, axis=0) - np.percentile(s_new, 1, axis=0)) / (np.asarray(st["q99"][:3]) - np.asarray(st["q01"][:3]))
    s_old = np.concatenate([c.old[c.src_ep[e]]["state"][:, :3] for e in c.blocks["train_0.33x"]])
    like = (np.percentile(s_new, 99, axis=0) - np.percentile(s_new, 1, axis=0)) / (
        np.percentile(s_old, 99, axis=0) - np.percentile(s_old, 1, axis=0))
    return {
        "state_q01_q99_range_0.33x_over_same_episodes_at_1x_xyz": like.round(3).tolist(),
        "action_per_row_range_0.33x_over_copied_xyz_median_over_rows": np.median(ratio, axis=0).round(3).tolist(),
        "action_last_row_range_0.33x_over_copied_xyz": ratio[-1].round(3).tolist(),
        "state_q01_q99_range_0.33x_over_copied_xyz": st_ratio.round(3).tolist(),
    }


# ---------------------------------------------------------------- decoding


def _decode_episode(job):
    """Decode every frame of one episode from both videos with LeRobot; compare with the zarr rows it came from."""
    root, e, rows, compare = job
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.datasets.video_utils import decode_video_frames, dequantize_depth_frames, depth_encoder_configs

    meta = LeRobotDatasetMetadata("local/slow033", root=root)
    ep = meta.episodes[e]
    n = ep["length"]
    out = {"episode": e, "frames": n, "failures": 0, "errors": []}
    dec = {}
    for key in ("observation.images.wrist", "observation.depth.wrist"):
        path = Path(root) / meta.get_video_file_path(e, key)
        t0 = ep[f"videos/{key}/from_timestamp"]
        ts = [t0 + k / meta.fps for k in range(n)]
        is_depth = key in meta.depth_keys
        try:
            fr = []
            for lo in range(0, n, 128):  # bounded memory
                part = decode_video_frames(path, ts[lo : lo + 128], 1e-4, backend="pyav" if is_depth else None, is_depth=is_depth)
                fr.append(part)
            fr = torch.cat(fr)
            if fr.shape[0] != n:
                raise RuntimeError(f"{key}: {fr.shape[0]} frames for {n}")
            if is_depth:
                fr = dequantize_depth_frames(fr, depth_encoder_configs(meta)[key], "m")
            dec[key] = fr.numpy()
        except Exception as ex:  # count, keep going
            out["failures"] += n
            out["errors"].append(f"{key}: {type(ex).__name__}: {str(ex)[:200]}")
    if compare and len(dec) == 2:
        z = open_zarr(compare)["data"]
        d_ref = np.nan_to_num(z["camera_right_depth"].get_orthogonal_selection((rows,)).astype(np.float32))[..., 0]
        d = dec["observation.depth.wrist"][:, 0]
        valid = (d_ref >= 0.05) & (d_ref <= 3.0)
        rel = np.abs(d - d_ref)[valid] / d_ref[valid]
        out["depth_rel_err_p99"] = float(np.percentile(rel, 99))
        out["depth_rel_err_max"] = float(rel.max())
        rgb = dec["observation.images.wrist"]
        rgb = (rgb * 255).round() if rgb.dtype != np.uint8 else rgb.astype(np.float32)
        rgb = rgb.transpose(0, 2, 3, 1)
        r_ref = z["camera_right_main_rgb"].get_orthogonal_selection((rows,)).astype(np.float32)
        mse = ((rgb - r_ref) ** 2).mean(axis=(1, 2, 3))
        out["rgb_psnr_median"] = float(np.median(10 * np.log10(255**2 / np.maximum(mse, 1e-9))))
        out["rgb_psnr_min"] = float(np.min(10 * np.log10(255**2 / np.maximum(mse, 1e-9))))
        # alignment: each decoded frame is closer to its own zarr row than to the rows 1 tick before / after
        # (skipping ticks where the camera frame repeats, which are identical by construction)
        diff_next = ((r_ref[1:] - r_ref[:-1]) ** 2).mean(axis=(1, 2, 3)) > 0
        own = mse[1:][diff_next]
        prev = ((rgb[1:] - r_ref[:-1]) ** 2).mean(axis=(1, 2, 3))[diff_next]
        out["rgb_frames_closer_to_own_row_than_previous"] = [int((own < prev).sum()), int(diff_next.sum())]
    return out


def decode(c: Ctx) -> dict:
    root = str(c.root.resolve())
    seg, _ = kept_segments(open_zarr(c.a.zarr), None, 3, False, 32)
    jobs = []
    for e, (i, s) in enumerate(zip(c.src_ep, c.stride)):
        rows = np.arange(seg[i].start, seg[i].end, s)
        compare = c.a.zarr if (e % c.a.compare_every == 0 or s == 3) else None
        jobs.append((root, e, rows, compare))
    t = time.time()
    res = []
    with ProcessPoolExecutor(c.a.workers) as ex:
        for r in ex.map(_decode_episode, jobs):
            res.append(r)
            if r["errors"]:
                print("[verify] decode errors", r["episode"], r["errors"], flush=True)
            if len(res) % 20 == 0:
                print(f"[verify] decoded {len(res)}/{len(jobs)} episodes, {(time.time() - t) / 60:.1f} min", flush=True)
    cmp = [r for r in res if "rgb_psnr_median" in r]
    al = np.array([r["rgb_frames_closer_to_own_row_than_previous"] for r in cmp]).sum(axis=0)
    out = {
        "episodes_decoded": len(res),
        "frames_decoded_per_video": int(sum(r["frames"] for r in res)),
        "frame_failures": int(sum(r["failures"] for r in res)),
        "episodes_compared_with_zarr": len(cmp),
        "frames_compared_with_zarr": int(sum(r["frames"] for r in cmp)),
        "depth_relative_error_vs_zarr_p99_worst_episode": max(r["depth_rel_err_p99"] for r in cmp),
        "depth_relative_error_vs_zarr_max": max(r["depth_rel_err_max"] for r in cmp),
        "rgb_psnr_vs_zarr_db_median_of_episodes": float(np.median([r["rgb_psnr_median"] for r in cmp])),
        "rgb_psnr_vs_zarr_db_worst_frame": min(r["rgb_psnr_min"] for r in cmp),
        "rgb_frames_closer_to_own_row_than_to_previous_row": f"{al[0]}/{al[1]}",
        "minutes": round((time.time() - t) / 60, 1),
    }
    out["raw_recording_spot_check"] = raw_spot_check(c)
    return out


def raw_spot_check(c: Ctx) -> list:
    """A few 0.33x frames against the raw recording: depth from <side>_depth.raw, main RGB from <side>_rgb.mp4."""
    import av
    import cv2
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/slow033", root=c.root, depth_output_unit="m")
    names = c.side["demo_by_episode"]
    root = open_zarr(c.a.zarr)
    ends = np.asarray(root["meta/episode_ends"][:], dtype=np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    znames = [x.decode() if isinstance(x, bytes) else str(x) for x in root["meta/episode_names"][:]]
    seg, _ = kept_segments(root, None, 3, False, 32)
    rng = np.random.default_rng(0)
    out = []
    for e in rng.choice(c.blocks["train_0.33x"] + c.blocks["heldout_0.33x"], 6, replace=False):
        e = int(e)
        n = ds.meta.episodes[e]["length"]
        k = int(rng.integers(0, n))
        item = ds[int(ds.meta.episodes[e]["dataset_from_index"]) + k]
        demo = Path(c.a.demos_dir) / names[e]
        s = seg[c.src_ep[e]]
        tick = s.start - starts[znames.index(s.episode_name)] + k  # tick within the recording
        with open(demo / "right_aligned.csv") as f:
            row = list(csv.DictReader(f))[tick]
        j_rgb, j_depth = int(row["rgb_frame_idx"]), int(row["depth_frame_idx"])
        raw = np.memmap(demo / "right_depth.raw", dtype=np.float16, mode="r").reshape(-1, 192, 256)
        d_raw = np.nan_to_num(np.asarray(raw[j_depth], dtype=np.float32))
        d = item["observation.depth.wrist"][0].numpy()
        v = (d_raw >= 0.05) & (d_raw <= 3.0)
        rel = np.abs(d - d_raw)[v] / d_raw[v]
        # the other raw depth frames nearby, to show the match is this frame and not a neighbour
        near = {dj: float(np.median(np.abs(d - np.nan_to_num(np.asarray(raw[j_depth + dj], dtype=np.float32)))[v]))
                for dj in (-1, 1) if 0 <= j_depth + dj < len(raw)}
        with av.open(str(demo / "right_rgb.mp4")) as cont:
            for fi, fr in enumerate(cont.decode(video=0)):
                if fi == j_rgb:
                    img = fr.to_ndarray(format="rgb24")
                    break
        h, w = img.shape[:2]
        size = max(h, w)
        top, left = (size - h) // 2, (size - w) // 2
        img = cv2.copyMakeBorder(img, top, size - h - top, left, size - w - left, cv2.BORDER_CONSTANT, value=[0, 0, 0])
        img = cv2.resize(img, (448, 448), interpolation=cv2.INTER_AREA).astype(np.float32)
        rgb = (item["observation.images.wrist"].permute(1, 2, 0).numpy() * 255).astype(np.float32)
        psnr = 10 * np.log10(255**2 / ((rgb - img) ** 2).mean())
        out.append({
            "episode": e, "frame": k, "recording_tick": int(tick), "raw_rgb_frame": j_rgb, "raw_depth_frame": j_depth,
            "depth_median_rel_err_vs_raw": round(float(np.median(rel)), 5),
            "depth_median_abs_err_vs_raw_m": round(float(np.median(np.abs(d - d_raw)[v])), 5),
            "depth_median_abs_diff_vs_neighbour_raw_frames_m": {str(kk): round(vv, 5) for kk, vv in near.items()},
            "rgb_psnr_vs_raw_db": round(float(psnr), 2),
        })
    return out


def load(c: Ctx) -> dict:
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    from lerobot_policy_evo1_depth.configuration_evo1_depth import Evo1DepthConfig

    cfg = Evo1DepthConfig(chunk_size=CHUNK, n_action_steps=CHUNK)
    meta = LeRobotDatasetMetadata("local/slow033", root=c.root)
    dt = resolve_delta_timestamps(cfg, meta)
    ds = LeRobotDataset("local/slow033", root=c.root, delta_timestamps=dt, depth_output_unit="m")
    t = time.time()
    n_items, pads_at_end, errors = 0, [], []
    for e in range(meta.total_episodes):
        lo = int(meta.episodes[e]["dataset_from_index"])
        n = int(meta.episodes[e]["length"])
        for k in (0, n // 2, n - CHUNK, n - 1):
            try:
                it = ds[lo + k]
                n_items += 1
                assert it["action"].shape == (CHUNK, 10)
                if k == n - 1:
                    pads_at_end.append(int(it["action_is_pad"].sum()))
            except Exception as ex:
                errors.append(f"episode {e} frame {k}: {type(ex).__name__}: {str(ex)[:200]}")
    return {
        "delta_timestamps": {k: [round(v[0], 4), round(v[-1], 4), len(v)] for k, v in dt.items()},
        "items_loaded": n_items,
        "errors": errors[:5],
        "n_errors": len(errors),
        "padded_steps_at_last_frame_of_episode": sorted(set(pads_at_end)),
        "item_shapes": {k: list(v.shape) for k, v in ds[0].items() if hasattr(v, "shape")},
        "seconds": round(time.time() - t, 1),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--zarr", required=True)
    p.add_argument("--demos-dir", required=True)
    p.add_argument("--out-dir", default="outputs/slow033")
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
