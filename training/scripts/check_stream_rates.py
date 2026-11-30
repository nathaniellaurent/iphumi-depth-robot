"""How often each stream of the raw recordings really delivers a new sample, over the part of each demo that
became a LeRobot episode.

The iPhUMI align step samples every recording on an even 60 Hz grid: each grid tick takes the most recent
camera frame (main RGB, depth) at or before it and an interpolated pose; the gripper width is interpolated
between the AR-tag detections in the ultrawide video. The zarr, and so every LeRobot dataset made from it,
holds one row per grid tick. A dataset that keeps every tick (0.33x speed) shows each repeat in a stream.

For every demo of the source dataset this reports, over the ticks of its LeRobot episode:
  - the rate each stream was recorded at (from its timestamps),
  - main RGB / depth: ticks showing a frame not shown on the tick before (new), the same frame again
    (repeat), or a jump over a frame (skip),
  - depth frames the phone marked as a copy of the last depth map, and depth frames byte-identical to the
    previous one,
  - poses: raw pose samples identical to the one before, and how even the per-tick motion is,
  - gripper width: AR-tag detections per second (the width in between is a straight line).

Run:
    python scripts/check_stream_rates.py --source data/lerobot/tape-bowl-v3 \
        --zarr data/zarr/replay_buffer_tape-bowl-v3.zarr.zip --demos-dir data/iphumi/sessions/tape-bowl-v3/demos
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from iphumi_vla.data.convert import kept_segments, open_zarr


def times(strings: list[str]) -> np.ndarray:
    return np.array([datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() for s in strings if s])


def tick_kinds(idx: np.ndarray) -> dict:
    step = np.diff(idx)
    return {"new": int((step == 1).sum()), "repeat": int((step == 0).sum()), "skip": int((step > 1).sum())}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True)
    p.add_argument("--zarr", required=True)
    p.add_argument("--demos-dir", required=True)
    p.add_argument("--side", default="right")
    p.add_argument("--out", default=None, help="optional json file for the totals")
    a = p.parse_args(argv)

    root = open_zarr(a.zarr)
    ends = np.asarray(root["meta/episode_ends"][:], dtype=np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    names = [x.decode() if isinstance(x, bytes) else str(x) for x in root["meta/episode_names"][:]]
    segments, _ = kept_segments(root, None, 3, False, 32)
    demo_names = json.loads((Path(a.source) / "meta/iphumi.json").read_text())["demo_by_episode"]
    assert [s.episode_name for s in segments] == demo_names

    tot = {k: {"new": 0, "repeat": 0, "skip": 0} for k in ("rgb", "depth")}
    rates = {k: [] for k in ("rgb", "depth", "pose", "ultrawide")}
    depth_flagged = depth_identical = depth_shown = pose_same = pose_n = 0
    detections = seconds = 0.0
    step_cv, zero_steps, ticks = [], 0, 0
    changed_share, phase_spread = [], {2: [], 3: [], 4: []}
    repeat_then_skip, lag_ms = 0, []
    depth_px = 192 * 256
    for seg in segments:
        d0 = starts[names.index(seg.episode_name)]
        lo, hi = seg.start - d0, seg.end - d0  # ticks of this episode within the recording
        demo = Path(a.demos_dir) / seg.episode_name
        js = json.loads((demo / f"{a.side}.json").read_text())
        with open(demo / f"{a.side}_aligned.csv") as f:
            rows = list(csv.DictReader(f))[lo:hi]
        rgb_idx = np.array([int(r["rgb_frame_idx"]) for r in rows])
        depth_idx = np.array([int(r["depth_frame_idx"]) for r in rows])
        for k, idx in (("rgb", rgb_idx), ("depth", depth_idx)):
            for kk, v in tick_kinds(idx).items():
                tot[k][kk] += v
        assert (rgb_idx == depth_idx).all()  # one camera frame carries both images
        step = np.diff(rgb_idx)
        # a repeat right before a skip: the tick fell just before its frame's (whole-ms) timestamp,
        # so it showed the frame before and the next tick jumped over the one it missed
        repeat_then_skip += int(((step[:-1] == 0) & (step[1:] == 2)).sum())
        ft = times(js["rgbTimes"])
        tick_t = ft[0] + np.array([float(r["relative_aligned_timestamp"]) for r in rows])
        lag_ms.append(1000 * (tick_t - ft[rgb_idx]))
        for k, key in (("rgb", "rgbTimes"), ("depth", "depthTimes"), ("pose", "poseTimes"), ("ultrawide", "ultrawideRGBTimes")):
            t = times(js[key])
            rates[k].append((len(t) - 1) / (t[-1] - t[0]))  # timestamps are whole ms, so a median interval would round

        # depth content: the frames these ticks show, in order, each once
        shown = np.unique(depth_idx)
        flags = np.asarray(js["depthFrameIsRepeat"], dtype=bool)
        depth_flagged += int(flags[shown].sum())
        raw = np.memmap(demo / f"{a.side}_depth.raw", dtype=np.uint16, mode="r").reshape(-1, depth_px)
        frames = np.asarray(raw[shown])
        depth_identical += int((frames[1:] == frames[:-1]).all(axis=1).sum())
        depth_shown += len(shown)
        f = np.nan_to_num(frames.view(np.float16).astype(np.float32))
        change = np.abs(np.diff(f, axis=0))
        changed_share.append(float(np.median((change > 1e-3).mean(axis=1))))
        mean_change = change.mean(axis=1)
        # a sensor slower than the frame rate would show up as larger changes on every 2nd, 3rd or 4th frame
        for m in (2, 3, 4):
            by_phase = [np.median(mean_change[i::m]) for i in range(m)]
            phase_spread[m].append(float(np.ptp(by_phase) / np.median(mean_change)))

        # raw poses over the episode's time span
        pt = times(js["poseTimes"])
        P = np.asarray(js["poseTransforms"], dtype=np.float64)
        span = (pt >= pt[0] + float(rows[0]["relative_aligned_timestamp"])) & (pt <= pt[0] + float(rows[-1]["relative_aligned_timestamp"]))
        Ps = P[span]
        pose_same += int((np.abs(np.diff(Ps, axis=0)).max(axis=(1, 2)) == 0).sum())
        pose_n += len(Ps) - 1

        # per-tick motion of the zarr poses (what the dataset holds)
        pos = root["data"][f"gripper_{a.side}_eef_pos"][seg.start : seg.end]
        step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        zero_steps += int((step == 0).sum())
        ticks += len(step)
        moving = step > 1e-3  # faster than 6 cm/s, where an uneven pose stream would show
        if moving.sum() > 10:
            # jitter: size of each step against the mean of its two neighbours
            nb = 0.5 * (step[:-2] + step[2:])
            m = moving[1:-1] & (nb > 0)
            step_cv.append(float(np.median(np.abs(step[1:-1][m] / nb[m] - 1))))

        uw = times(js["ultrawideRGBTimes"]) - pt[0]
        t0, t1 = float(rows[0]["relative_aligned_timestamp"]), float(rows[-1]["relative_aligned_timestamp"])
        tags = json.loads((demo / f"{a.side}_tag_detection.json").read_text())
        detections += sum(1 for td in tags if t0 <= td["time"] <= t1 and len(td["tag_dict"]) > 0)
        seconds += t1 - t0

    out = {
        "episodes": len(segments),
        "recorded_rate_hz_median": {k: float(np.median(v)) for k, v in rates.items()},
        "recorded_rate_hz_range": {k: [float(np.min(v)), float(np.max(v))] for k, v in rates.items()},
        "tick_kinds": tot,
        "repeat_immediately_followed_by_skip": repeat_then_skip,
        "camera_frame_age_at_tick_ms_percentiles_5_50_95_max": np.percentile(np.concatenate(lag_ms), [5, 50, 95, 100]).round(2).tolist(),
        "depth_frames_shown": depth_shown,
        "depth_frames_marked_copy_by_phone": depth_flagged,
        "depth_frames_byte_identical_to_previous": depth_identical,
        "depth_median_share_of_pixels_changed_per_frame": float(np.median(changed_share)),
        "depth_change_spread_by_phase_every_2_3_4_frames": {m: float(np.median(v)) for m, v in phase_spread.items()},
        "raw_pose_samples_identical_to_previous": [pose_same, pose_n],
        "zarr_ticks_with_zero_motion": [zero_steps, ticks],
        "median_step_unevenness": float(np.median(step_cv)),
        "tag_detections_per_second": detections / seconds,
    }
    print(json.dumps(out, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
