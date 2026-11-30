"""Normalization stats for the diffusion policy (dp_iphumi), written to a NEW file (never meta/stats.json).

action             every row of every relative action window. A window is the policy's action rows
                   t-1 .. t+horizon-2 (n_obs_steps = 2), made relative to the pose at the current
                   observation t (row 1), exactly as SE3RelativeToCurrentStep does in training.
                   Only windows that stay inside one episode are used.
observation.state  every frame (the state is already relative: previous pose seen from now).
both               rotation dims 3..8 set so every normalization mode leaves them unchanged.
observation.images.wrist   ImageNet mean/std (lerobot's default for a pretrained backbone).

Run:  python scripts/dp_compute_stats.py --root data/lerobot/tape-bowl-v3 --out outputs/dp_stats/tape-bowl-v3_h32_obs2.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads
from lerobot.datasets.compute_stats import RunningQuantileStats
from lerobot.utils.constants import IMAGENET_STATS

from iphumi_vla.geometry import mat_to_pose9, pose9_to_mat, relative

ROT_DIMS = slice(3, 9)
IDENTITY_POSE9 = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float64)


def identity_rotation(feature_stats: dict) -> dict:
    """Same rule as iphumi_vla/data/stats.py: min/max -1/+1, mean 0, std 1, quantiles -1/0/+1 on dims 3..8."""
    s = {k: np.array(v, dtype=np.float64, copy=True) for k, v in feature_stats.items()}
    for key in s:
        if key in ("min", "mean", "max", "std"):
            s[key][ROT_DIMS] = {"min": -1.0, "mean": 0.0, "max": 1.0, "std": 1.0}[key]
        elif key.startswith("q") and key[1:].isdigit():
            p = int(key[1:])
            s[key][ROT_DIMS] = -1.0 if p < 50 else (1.0 if p > 50 else 0.0)
    return s


def load_lowdim(root: Path):
    t = pads.dataset(root / "data", format="parquet").to_table(
        columns=["index", "episode_index", "action", "observation.state"]
    ).sort_by("index")
    col = lambda name: np.asarray(t.column(name).combine_chunks().flatten(), dtype=np.float64).reshape(t.num_rows, -1)  # noqa: E731
    return col("action"), col("observation.state"), np.asarray(t.column("episode_index"))


def compute(root: Path, horizon: int, n_obs_steps: int, batch: int = 20_000) -> dict:
    action, state, episode = load_lowdim(root)
    first, anchor = 1 - n_obs_steps, n_obs_steps - 1  # window rows are t+first .. t+first+horizon-1
    offsets = np.arange(first, first + horizon)
    t = np.arange(-first, len(action) - offsets[-1])
    t = t[episode[t + offsets[0]] == episode[t + offsets[-1]]]  # whole window inside one episode

    running = RunningQuantileStats()
    for i in range(0, len(t), batch):
        win = action[t[i : i + batch, None] + offsets]  # (b, H, 10) absolute
        T = pose9_to_mat(win[..., :9])
        rel = np.concatenate([mat_to_pose9(relative(T[:, anchor : anchor + 1], T)), win[..., 9:10]], axis=-1)
        assert np.allclose(rel[:, anchor, :9], IDENTITY_POSE9, atol=1e-6), "anchor row is not the identity"
        running.update(rel.reshape(-1, 10))
    state_running = RunningQuantileStats()
    state_running.update(state)

    stats = {
        "action": identity_rotation(running.get_statistics()),
        "observation.state": identity_rotation(state_running.get_statistics()),
        "observation.images.wrist": {k: np.array(v) for k, v in IMAGENET_STATS.items()},
    }
    stats["_info"] = {
        "horizon": horizon, "n_obs_steps": n_obs_steps, "anchor_row": anchor, "windows": int(len(t)),
        "frames": int(len(action)), "episodes": int(len(np.unique(episode))),
    }
    return stats


def to_json(stats: dict) -> dict:
    return {f: (d if f == "_info" else {k: np.asarray(v).tolist() for k, v in d.items()}) for f, d in stats.items()}


def load_stats(path: str | Path) -> dict:
    """The stats file as {feature: {stat: np.ndarray}} for make_pre_post_processors."""
    raw = json.loads(Path(path).read_text())
    return {f: {k: np.asarray(v, dtype=np.float32) for k, v in d.items()} for f, d in raw.items() if f != "_info"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--n-obs-steps", type=int, default=2)
    a = p.parse_args()
    s = compute(Path(a.root), a.horizon, a.n_obs_steps)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(to_json(s), indent=1))
    act = s["action"]
    print(f"[dp_stats] {s['_info']}")
    print(f"[dp_stats] relative position min (cm) {np.round(100 * act['min'][:3], 1)}  max {np.round(100 * act['max'][:3], 1)}")
    print(f"[dp_stats] width min {act['min'][9]:.4f} max {act['max'][9]:.4f}")
    st = s["observation.state"]
    print(f"[dp_stats] state position min (mm) {np.round(1000 * st['min'][:3], 1)}  max {np.round(1000 * st['max'][:3], 1)}")
    print(f"[dp_stats] wrote {out}")


if __name__ == "__main__":
    main()
