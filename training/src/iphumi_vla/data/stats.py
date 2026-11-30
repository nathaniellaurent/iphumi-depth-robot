"""Stage 5: normalization statistics for RELATIVE actions -> meta/stats.json.

Why this exists:
  convert.py stores ABSOLUTE actions a_t = [pose9(T_t), w_t]. During training the processor step turns
  every 32-step chunk into poses relative to its first step, A_k = T_t^{-1} T_{t+k}, and only THEN runs
  the normalizer. The normalizer reads meta/stats.json, which LeRobot filled at finalize() with stats of
  the absolute poses. So the action stats must be recomputed over relative chunks, the same way.

IN   <root>/data/**/*.parquet    columns index, episode_index, action (N, 10) absolute
     <root>/meta/stats.json      written by LeRobot at finalize()
OUT  <root>/meta/stats.json      with
       "action":            stats of every step of every full relative chunk (N_chunks * H rows), and
                            "per_row_q01" / "per_row_q99" (H, 10): the same quantiles for each row k of the
                            chunk on its own (used when the policy's action_scaling is "per_row_q01_q99")
       "action", "observation.state": the 6D rotation dims (3..8) set to an identity normalization
       "observation.state": "scaling_q01" / "scaling_q99" (10,): exact 1st / 99th percentiles of every dim, the
                            rotation too (used when the policy's state_scaling is "q01_q99")
     <root>/meta/stats_absolute.json   LeRobot's original file, saved once (reruns start from it)

--episodes: compute everything (actions and state) on these episodes only, e.g. the training ones when the
held-out episodes must not shape the scaling. Without it the state's min / max / mean / std are LeRobot's, over
every episode.

Run:  python scripts/03_compute_stats.py --root data/lerobot/test --chunk-size 32 [--episodes 0-195]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads
from lerobot.datasets.compute_stats import RunningQuantileStats
from lerobot.datasets.io_utils import write_stats

from iphumi_vla.geometry import relative_chunk
from iphumi_vla.steps import PER_ROW_KEYS, STATE_SCALING_KEYS, PerRowActionScaleStep, per_row_center_half_range

ROT_DIMS = slice(3, 9)  # 6D rotation inside pose10 = [x y z | r00 r01 r02 r10 r11 r12 | width]
IDENTITY_POSE9 = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
BACKUP = Path("meta/stats_absolute.json")


def load_lowdim(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Absolute actions (N, 10) and episode indices (N,), in frame order, straight from the parquet files."""
    table = pads.dataset(root / "data", format="parquet").to_table(columns=["index", "episode_index", "action"])
    table = table.sort_by("index")
    action = np.asarray(table.column("action").combine_chunks().flatten(), dtype=np.float64).reshape(table.num_rows, -1)
    episode_index = np.asarray(table.column("episode_index"))
    return action, episode_index


def load_state(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """observation.state (N, 10) and episode indices (N,), in frame order."""
    table = pads.dataset(root / "data", format="parquet").to_table(columns=["index", "episode_index", "observation.state"])
    table = table.sort_by("index")
    state = np.asarray(table.column("observation.state").combine_chunks().flatten(), dtype=np.float64)
    return state.reshape(table.num_rows, -1), np.asarray(table.column("episode_index"))


def state_stats(state: np.ndarray) -> dict:
    """LeRobot's estimator (same keys and format as its own stats) plus the exact q01 / q99 of the state scaling."""
    running = RunningQuantileStats()
    running.update(state)
    s = identity_rotation(running.get_statistics())
    s.update(dict(zip(STATE_SCALING_KEYS, np.quantile(state, [0.01, 0.99], axis=0))))
    return s


def parse_episodes(text: str) -> list[int]:
    """"0-195" or "0,3,7-9" -> episode indices."""
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def valid_chunk_starts(episode_index: np.ndarray, chunk_size: int) -> np.ndarray:
    """Anchors t whose chunk [t, t+H) stays inside one episode (no padded steps).

    Frames are sorted and each episode is contiguous, so the chunk is inside one episode exactly when
    its first and last frames have the same episode index.
    """
    t = np.arange(len(episode_index) - chunk_size + 1)
    return t[episode_index[t] == episode_index[t + chunk_size - 1]]


def relative_chunks(action: np.ndarray, starts: np.ndarray, chunk_size: int, batch: int = 20_000):
    """Relative chunks (b, H, 10) for the anchors in starts, in batches of b."""
    offsets = np.arange(chunk_size)
    for i in range(0, len(starts), batch):
        rel = relative_chunk(action[starts[i : i + batch, None] + offsets])
        if i == 0:  # A_0 = T_t^{-1} T_t must be the identity, or the pose math is broken
            assert np.allclose(rel[:, 0, :9], IDENTITY_POSE9, atol=1e-5), "relative step 0 is not the identity"
        yield rel


def relative_action_stats(action: np.ndarray, starts: np.ndarray, chunk_size: int, batch: int = 20_000) -> dict:
    """Per-dim mean/std/min/max/quantiles over every step of every relative chunk."""
    running = RunningQuantileStats()  # same estimator LeRobot uses, so the keys and format match
    for rel in relative_chunks(action, starts, chunk_size, batch):
        running.update(rel)
    return running.get_statistics()


def per_row_quantiles(action: np.ndarray, starts: np.ndarray, chunk_size: int) -> dict:
    """q01 and q99 (H, 10) of each row of the relative chunks, each row on its own (exact percentiles).

    Raw values: row 0 (the identity, range 0), the range floors and the unscaled rotation dims are handled
    where the scaling is built, iphumi_vla.steps.per_row_center_half_range.
    """
    rel = np.concatenate(list(relative_chunks(action, starts, chunk_size)))  # (N_chunks, H, 10)
    q01, q99 = np.quantile(rel.astype(np.float64), [0.01, 0.99], axis=0)
    return dict(zip(PER_ROW_KEYS, (q01, q99)))


def identity_rotation(feature_stats: dict) -> dict:
    """Set the 6D rotation dims so that every LeRobot normalization mode leaves them unchanged.

    MIN_MAX:   x_hat = 2 (x - min) / (max - min) - 1  -> identity when min = -1, max = 1
    MEAN_STD:  x_hat = (x - mean) / std              -> identity when mean = 0, std = 1
    QUANTILES: like MIN_MAX with q01 / q99 (q10 / q90 for QUANTILE10) -> set qXX to -1 / 0 / +1
    The 6D entries are components of unit vectors (already in [-1, 1]); rescaling each one separately
    would distort them.
    """
    s = {k: np.array(v, dtype=np.float64, copy=True) for k, v in feature_stats.items()}
    for key in s:
        if key in ("min", "mean", "max", "std"):
            s[key][ROT_DIMS] = {"min": -1.0, "mean": 0.0, "max": 1.0, "std": 1.0}[key]
        elif key.startswith("q") and key[1:].isdigit():
            p = int(key[1:])
            s[key][ROT_DIMS] = -1.0 if p < 50 else (1.0 if p > 50 else 0.0)
    return s


def print_scaled_units(action_stats: dict, chunk_size: int) -> None:
    """Size of one scaled unit in mm (x, y, z, width): pooled min/max, then per row (q01/q99, as the step uses)."""
    defaults = PerRowActionScaleStep()
    _, half = per_row_center_half_range(action_stats["per_row_q01"], action_stats["per_row_q99"],
                                        defaults.min_range_position, defaults.min_range_width)
    dims = [0, 1, 2, 9]
    pooled = 1000 * (action_stats["max"][dims] - action_stats["min"][dims]) / 2
    print("[stats] one scaled unit in mm        x       y       z   width")
    print("[stats]   pooled min/max     " + "".join(f"{v:8.1f}" for v in pooled))
    for k in sorted({0, 1, 3, 8, 16, chunk_size - 1}):
        print(f"[stats]   row {k:2d} q01/q99     " + "".join(f"{v:8.1f}" for v in 1000 * half[k, dims]))


def compute_stats(root: str | Path, chunk_size: int = 32, episodes: list[int] | None = None) -> dict:
    root = Path(root)
    backup = root / BACKUP
    if not backup.exists():
        shutil.copyfile(root / "meta/stats.json", backup)  # keep LeRobot's originals; reruns start from them
    stats = {f: {k: np.asarray(v) for k, v in d.items()} for f, d in json.loads(backup.read_text()).items()}

    action, episode_index = load_lowdim(root)
    starts = valid_chunk_starts(episode_index, chunk_size)
    state, state_episode = load_state(root)
    assert np.array_equal(state_episode, episode_index)
    if episodes is not None:
        starts = starts[np.isin(episode_index[starts], episodes)]
        state = state[np.isin(episode_index, episodes)]
    if len(starts) == 0:
        raise RuntimeError(f"No episode is at least {chunk_size} frames long")

    stats["action"] = identity_rotation(relative_action_stats(action, starts, chunk_size))
    stats["action"].update(per_row_quantiles(action, starts, chunk_size))
    if episodes is None:  # already relative (convert.py): LeRobot's own stats over every frame
        stats["observation.state"] = identity_rotation(stats["observation.state"])
        stats["observation.state"].update(dict(zip(STATE_SCALING_KEYS, np.quantile(state, [0.01, 0.99], axis=0))))
    else:
        stats["observation.state"] = state_stats(state)
    write_stats(stats, root)

    a = stats["action"]
    which = "every episode" if episodes is None else f"{len(set(episodes))} episodes"
    print(f"[stats] {len(starts)} chunks x {chunk_size} steps, {len(state)} state frames ({which})")
    print(f"[stats] relative position range (cm): min {np.round(100 * a['min'][:3], 1)}  max {np.round(100 * a['max'][:3], 1)}")
    print(f"[stats] width range: {a['min'][9]:.4f} .. {a['max'][9]:.4f}")
    print_scaled_units(a, chunk_size)
    print(f"[stats] wrote {root / 'meta/stats.json'} (originals in {backup})")
    return stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="LeRobot dataset folder written by 02_convert.py")
    p.add_argument("--chunk-size", type=int, default=32, help="must equal --policy.chunk_size at training")
    p.add_argument("--episodes", default=None, help='only these episodes, e.g. "0-195" (default: all)')
    a = p.parse_args(argv)
    compute_stats(a.root, a.chunk_size, parse_episodes(a.episodes) if a.episodes else None)


if __name__ == "__main__":
    main()
