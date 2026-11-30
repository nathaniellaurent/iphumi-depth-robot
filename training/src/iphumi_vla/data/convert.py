"""Stage 4: iPhUMI replay-buffer zarr (.zarr.zip) -> LeRobot v3.0 dataset.

INPUT (written by iPhUMI's build_umi_dataset_iphone.py; build with save_depth=true)
  data/gripper_{side}_eef_pos            (N, 3)             float32  TCP position, ARKit world, m
  data/gripper_{side}_eef_rot_axis_angle (N, 3)             float32  TCP rotation, axis-angle
  data/gripper_{side}_gripper_width      (N, 1)             float32  opening from fully closed: tag gap minus the
                                                                  closed gap of the gripper-calibration recording,
                                                                  in the tags' measured metres (not lens-corrected)
  data/camera_{side}_main_rgb            (N, R, R, 3)       uint8    letterboxed to out_res_rgb
  data/camera_{side}_depth               (N, 192, 256, 1)   float16  m
  meta/episode_ends (E,)  meta/episode_names (E,)
  meta/task_names, meta/task_lengths, meta/task_data_ends (S,)   labelled segments
  N = every 60 Hz frame of every demo, concatenated.
  Calibration (outside the zarr): <demos_dir>/<episode_name>/<side>_calibration.yaml

OUTPUT (<out_root>/)
  LeRobot v3.0 dataset at 60/stride Hz, one LeRobot episode per labelled task segment:
    observation.images.wrist  (R, R, 3)       video
    observation.depth.wrist   (192, 256, 1)   depth video, metres
    observation.state         (10,)  [pose9(T_t^-1 T_{t-1}), w_t]   previous pose seen from now
    action                    (10,)  [pose9(T_t), w_t]              ABSOLUTE; made relative per chunk later
  meta/iphumi.json  K_depth (3x3, median), K_depth_by_demo, demo_by_episode, tcp_pose_in_arkit_frame (4x4),
                    provenance

Run:  python scripts/02_convert.py --zarr <session>/dataset.zarr.zip --out data/lerobot/task1 \
          --repo-id you/iphumi_task1 --demos-dir <session>/demos
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
import zarr
from imagecodecs.numcodecs import register_codecs  # same codec iPhUMI writes with
from lerobot.configs.video import DepthEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from iphumi_vla.geometry import mat_to_pose9, pos_rotvec_to_mat, pose10, relative

POSE10_NAMES = ["x", "y", "z", "r00", "r01", "r02", "r10", "r11", "r12", "width"]
SOURCE_HZ = 60


@dataclass
class Segment:
    start: int  # global row in the zarr (inclusive)
    end: int  # global row in the zarr (exclusive)
    task: str
    episode_name: str
    is_error_correction: bool


# ---------------------------------------------------------------- reading the zarr


def open_zarr(path: str | Path) -> zarr.Group:
    """Open iPhUMI's .zarr.zip (or a .zarr folder) read-only. Nothing is decoded yet."""
    register_codecs()  # JpegXl for the images is not built into numcodecs
    path = str(path)
    store = zarr.ZipStore(path, mode="r") if path.endswith(".zip") else zarr.DirectoryStore(path)
    return zarr.open_group(store, mode="r")


def _strings(arr) -> list[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in arr[:]]


def list_segments(root: zarr.Group, default_task: str | None) -> list[Segment]:
    """One Segment per labelled task (global [start, end)), or per demo if nothing is labelled."""
    meta = root["meta"]
    ends = np.asarray(meta["episode_ends"][:], dtype=np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    names = _strings(meta["episode_names"]) if "episode_names" in meta else [f"episode_{i}" for i in range(len(ends))]

    if "task_names" in meta and meta["task_names"].shape[0] > 0:
        t_names = _strings(meta["task_names"])
        t_ends = np.asarray(meta["task_data_ends"][:], dtype=np.int64)
        t_starts = t_ends - np.asarray(meta["task_lengths"][:], dtype=np.int64)
        t_err = (
            np.asarray(meta["is_task_error_correction"][:]).reshape(-1).astype(bool)
            if "is_task_error_correction" in meta
            else np.zeros(len(t_names), bool)
        )
        ep_idx = np.searchsorted(ends, t_starts, side="right")
        return [
            Segment(int(s), int(e), n, names[i], bool(err))
            for s, e, n, i, err in zip(t_starts, t_ends, t_names, ep_idx, t_err)
        ]

    if default_task is None:
        raise ValueError("The zarr has no labelled task segments; pass --default-task.")
    ep_err = (
        np.asarray(meta["is_episode_error_correction"][:]).reshape(-1).astype(bool)
        if "is_episode_error_correction" in meta
        else np.zeros(len(ends), bool)
    )
    return [Segment(int(s), int(e), default_task, names[i], bool(ep_err[i])) for i, (s, e) in enumerate(zip(starts, ends))]


# ---------------------------------------------------------------- LeRobot features


def make_features(rgb_hw: tuple[int, int], depth_hw: tuple[int, int]) -> dict:
    hwc = ["height", "width", "channels"]
    return {
        "observation.images.wrist": {"dtype": "video", "shape": (*rgb_hw, 3), "names": hwc},
        "observation.depth.wrist": {
            "dtype": "video",
            "shape": (*depth_hw, 1),
            "names": hwc,
            "info": {"is_depth_map": True},
        },
        "observation.state": {"dtype": "float32", "shape": (10,), "names": POSE10_NAMES},
        "action": {"dtype": "float32", "shape": (10,), "names": POSE10_NAMES},
    }

# segments the lowdim data into aligned groups stride apart from each other, starting at a segment
def segment_lowdim(data: zarr.Group, side: str, seg: Segment, stride: int):
    """Global zarr rows, state (n, 10) and action (n, 10) for one segment at 60/stride Hz."""
    rows = np.arange(seg.start, seg.end, stride)
    pos = data[f"gripper_{side}_eef_pos"][seg.start : seg.end][rows - seg.start]
    rot = data[f"gripper_{side}_eef_rot_axis_angle"][seg.start : seg.end][rows - seg.start]
    width = data[f"gripper_{side}_gripper_width"][seg.start : seg.end][rows - seg.start, 0]

    T = pos_rotvec_to_mat(pos, rot)  # (n, 4, 4)  T_t
    T_prev = T[np.maximum(np.arange(len(rows)) - 1, 0)]  # T_{t-1}; first frame repeats itself
    state = np.concatenate([mat_to_pose9(relative(T, T_prev)), width[:, None]], axis=-1).astype(np.float32)
    action = pose10(T, width)
    return rows, state, action


# ---------------------------------------------------------------- calibration sidecar


def as_pinhole_K(m) -> np.ndarray:
    """3x3 intrinsics as [[fx,0,cx],[0,fy,cy],[0,0,1]], accepting the transposed (column-major) form."""
    K = np.asarray(m, dtype=np.float64).reshape(3, 3)
    if not np.allclose(K[2], [0, 0, 1]) and np.allclose(K[:, 2], [0, 0, 1]):
        K = K.T  # Swift simd_float3x3 serialized column by column
    assert np.allclose(K[2], [0, 0, 1]), f"Not an intrinsics matrix: {K}"
    return K


def scale_K(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Intrinsics for an image resized by (sx, sy), with pixel centres at integer coordinates."""
    out = K.copy()
    out[0, 0] *= sx
    out[1, 1] *= sy
    out[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    out[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return out

# sidecar contains calibration, height, width, etc. Anything that doesn't fit in the normal dataset.
def write_sidecar(
    out_root: Path,
    demos_dir: Path,
    side: str,
    episode_names: list[str],
    depth_hw: tuple[int, int],
    main_hw: tuple[int, int],
    provenance: dict,
) -> None:
    """meta/iphumi.json: depth intrinsics and the camera->TCP calibration the depth steps need."""
    names = sorted(set(episode_names))
    Ks, Ts = [], []
    for name in names:
        with open(demos_dir / name / f"{side}_calibration.yaml") as f:
            cal = yaml.safe_load(f)
        Ks.append(as_pinhole_K(cal["camera_calibration"]["main"]["intrinsics"]))
        Ts.append(np.asarray(cal["gripper_transform"]["tcp_pose_in_arkit_frame"], dtype=np.float64))
    
    # ARKit's focal length moves with autofocus, so K differs between recordings (seen: 1379-1465 px).
    # Keep one K per demo; K_main / K_depth are the median, for code that wants a single value.
    K_main, T_I_tcp = np.median(np.stack(Ks), axis=0), Ts[0]
    fx = np.array([K[0, 0] for K in Ks])
    if np.ptp(fx) > 1e-3 * K_main[0, 0]:
        print(f"[convert] focal length varies {fx.min():.1f}-{fx.max():.1f} px across demos (autofocus): K kept per demo")
    if not all(np.allclose(T, T_I_tcp, atol=1e-5) for T in Ts):
        raise ValueError("tcp_pose_in_arkit_frame differs across demos (different grippers?). Convert them separately.")

    (H_d, W_d), (H_m, W_m) = depth_hw, main_hw
    assert abs(W_d / W_m - H_d / H_m) < 1e-6, "Depth and main image must share an aspect ratio"
    sidecar = {
        "side": side,
        "depth_hw": [H_d, W_d],
        "main_hw": [H_m, W_m],
        # ARKit sceneDepth is the main image's view at lower resolution, so its K is the main K scaled.
        "K_depth": scale_K(K_main, W_d / W_m, H_d / H_m).tolist(),
        "K_main": K_main.tolist(),
        "K_depth_by_demo": {n: scale_K(K, W_d / W_m, H_d / H_m).tolist() for n, K in zip(names, Ks)},
        # LeRobot episode i was cut from recording demo_by_episode[i]
        "demo_by_episode": list(episode_names),
        # I_T_TCP: TCP pose in the ARKit camera frame (x right, y up, z backward).
        "tcp_pose_in_arkit_frame": T_I_tcp.tolist(),
        **provenance,
    }
    (out_root / "meta" / "iphumi.json").write_text(json.dumps(sidecar, indent=2))


# ---------------------------------------------------------------- main conversion


def kept_segments(
    root: zarr.Group, default_task: str | None, stride: int, skip_error_correction: bool, min_frames: int
) -> tuple[list[Segment], int]:
    """The segments that become LeRobot episodes, in episode order, and how many were too short."""
    kept, n_short = [], 0
    for seg in list_segments(root, default_task):
        if skip_error_correction and seg.is_error_correction:
            continue
        if len(range(seg.start, seg.end, stride)) < min_frames:  # shorter than one action chunk
            n_short += 1
            continue
        kept.append(seg)
    return kept, n_short


def create_dataset(
    data: zarr.Group, side: str, out_root: Path, repo_id: str, fps: int, depth_range: tuple[float, float]
) -> LeRobotDataset:
    """An empty LeRobot dataset with this zarr's image sizes, labelled fps frames per second."""
    rgb_hw = tuple(data[f"camera_{side}_main_rgb"].shape[1:3])
    depth_hw = tuple(data[f"camera_{side}_depth"].shape[1:3])
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        features=make_features(rgb_hw, depth_hw),
        root=out_root,
        # LeRobot joins per-episode videos without re-encoding; with x265's default B-frames and open GOPs
        # the frame at a join can become undecodable after a seek (FrameTimestampError in training).
        depth_encoder=DepthEncoderConfig(
            depth_min=depth_range[0],
            depth_max=depth_range[1],
            extra_options={"x265-params": "lossless=1:no-open-gop=1:bframes=0"},
        ),
    )


def add_episode(ds: LeRobotDataset, data: zarr.Group, side: str, seg: Segment, stride: int) -> int:
    """Write one segment as one LeRobot episode, keeping every stride-th 60 Hz frame. Returns its length."""
    rgb, depth = data[f"camera_{side}_main_rgb"], data[f"camera_{side}_depth"]
    rows, state, action = segment_lowdim(data, side, seg, stride)
    for j, r in enumerate(rows):
        d = np.nan_to_num(depth[r].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        ds.add_frame(
            {
                "observation.images.wrist": rgb[r],  # (R, R, 3) uint8
                "observation.depth.wrist": d,  # (192, 256, 1) float32, metres
                "observation.state": state[j],
                "action": action[j],
                "task": seg.task,
            }
        )
    ds.save_episode()
    return len(rows)


def convert(
    zarr_path: str | Path,
    out_root: str | Path,
    repo_id: str,
    demos_dir: str | Path | None = None,
    side: str = "right",
    stride: int = 3,
    default_task: str | None = None,
    depth_range: tuple[float, float] = (0.05, 3.0),
    main_hw: tuple[int, int] = (1440, 1920),
    skip_error_correction: bool = False,
    min_frames: int = 32,
    overwrite: bool = False,
) -> LeRobotDataset:
    out_root = Path(out_root)
    if out_root.exists():
        if not overwrite:
            raise FileExistsError(f"{out_root} exists; pass overwrite=True / --overwrite")
        shutil.rmtree(out_root)

    root = open_zarr(zarr_path)
    data = root["data"]

    assert SOURCE_HZ % stride == 0, "stride must divide 60"
    ds = create_dataset(data, side, out_root, repo_id, SOURCE_HZ // stride, depth_range)

    segments, n_skipped = kept_segments(root, default_task, stride, skip_error_correction, min_frames)
    used_demos = []
    for seg in segments:
        add_episode(ds, data, side, seg, stride)
        used_demos.append(seg.episode_name)
    ds.finalize()  # writes parquet footers + metadata; the dataset is unreadable without it

    print(f"[convert] {len(used_demos)} episodes written, {n_skipped} segments shorter than {min_frames} frames skipped")
    if demos_dir is not None:
        write_sidecar(
            out_root,
            Path(demos_dir),
            side,
            used_demos,
            tuple(data[f"camera_{side}_depth"].shape[1:3]),
            main_hw,
            {"source_zarr": str(Path(zarr_path).resolve()), "source_hz": SOURCE_HZ, "stride": stride},
        )
    else:
        print("[convert] no --demos-dir: meta/iphumi.json not written (only needed for the depth conditions)")
    return ds


def rewrite_sidecar(
    zarr_path: str | Path,
    out_root: str | Path,
    demos_dir: str | Path,
    side: str = "right",
    stride: int = 3,
    default_task: str | None = None,
    main_hw: tuple[int, int] = (1440, 1920),
    skip_error_correction: bool = False,
    min_frames: int = 32,
) -> None:
    """Write meta/iphumi.json again for an existing dataset, without re-encoding any video.

    Run it with the same options the dataset was converted with; the episode lengths are checked against it.
    """
    import pandas as pd

    out_root = Path(out_root)
    root = open_zarr(zarr_path)
    depth_hw = tuple(root["data"][f"camera_{side}_depth"].shape[1:3])
    segments, _ = kept_segments(root, default_task, stride, skip_error_correction, min_frames)
    episodes = pd.concat(pd.read_parquet(f) for f in sorted((out_root / "meta" / "episodes").glob("*/*.parquet")))
    expected = episodes.sort_values("episode_index")["length"].tolist()
    lengths = [len(range(s.start, s.end, stride)) for s in segments]
    if lengths != expected:
        raise ValueError(f"{out_root} does not match this zarr and these options ({len(lengths)} vs {len(expected)} episodes).")
    write_sidecar(
        out_root,
        Path(demos_dir),
        side,
        [s.episode_name for s in segments],
        depth_hw,
        main_hw,
        {"source_zarr": str(Path(zarr_path).resolve()), "source_hz": SOURCE_HZ, "stride": stride},
    )
    print(f"[convert] rewrote {out_root / 'meta' / 'iphumi.json'} for {len(segments)} episodes")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zarr", required=True, help="iPhUMI dataset .zarr.zip")
    p.add_argument("--out", required=True, help="output folder for the LeRobot dataset")
    p.add_argument("--repo-id", required=True, help="e.g. you/iphumi_task1 (a name; nothing is uploaded)")
    p.add_argument("--demos-dir", default=None, help="<session>/demos, for meta/iphumi.json")
    p.add_argument("--side", default="right")
    p.add_argument("--stride", type=int, default=3, help="60 Hz / stride = dataset fps")
    p.add_argument("--default-task", default=None, help="task string if the zarr has no labels")
    p.add_argument("--depth-min", type=float, default=0.05)
    p.add_argument("--depth-max", type=float, default=3.0)
    p.add_argument("--main-hw", type=int, nargs=2, default=[1440, 1920], metavar=("H", "W"))
    p.add_argument("--skip-error-correction", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--sidecar-only", action="store_true", help="only rewrite meta/iphumi.json of an existing dataset")
    a = p.parse_args(argv)
    if a.sidecar_only:
        rewrite_sidecar(a.zarr, a.out, a.demos_dir, a.side, a.stride, a.default_task, tuple(a.main_hw),
                        a.skip_error_correction)
        return
    convert(
        a.zarr, a.out, a.repo_id, a.demos_dir, a.side, a.stride, a.default_task,
        (a.depth_min, a.depth_max), tuple(a.main_hw), a.skip_error_correction, overwrite=a.overwrite,
    )


if __name__ == "__main__":
    main()