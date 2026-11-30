"""Make model-sized camera frames from a recorded run, offline: any preset, any augmentations, as often as needed.

A demonstration's camera is kept at full resolution (runs/frames/<run>/full.mp4, with full.jsonl saying which bridge
step each frame was captured at; see bridge/camera_stream.py). This reads that video once, front to back, and writes
the frames the run uses, made with ``imageproc.preprocess`` (the same function live inference calls), optionally
augmented. Runs recorded before full-resolution capture (preview JPEGs only) work too, from their 480 px previews.

    .venv-lerobot/bin/python -m yam_console.frames demo-2026-11-18T17-02-11 --preset policy_224
    .venv-lerobot/bin/python -m yam_console.frames demo-... --preset act_96 --augment color_jitter,shift --copies 4
    .venv-lerobot/bin/python -m yam_console.frames --list

Output, runs/datasets/<preset>/<run>/: ``NNNNN.jpg`` per camera frame the run uses (unaugmented), ``aug-K/NNNNN.jpg``
per augmented copy K, and ``meta.json`` with ``frame`` (the camera frame index per bridge step, as in the run's own
camera.frame), the preset, source size, augmentations and seed. Augmented copies are reproducible from the seed.

Training code can skip the files and use ``iter_frames`` / ``step_frames`` directly.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np

from yam_console import imageproc

REPO = Path(__file__).resolve().parent.parent
ROLLOUTS = REPO / "runs" / "rollouts"
FRAMES = REPO / "runs" / "frames"
DATASETS = REPO / "runs" / "datasets"


def load_run(run_id: str) -> dict:
    path = ROLLOUTS / f"{run_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"no run {run_id} in {ROLLOUTS.relative_to(REPO)}")
    return json.loads(path.read_text())


def camera_source(run: dict) -> Tuple[Path, Optional[Path]]:
    """(the run's frame folder, its full-resolution video or None if it only has preview JPEGs)."""
    cam = run.get("camera") or {}
    folder = FRAMES / str(cam.get("demo") or run.get("summary", {}).get("id", ""))
    video = folder / cam["video"] if cam.get("video") else None
    return folder, (video if video is not None and video.exists() else None)


def iter_frames(run: dict, wanted: Optional[Sequence[int]] = None) -> Iterator[Tuple[int, np.ndarray]]:
    """(camera frame index, RGB uint8 at the best resolution kept) for the run's frames, in order.

    ``wanted``: only these indices (the video is still decoded front to back: H.264 seeks are slow and inexact)."""
    import cv2

    folder, video = camera_source(run)
    want = None if wanted is None else set(int(i) for i in wanted)
    last = max(want) if want else None
    if video is not None:
        cap = cv2.VideoCapture(str(video))
        try:
            i = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if want is None or i in want:
                    yield i, bgr[:, :, ::-1]
                if last is not None and i >= last:
                    break
                i += 1
        finally:
            cap.release()
        return
    for path in sorted(folder.glob("[0-9]*.jpg")):
        i = int(path.stem)
        if want is None or i in want:
            bgr = cv2.imread(str(path))
            if bgr is not None:
                yield i, bgr[:, :, ::-1]


def step_frames(run: dict, preset: str) -> Iterator[Tuple[int, np.ndarray]]:
    """(bridge step index, preprocessed RGB) for every step of the run: the newest frame captured by that step."""
    per_step = list((run.get("camera") or {}).get("frame") or [])
    cache = {i: imageproc.preprocess(rgb, preset) for i, rgb in iter_frames(run, sorted(set(per_step)))}
    for step, i in enumerate(per_step):
        if i in cache:
            yield step, cache[i]


def export(run_id: str, preset: str, augment: Sequence[str] = (), copies: int = 1, seed: int = 0,
           vary: str = "frame", out: Path = DATASETS, quality: int = 95) -> Path:
    """Write the run's frames for ``preset`` (and ``copies`` augmented copies) to out/<preset>/<run>/."""
    import cv2

    if preset not in imageproc.PRESETS:
        raise ValueError(f"no preset {preset!r}; known: {', '.join(imageproc.PRESETS)}")
    for name in augment:
        if name not in imageproc.AUGMENTATIONS:
            raise ValueError(f"no augmentation {name!r}; known: {', '.join(imageproc.AUGMENTATIONS)}")
    run = load_run(run_id)
    per_step = list((run.get("camera") or {}).get("frame") or [])
    if not per_step:
        raise RuntimeError(f"{run_id} has no camera frames")
    folder, video = camera_source(run)
    dest = out / preset / run_id
    dest.mkdir(parents=True, exist_ok=True)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    n_aug = copies if augment else 0
    for k in range(n_aug):
        (dest / f"aug-{k}").mkdir(exist_ok=True)
    used = sorted(set(per_step))
    t0, n, src_size = time.monotonic(), 0, None
    for i, rgb in iter_frames(run, used):
        src_size = src_size or [int(rgb.shape[1]), int(rgb.shape[0])]
        img = imageproc.preprocess(rgb, preset)
        cv2.imwrite(str(dest / f"{i:05d}.jpg"), img[:, :, ::-1], params)
        for k in range(n_aug):
            # One stream per (seed, copy, frame) so any frame regenerates alone; "run" keeps one draw for the whole run.
            rng = np.random.default_rng([seed, k] if vary == "run" else [seed, k, i])
            aug = imageproc.augment(img, augment, rng)
            cv2.imwrite(str(dest / f"aug-{k}" / f"{i:05d}.jpg"), aug[:, :, ::-1], params)
        n += 1
    missing = sorted(set(used) - {int(p.stem) for p in dest.glob("[0-9]*.jpg")})
    p = imageproc.PRESETS[preset]
    meta = {
        "run": run_id, "preset": preset, "size": list(p.size), "crop": p.crop,
        "source": "full.mp4" if video is not None else "preview jpeg", "source_size": src_size,
        "hz": run.get("hz"), "steps": len(per_step), "frame": per_step, "frames_written": n, "missing": missing,
        "augment": list(augment), "copies": n_aug, "seed": seed, "vary": vary,
        "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (dest / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{run_id}: {n} frames from {meta['source']} {src_size} -> {preset} {p.size}"
          + (f", {n_aug} augmented cop{'ies' if n_aug != 1 else 'y'} ({', '.join(augment)})" if n_aug else "")
          + f" in {time.monotonic() - t0:.1f} s -> {dest.relative_to(REPO) if dest.is_relative_to(REPO) else dest}"
          + (f"  ({len(missing)} frames missing from the source)" if missing else ""))
    return dest


def list_runs() -> List[str]:
    rows = []
    for path in sorted(ROLLOUTS.glob("*.json")):
        if path.name == "index.json":
            continue
        try:
            run = json.loads(path.read_text())
        except ValueError:
            continue
        if not run.get("camera"):
            continue
        _, video = camera_source(run)
        cam = run["camera"]
        size = cam.get("size")
        rows.append(f"{path.stem:40s} {run.get('steps', 0):6d} steps  "
                    + (f"full.mp4 {size[0]}x{size[1]}" if video is not None and size else "previews only"))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="*", help="run ids (runs/rollouts/<id>.json)")
    ap.add_argument("--preset", default="policy_224", help=f"one of: {', '.join(imageproc.PRESETS)}")
    ap.add_argument("--augment", default="", help=f"comma-separated, in order: {', '.join(imageproc.AUGMENTATIONS)}")
    ap.add_argument("--copies", type=int, default=1, help="augmented copies per frame (with --augment)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vary", choices=("frame", "run"), default="frame",
                    help="draw augmentation parameters per frame, or once per run (consistent lighting over a demo)")
    ap.add_argument("--out", type=Path, default=DATASETS)
    ap.add_argument("--list", action="store_true", help="list runs with camera frames")
    ap.add_argument("--presets", action="store_true", help="list the presets")
    a = ap.parse_args(argv)
    if a.presets:
        for name, p in imageproc.PRESETS.items():
            print(f"{name:12s} {p.size[0]}x{p.size[1] or 'auto'} crop={p.crop}  {p.note}")
        return 0
    if a.list or not a.runs:
        print("\n".join(list_runs()) or "No runs with camera frames.")
        return 0
    aug = [s for s in a.augment.split(",") if s]
    for rid in a.runs:
        export(rid, a.preset, aug, a.copies, a.seed, a.vary, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
