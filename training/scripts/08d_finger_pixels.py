"""How much of the policy's picture changes when the fingers open or close? (Test 5 of the relabel check.)

Two measurements, because the gripper calibration recordings are filmed with the ULTRAWIDE camera while the policy
sees the MAIN camera (1920x1440 letterboxed into 448x448: picture rows 56..391, black bars above and below).

A. Calibration recordings (data/raw/tape-bowl/*grippercalibration_right, ultrawide 640x480). The finger opening of
   each frame is read from how dark the bottom centre of the frame is (the fingers meet there when closed; the
   finger tags are mostly cut off by the frame edge, so they cannot be used). Fully open = the 5% lightest frames,
   fully closed = the 5% darkest. From those, the open/closed pair whose background
   (the top third of the frame, where the fingers never are) differs least is compared. The ultrawide frame is
   mapped into the policy's view with the two cameras' intrinsics only (K_main from meta/iphumi.json, the
   ultrawide's from the recording), as if both cameras sat at the same point looking the same way. A pixel "changes
   noticeably" when its mean absolute RGB difference is above --threshold (0..255). The same measure on the
   background band gives the change that camera motion alone causes.
B. Demonstration frames (main camera, exactly the policy's pictures). Finger pixels are pixels that are near-black
   (all channels below --dark) in more than 60% of frames of a class: open (width >= 90 mm), closed on nothing
   (width <= 3 mm) or closed on the tape (6..16 mm). The changed area is the pixels in one mask and not the other,
   inside the picture rows. Tape pixels (blue: b > r + 40 and b > g + 10) present in more than 50% of a class's
   frames are counted the same way, since the tape between the fingers is the other thing a close changes.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy import ndimage

POLICY = 448
PIC_TOP, PIC_BOT = 56, 392  # 1920x1440 letterboxed into 448: 448 x 336 picture


def read_video(path: str) -> np.ndarray:
    with av.open(path) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def centre_closedness(frames: np.ndarray) -> np.ndarray:
    """Per frame: share of near-black pixels in a box at the bottom centre of the ultrawide frame (x 45..55%,
    y 69..88%), where the two fingers meet when closed and the table shows when open. High = closed."""
    h, w = frames.shape[1:3]
    box = frames[:, int(0.69 * h):int(0.88 * h), int(0.45 * w):int(0.55 * w)]
    return (box < 60).all(axis=-1).mean(axis=(1, 2))


def ultrawide_to_policy(frame: np.ndarray, K_u: np.ndarray, K_m: np.ndarray, main_hw=(1440, 1920)) -> np.ndarray:
    """The policy's 448x448 view rebuilt from an ultrawide frame (same centre, intrinsics only, bilinear)."""
    Hm, Wm = main_hw
    s = POLICY / Wm  # letterbox scale
    out = np.zeros((POLICY, POLICY, 3), np.uint8)
    v, u = np.mgrid[PIC_TOP:PIC_BOT, 0:POLICY].astype(float)
    um, vm = (u + 0.5) / s - 0.5, (v - PIC_TOP + 0.5) / s - 0.5
    x, y = (um - K_m[0, 2]) / K_m[0, 0], (vm - K_m[1, 2]) / K_m[1, 1]
    uu, vu = K_u[0, 2] + K_u[0, 0] * x, K_u[1, 2] + K_u[1, 1] * y
    for ch in range(3):
        out[PIC_TOP:PIC_BOT, :, ch] = np.clip(ndimage.map_coordinates(frame[..., ch].astype(float), [vu, uu], order=1),
                                              0, 255).astype(np.uint8)
    return out


def describe(mask: np.ndarray) -> dict:
    pic = mask[PIC_TOP:PIC_BOT]
    if not pic.any():
        return {"changed_frac_of_picture": 0.0, "changed_frac_of_448": 0.0, "rows": "", "cols": ""}
    r, c = np.nonzero(mask)
    return {"changed_frac_of_picture": float(pic.mean()), "changed_frac_of_448": float(mask.mean()),
            "rows": f"{r.min()}-{r.max()}", "cols": f"{c.min()}-{c.max()}",
            "frac_in_bottom_quarter_of_picture": float(mask[PIC_BOT - 84:PIC_BOT].sum() / max(mask.sum(), 1))}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/tape-bowl")
    p.add_argument("--root", default="data/lerobot/tape-bowl-v3")
    p.add_argument("--repo-id", default="local/iphumi-tape-bowl-v3")
    p.add_argument("--threshold", type=float, default=25.0)
    p.add_argument("--dark", type=int, default=60)
    p.add_argument("--frames-per-class", type=int, default=400)
    p.add_argument("--out-dir", default="outputs/eval/relabel_validation")
    a = p.parse_args()
    out = Path(a.out_dir)
    side = json.loads((Path(a.root) / "meta" / "iphumi.json").read_text())
    K_m = np.array(side["K_main"])

    rows = []
    example = None
    seen = set()
    for d in sorted(glob.glob(f"{a.raw}/*grippercalibration_right")):
        meta = json.loads(Path(glob.glob(f"{d}/*.json")[0]).read_text())
        vid = glob.glob(f"{d}/*_ultrawidergb.mp4")[0]
        size = Path(vid).stat().st_size
        stand_in = Path(d, "STAND_IN_README.txt").exists()
        frames = read_video(vid)
        K_u = np.array(meta["ultrawideCameraIntrinsics"])
        shut = centre_closedness(frames)
        closed_i = np.nonzero(shut >= np.percentile(shut, 95))[0]
        open_i = np.nonzero(shut <= np.percentile(shut, 5))[0]
        top = slice(0, frames.shape[1] // 3)
        best = min(((float(np.abs(frames[i, top].astype(int) - frames[j, top].astype(int)).mean()), i, j)
                    for i in open_i for j in closed_i))
        _, io, ic = best
        po, pc = ultrawide_to_policy(frames[io], K_u, K_m), ultrawide_to_policy(frames[ic], K_u, K_m)
        diff = np.abs(po.astype(int) - pc.astype(int)).mean(axis=-1)
        mask = diff > a.threshold
        mask[:PIC_TOP] = mask[PIC_BOT:] = False
        bg = mask[PIC_TOP:PIC_TOP + 112]  # top third of the picture: no fingers there
        r = {"source": "calibration_ultrawide_mapped", "recording": Path(d).name, "session": meta.get("sessionName"),
             "stand_in_copy": stand_in, "duplicate_of_previous": (size, len(frames)) in seen,
             "n_frames": len(frames), "centre_dark_open": float(shut[io]), "centre_dark_closed": float(shut[ic]),
             "open_frame": int(io), "closed_frame": int(ic), "background_changed_frac": float(bg.mean()),
             **describe(mask)}
        seen.add((size, len(frames)))
        rows.append(r)
        print(f"{Path(d).name[:60]:60s} open f{io} closed f{ic}: changed {100 * r['changed_frac_of_picture']:.1f}% of "
              f"picture (rows {r['rows']}, cols {r['cols']}), background band {100 * r['background_changed_frac']:.1f}%"
              + ("  [stand-in copy]" if stand_in else ""))
        if example is None and not stand_in:
            example = (po, pc, mask)

    # B. demonstration frames, main camera
    from lerobot.datasets import LeRobotDataset
    import pyarrow.dataset as pads
    t = pads.dataset(Path(a.root) / "data", format="parquet").to_table(columns=["index", "episode_index", "action"]).sort_by("index")
    w = np.asarray(t.column("action").combine_chunks().flatten()).reshape(t.num_rows, -1)[:, 9]
    rng = np.random.default_rng(0)
    classes = {"open": np.nonzero(w >= 0.090)[0], "closed_on_nothing": np.nonzero(w <= 0.003)[0],
               "closed_on_tape": np.nonzero((w >= 0.006) & (w <= 0.016))[0]}
    ds = LeRobotDataset(a.repo_id, root=a.root)
    masks, tape = {}, {}
    for nm, idx in classes.items():
        pick = rng.choice(idx, min(a.frames_per_class, len(idx)), replace=False)
        dark, blue = np.zeros((POLICY, POLICY)), np.zeros((POLICY, POLICY))
        for i in pick:
            im = (ds[int(i)]["observation.images.wrist"].permute(1, 2, 0).numpy() * 255)
            dark += (im < a.dark).all(axis=-1)
            blue += (im[..., 2] > im[..., 0] + 40) & (im[..., 2] > im[..., 1] + 10)
        masks[nm], tape[nm] = dark / len(pick) > 0.6, blue / len(pick) > 0.5
        for mk in (masks[nm], tape[nm]):
            mk[:PIC_TOP] = mk[PIC_BOT:] = False
        print(f"main camera, {nm}: {len(pick)} frames from {len(np.unique(t.column('episode_index').to_numpy()[pick]))} "
              f"episodes; finger pixels {100 * masks[nm][PIC_TOP:PIC_BOT].mean():.2f}% of picture, tape pixels "
              f"{100 * tape[nm][PIC_TOP:PIC_BOT].mean():.2f}%")
    for nm in ("closed_on_tape",):
        ch = (masks["open"] ^ masks[nm]) | (tape[nm] & ~tape["open"])
        rT = {"source": "dataset_main_camera_open_vs_tape", "recording": "tape-bowl-v3 frames", "session": "all",
              "finger_frac_open": float(masks["open"][PIC_TOP:PIC_BOT].mean()),
              "finger_frac_closed": float(masks[nm][PIC_TOP:PIC_BOT].mean()),
              "tape_frac_closed": float(tape[nm][PIC_TOP:PIC_BOT].mean()), **describe(ch)}
        print(f"main camera, open vs closed on tape (fingers moved or tape appeared): {100 * rT['changed_frac_of_picture']:.2f}% "
              f"of picture, rows {rT['rows']}, cols {rT['cols']}")
    changed = masks["open"] ^ masks["closed_on_nothing"]
    rB = {"source": "dataset_main_camera_dark_masks", "recording": "tape-bowl-v3 frames", "session": "all",
          "n_frames": sum(min(a.frames_per_class, len(v)) for v in classes.values()),
          "finger_frac_open": float(masks["open"][PIC_TOP:PIC_BOT].mean()),
          "finger_frac_closed": float(masks["closed_on_nothing"][PIC_TOP:PIC_BOT].mean()), **describe(changed)}
    rows.append(rB)
    rows.append(rT)
    print(f"main camera: pixels that are finger in one state and not the other: {100 * rB['changed_frac_of_picture']:.2f}% "
          f"of picture, rows {rB['rows']}, cols {rB['cols']}")

    keys = sorted({k for r in rows for k in r}, key=lambda k: [k2 for r in rows for k2 in r].index(k))
    with (out / "t5_finger_pixels.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(keys)
        for r in rows:
            wr.writerow([f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, "") for k in keys])
    po, pc, mask = example
    Image.fromarray(np.concatenate([po, pc], axis=1)).save(out / "t5_calibration_open_closed_policy_view.png")
    ov = pc.copy()
    ov[mask] = (0.5 * ov[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    dm = np.zeros((POLICY, POLICY, 3), np.uint8)
    dm[masks["open"]] = (0, 200, 0)
    dm[masks["closed_on_nothing"]] = (200, 0, 200)
    dm[masks["open"] & masks["closed_on_nothing"]] = (200, 200, 200)
    Image.fromarray(np.concatenate([ov, dm], axis=1)).save(out / "t5_changed_pixels.png")
    print(f"saved {out / 't5_calibration_open_closed_policy_view.png'} and {out / 't5_changed_pixels.png'}")


if __name__ == "__main__":
    main()
