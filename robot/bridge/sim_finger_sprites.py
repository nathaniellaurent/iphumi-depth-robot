"""The fingers as the real phone camera sees them, cut from the real runs' videos, for the sim's camera picture.

    python bridge/sim_finger_sprites.py            build the bank from half the runs, check it on the other half
    python bridge/sim_finger_sprites.py --all      build it from every run (what the sim uses), and check it again

The fingers are bolted to the phone, so in the picture they depend only on the gripper opening (and a little on the
light). For each band of opening (0.03 of the command, about 3 mm of gap), this script takes the per-pixel median
of the real frames at that opening in which the arm was nearly still (no motion blur). The finger pixels come out
clean, the changing background does not.

A pixel belongs to a finger (the sprite's alpha) if two things hold: it lies inside the sim's own outline of that
finger, grown by 6 px, and it changed little across the band's frames. Left and right fingers are kept apart, each
with the point where the sim projects it, so that sim_world.Renderer.post can shift each finger to an opening
between two bands.

The check compares real frames with the sim's picture at the same logged pose and opening, on runs not used to build
the bank. It measures the finger region in two ways, with the plain render and with the sprites:
  * mean absolute pixel error;
  * IoU of the dark-finger masks.
It writes side-by-side crops (real | plain render | sprites) for openings from open to closed.

Output: bridge/sim_scene/textures/finger_sprites.npz, finger_check_*.json, finger_check_*.jpg.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import sim_rollout as sr  # noqa: E402
import sim_world as sw  # noqa: E402

STEP = 0.03
BANDS = np.round(np.arange(0.0, 1.0001, STEP), 3)
TOP = 300  # rows above this never hold a finger
GRID = np.round(np.arange(0.0, 1.0001, 0.01), 3)  # openings at which the sim's finger positions are tabulated
_W = {}


def world():
    import mujoco

    if not _W:
        p = sw.Params.load()
        p.finger_sprites = False
        w = sr.World(p, sw.Scene.load())
        r = mujoco.Renderer(w.plant.model, 720, 960)
        r.enable_segmentation_rendering()
        _W.update(w=w, r=r)
    return _W["w"], _W["r"]


def pose(opening: float, q6=(0.0, 0.445, 0.14, 0.096, 0.0, 0.0)):
    import mujoco

    w, _ = world()
    d = w.plant.data
    d.qpos[w.plant.jadr] = q6
    d.qpos[w.plant.fadr] = opening * sw.FINGER_TRAVEL
    mujoco.mj_forward(w.plant.model, d)


def sim_masks(opening: float, q6=(0.0, 0.445, 0.14, 0.096, 0.0, 0.0)):
    """(left, right) finger pixel masks in the sim's camera at this opening (any arm pose gives the same)."""
    w, r = world()
    m = w.plant.model
    pose(opening, q6)
    r.update_scene(w.plant.data, camera=w.renderer.cam_main, scene_option=w.renderer.opt)
    seg = r.render()[..., 0]
    out = []
    for side in ("left", "right"):
        ids = [g for g in range(m.ngeom) if m.geom(g).name.endswith(side) and
               m.geom(g).name.startswith(("tpu_finger", "umi_adapter", "i2rt_rack"))]
        out.append(np.isin(seg, ids))
    return out


def centroid(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()]) if len(xs) else np.array([np.nan, np.nan])


def collect(runs, per_run=120, seed=0):
    """(opening, frame BGR 720x960, run, joints) of nearly still frames."""
    rng = np.random.default_rng(seed)
    out = []
    for f in runs:
        d = np.load(f)
        if "video_step" not in d.files or not f.with_suffix(".mp4").is_file() or len(d["step"]) < 50:
            continue
        steps, M = d["step"], d["measured"]
        vs = d["video_step"]
        cap = cv2.VideoCapture(str(f.with_suffix(".mp4")))
        n = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(vs))
        for i in np.sort(rng.choice(n, size=min(n, per_run), replace=False)):
            r = int(np.searchsorted(steps, vs[i]))
            if r < 2 or r >= len(steps) - 2 or abs(int(steps[r]) - int(vs[i])) > 1:
                continue
            speed = np.abs(M[r + 1, :6] - M[r - 1, :6]).max() * 10  # rad/s
            gspeed = abs(M[r + 1, 6] - M[r - 1, 6]) * 10
            if speed > 0.08 or gspeed > 0.3:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if ok:
                out.append((float(M[r, 6]), fr[:720], f.stem[-6:], M[r, :6].copy()))
    return out


def build(frames):
    bank = {"bands": [], "bgr": [], "alpha_l": [], "alpha_r": [], "c_l": [], "c_r": [], "n": []}
    for b in BANDS:
        fs = [f for f in frames if abs(f[0] - b) <= STEP / 2]
        if len(fs) < 12:
            continue
        a = np.stack([f[1][TOP:] for f in fs[:200]]).astype(np.float32)
        med = np.median(a, axis=0)
        spread = np.median(np.abs(a - med), axis=0).mean(axis=2)
        ml, mr = sim_masks(b)
        alphas = []
        for m in (ml, mr):
            grown = cv2.dilate(m.astype(np.uint8), np.ones((13, 13), np.uint8))[TOP:] > 0
            keep = grown & (spread < 22)
            keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
            keep &= grown
            alphas.append((cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 0.8) * 255).astype(np.uint8))
        bank["bands"].append(b)
        bank["bgr"].append(med.astype(np.uint8))
        bank["alpha_l"].append(alphas[0])
        bank["alpha_r"].append(alphas[1])
        bank["c_l"].append(centroid(ml))
        bank["c_r"].append(centroid(mr))
        bank["n"].append(len(fs))
        print(f"band {b:.2f}: {len(fs)} still frames", flush=True)
    cl, cr = zip(*[(centroid(l), centroid(r)) for l, r in (sim_masks(o) for o in GRID)])
    out = {k: np.array(v) for k, v in bank.items()}
    out.update(grid=GRID, grid_c_l=np.array(cl), grid_c_r=np.array(cr), top=np.array(TOP))
    return out


def finger_metrics(real, sim, ml, mr):
    """Mean absolute error (0..255) over the fingers' region and IoU of dark-finger masks there."""
    region = cv2.dilate((ml | mr).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    mae = float(np.abs(real.astype(np.float32) - sim.astype(np.float32))[region].mean())

    def dark(img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        return (hsv[..., 2] < 90) & (hsv[..., 1] < 130) & region

    a, b = dark(real), dark(sim)
    u = (a | b).sum()
    return mae, float((a & b).sum() / u) if u else float("nan")


def check(frames, tag):
    """Real frame vs sim picture at the same pose and opening, plain render and with sprites."""
    w, _ = world()
    rows, crops = [], {}
    for g, fr, run, q6 in frames:
        ml, mr = sim_masks(g, q6)
        w.renderer.snaps = [(0.0, w.plant.data.qpos.copy())]
        out = {}
        for mode in ("render", "sprites"):
            w.plant.p.finger_sprites = mode == "sprites"
            sim = np.ascontiguousarray(w.renderer.main(0.0)[:, :, ::-1])
            out[mode] = finger_metrics(fr, sim, ml, mr) + (sim,)
        w.plant.p.finger_sprites = False
        rows.append({"run": run, "opening": g, "mae_render": out["render"][0], "iou_render": out["render"][1],
                     "mae_sprites": out["sprites"][0], "iou_sprites": out["sprites"][1]})
        key = min((0.12, 0.35, 0.6, 0.92), key=lambda k: abs(k - g))
        if abs(key - g) < 0.04 and key not in crops:
            crops[key] = np.hstack([fr[TOP:], out["render"][2][TOP:], out["sprites"][2][TOP:]])
    for k, c in crops.items():
        cv2.imwrite(str(sw.SCENE_DIR / "textures" / f"finger_check_{tag}_open{k:.2f}.jpg"), cv2.resize(c, None, fx=0.5, fy=0.5))
    a = np.array([[r["mae_render"], r["iou_render"], r["mae_sprites"], r["iou_sprites"]] for r in rows])
    s = {"frames": len(rows), "mae_render_median": float(np.nanmedian(a[:, 0])), "iou_render_median": float(np.nanmedian(a[:, 1])),
         "mae_sprites_median": float(np.nanmedian(a[:, 2])), "iou_sprites_median": float(np.nanmedian(a[:, 3])),
         "openings_p10_p50_p90": np.percentile([r["opening"] for r in rows], [10, 50, 90]).round(2).tolist()}
    return s, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    runs = sorted(sr.REAL_RUNS.glob("iphumi_rollout-*.npz"))
    build_runs, test_runs = (runs, runs[1::2]) if args.all else (runs[::2], runs[1::2])
    bank = build(collect(build_runs))
    out = sw.SCENE_DIR / "textures" / "finger_sprites.npz"
    np.savez_compressed(out, **bank)
    sw.Renderer._sprites = None
    tag = "all" if args.all else "heldout"
    summary, rows = check(collect(test_runs, per_run=12, seed=1), tag)
    res = {"built_from_runs": len(build_runs), "checked_on_runs": len(test_runs), "held_out": not args.all,
           "bands": bank["bands"].tolist(), "frames_per_band": bank["n"].tolist(), "summary": summary, "frames": rows}
    (sw.SCENE_DIR / "textures" / f"finger_check_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
