"""How well the sim's phone camera matches the real one: render the scene at the joints a real run logged and compare
with the frame the real camera gave at that step.

    python bridge/sim_validate_camera.py
    python bridge/sim_validate_camera.py --depth

For real runs whose tape and bowl positions were measured (scene.json), frames from the start of each run (before the
first grasp, so the tape and bowl are still where they were measured) are rendered from the measured joints and
compared with the recorded video frame:

  fingers   dark finger pixels in the bottom of the picture: they are fixed to the camera, so this checks the camera
            mount in the model (position and 20 deg tilt) independently of everything else
  tape      blue pixels: centroid offset (px) and overlap (IoU)
  bowl      white pixels below the table's far edge: centroid offset and IoU
  far edge  the image row of the table's far edge, from the edge strength per row, in the middle third of the picture
  edges     median distance (px) from each strong edge in the render to the nearest edge in the real frame

The camera's age (how long before the logged step a frame was taken) is found by rendering moving frames at several
ages and keeping the one whose tape and bowl masks overlap best. Note the tape and bowl positions were measured from
these same runs' frames, so their offsets check consistency across poses, not the placement itself.
"""

from __future__ import annotations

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

OUT = sw.SCENE_DIR.parent / "camera_check"


def masks(bgr: np.ndarray, below: int = 0) -> dict:
    """Blue tape, white bowl and the grey/black fingers, only below image row ``below`` (the table's far edge)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    H = bgr.shape[0]
    rows = np.arange(H)[:, None]
    blue = (h > 95) & (h < 130) & (s > 70) & (v > 60)
    white = (s < 50) & (v > 150) & (rows > below)
    blue &= rows > below
    dark = (v < 85) & (s < 90) & (rows > H * 0.55)
    k = np.ones((5, 5), np.uint8)
    return {n: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
            for n, m in (("tape", blue), ("bowl", white), ("fingers", dark))}


def far_edge_row(bgr: np.ndarray):
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(float)
    gy = np.abs(np.diff(g, axis=0))[:, 320:640].mean(1)
    gy[:150] = 0
    gy[600:] = 0
    r = int(np.argmax(gy))
    return r if gy[r] > 6 else None


def edge_dist(a: np.ndarray, b: np.ndarray) -> float:
    ea = cv2.Canny(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), 60, 160) > 0
    eb = cv2.Canny(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), 60, 160) > 0
    if ea.sum() < 50 or eb.sum() < 50:
        return float("nan")
    dt = cv2.distanceTransform((~eb).astype(np.uint8), cv2.DIST_L2, 3)
    return float(np.median(dt[ea]))


GROUPS = {"fingers": ("tpu_finger", "umi_adapter", "i2rt_rack"), "tape": ("tape_", "core_"), "bowl": ("bowl_visual",),
          "table_far_edge": ("table_top_visual",)}


def group_masks(model, seg: np.ndarray) -> dict:
    """Pixel masks of each object group from MuJoCo's segmentation render (geom ids)."""
    import mujoco

    ids = seg[..., 0]
    names = {g: model.geom(g).name for g in np.unique(ids) if g >= 0 and seg[..., 1].max() >= 0}
    out = {}
    for grp, prefixes in GROUPS.items():
        keep = [g for g, n in names.items() if n.startswith(prefixes)]
        out[grp] = np.isin(ids, keep) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
    return out


def boundary_distance(real: np.ndarray, mask: np.ndarray, top_only: bool = False):
    """Median and 90th-percentile distance (px) from the sim object's outline to the nearest edge in the real frame.
    The image border is not an outline. top_only: just the upper outline (the table's far edge)."""
    if mask.sum() < 200:
        return None
    m = mask.astype(np.uint8)
    edge = (cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) & (m > 0)
    if top_only:
        first = np.argmax(mask, axis=0)
        edge = np.zeros_like(mask)
        cols = np.nonzero(mask.any(0))[0]
        edge[first[cols], cols] = True
    edge[:3, :] = edge[-3:, :] = False
    edge[:, :3] = edge[:, -3:] = False
    if edge.sum() < 30:
        return None
    gray = cv2.GaussianBlur(cv2.cvtColor(real, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    er = cv2.Canny(gray, 30, 90) > 0
    dt = cv2.distanceTransform((~er).astype(np.uint8), cv2.DIST_L2, 3)
    d = dt[edge]
    return {"median": float(np.median(d)), "p90": float(np.percentile(d, 90))}


def compare(real: np.ndarray, sim: np.ndarray) -> dict:
    es = far_edge_row(sim)
    below = (es or 0) + 5
    mr, ms = masks(real, below), masks(sim, below)
    out = {}
    for n in ("tape", "bowl", "fingers"):
        a, b = mr[n], ms[n]
        if a.sum() < 300 or b.sum() < 300:
            out[n] = None
            continue
        ca = np.array(np.nonzero(a)[::-1]).mean(1)
        cb = np.array(np.nonzero(b)[::-1]).mean(1)
        out[n] = {"iou": float((a & b).sum() / (a | b).sum()), "dx": float(cb[0] - ca[0]), "dy": float(cb[1] - ca[1])}
    er = far_edge_row(real)
    out["far_edge_drow"] = None if er is None or es is None else es - er
    out["edge_px"] = edge_dist(sim, real)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    params = sw.Params.load()
    scene = sw.Scene.load()
    world = sr.World(params, scene)
    lay = sr.real_layouts()
    runs = [r for r, v in lay.items() if v.get("tape_quality") == "good" and v.get("bowl_quality") in ("good", "weak")]
    from yam_console import kinematics_core as kc

    import mujoco

    segr = mujoco.Renderer(world.plant.model, 720, 960)
    segr.enable_segmentation_rendering()
    results, ages = [], {}
    age_grid = [0.0, 0.05, 0.1, 0.15, 0.2]
    for run in sorted(runs):
        f = sr.real_log_path(run)
        d = np.load(f)
        if "video_step" not in d.files or len(d["step"]) < 50:
            continue
        cap = cv2.VideoCapture(str(f.with_suffix(".mp4")))
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        vs = d["video_step"][:nfr]
        steps, M = d["step"], d["measured"]
        g = M[:, 6]
        closed = np.nonzero((g < 0.5) & (np.maximum.accumulate(g) > 0.8))[0]
        last = steps[closed[0]] - 10 if len(closed) else steps[-1]
        pick = [i for i in range(len(vs)) if steps[0] + 5 <= vs[i] <= last]
        if not pick:
            continue
        pick = pick[:: max(1, len(pick) // 8)][:8]
        L = lay[run]
        world.place(M[0], L["tape_xy"], L["bowl_xy"])
        for i in pick:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = cap.read()
            if not ok:
                continue
            real = fr[:720]
            row = int(np.searchsorted(steps, vs[i]))
            speed = float(np.linalg.norm(M[min(row + 1, len(M) - 1), :6] - M[max(row - 1, 0), :6]) * 10)
            best = None
            per_age = {}
            for age in age_grid:
                t = row - age * 20
                q = np.array([np.interp(t, np.arange(len(M)), M[:, j]) for j in range(7)])
                world.plant.reset(q, None) if False else None
                world.plant.data.qpos[world.plant.jadr] = q[:6]
                world.plant.data.qpos[world.plant.fadr] = q[6] * sw.FINGER_TRAVEL
                world.renderer.snaps = [(0.0, world.plant.data.qpos.copy())]
                sim = world.renderer.main(0.0)[:, :, ::-1]
                c = compare(real, np.ascontiguousarray(sim))
                score = np.nanmean([c[n]["iou"] for n in ("tape", "bowl") if c[n]] or [np.nan])
                per_age[age] = (score, c, sim)
            if speed > 0.15:  # moving: this frame says something about the camera's age
                for age, (sc, _, _) in per_age.items():
                    ages.setdefault(age, []).append(sc)
            sc, c, sim = per_age[params.camera_age if params.camera_age in per_age else 0.1]
            t = row - params.camera_age * 20
            q = np.array([np.interp(t, np.arange(len(M)), M[:, j]) for j in range(7)])
            world.plant.data.qpos[world.plant.jadr] = q[:6]
            world.plant.data.qpos[world.plant.fadr] = q[6] * sw.FINGER_TRAVEL
            mujoco.mj_forward(world.plant.model, world.plant.data)
            segr.update_scene(world.plant.data, camera=world.renderer.cam_main, scene_option=world.renderer.opt)
            gm_ = group_masks(world.plant.model, segr.render())
            c["outline_px"] = {g: boundary_distance(real, m_, top_only=(g == "table_far_edge")) for g, m_ in gm_.items()}
            c.update({"run": run, "frame": int(i), "step": int(vs[i]), "joint_speed": speed})
            results.append(c)
            if len([r for r in results if r["run"] == run]) <= 2:
                over = cv2.addWeighted(real, 0.5, np.ascontiguousarray(sim), 0.5, 0)
                er = cv2.Canny(cv2.cvtColor(np.ascontiguousarray(sim), cv2.COLOR_BGR2GRAY), 60, 160) > 0
                over[er] = (0, 255, 255)
                cv2.imwrite(str(OUT / f"overlay_{run}_{i:04d}.jpg"), np.hstack([real, np.ascontiguousarray(sim), over]))

    def stat(key, sub):
        v = [r[key][sub] for r in results if r.get(key)]
        return {"n": len(v), "median": float(np.median(v)), "p90_abs": float(np.percentile(np.abs(v), 90))} if v else None

    summary = {"frames": len(results), "runs": len({r["run"] for r in results}), "camera_age_s": params.camera_age}
    for n in ("tape", "bowl", "fingers"):
        summary[n] = {"iou": stat(n, "iou"), "dx_px": stat(n, "dx"), "dy_px": stat(n, "dy")}
    fe = [r["far_edge_drow"] for r in results if r["far_edge_drow"] is not None]
    ed = [r["edge_px"] for r in results if np.isfinite(r["edge_px"])]
    summary["far_edge_drow_px"] = {"n": len(fe), "median": float(np.median(fe)) if fe else None,
                                   "p90_abs": float(np.percentile(np.abs(fe), 90)) if fe else None}
    summary["edge_chamfer_px_median"] = float(np.median(ed)) if ed else None
    for g in GROUPS:
        v = [r["outline_px"][g]["median"] for r in results if r.get("outline_px", {}).get(g)]
        summary[f"outline_to_real_edge_px_{g}"] = ({"n": len(v), "median": float(np.median(v)),
                                                    "p90": float(np.percentile(v, 90))} if v else None)
    summary["age_scan_mean_iou"] = {str(a): float(np.nanmean(v)) for a, v in sorted(ages.items())}
    summary["age_scan_n_moving_frames"] = len(next(iter(ages.values()), []))
    (OUT / "camera_check.json").write_text(json.dumps({"summary": summary, "frames": results}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__" and "--depth" not in sys.argv:
    main()


def depth_check():
    """Sim depth (256 x 192, as the policy gets it) against the real ARKit depth of the runs whose depth is metric
    (204412..205634; later runs were not, see scene.json depth_sources), at each observation before the first grasp,
    posed with the joints one step before the observation (the depth lag found in scene.json)."""
    import mujoco

    params, scene = sw.Params.load(), sw.Scene.load()
    world = sr.World(params, scene)
    lay = sr.real_layouts()
    rows = []
    for run in sorted(lay):
        if not ("204412" <= run <= "205634"):
            continue
        d = np.load(sr.real_log_path(run))
        if "chunk_depth" not in d.files:
            continue
        steps, M = d["step"], d["measured"]
        L = lay[run]
        world.place(M[0], L["tape_xy"], L["bowl_xy"])
        g = M[:, 6]
        closed = np.nonzero((g < 0.5) & (np.maximum.accumulate(g) > 0.8))[0]
        last = steps[closed[0]] if len(closed) else steps[-1]
        for i, k0 in enumerate(d["chunk_k0"]):
            if k0 > last:
                break
            row = int(np.searchsorted(steps, k0)) - 1
            q = M[max(row, 0)]
            world.plant.data.qpos[world.plant.jadr] = q[:6]
            world.plant.data.qpos[world.plant.fadr] = q[6] * sw.FINGER_TRAVEL
            mujoco.mj_forward(world.plant.model, world.plant.data)
            world.renderer.snaps = [(0.0, world.plant.data.qpos.copy())]
            sim = world.renderer.depth_map(0.0)
            real = d["chunk_depth"][i].astype(np.float32)
            ok = np.isfinite(real) & (real > 0.05) & (real < 1.0) & (sim < 1.0)
            if ok.sum() < 500:
                continue
            diff = sim[ok] - real[ok]
            rows.append({"run": run, "k0": int(k0), "median_diff_mm": float(np.median(diff) * 1000),
                         "median_abs_diff_mm": float(np.median(np.abs(diff)) * 1000),
                         "p90_abs_diff_mm": float(np.percentile(np.abs(diff), 90) * 1000),
                         "K_real": d["chunk_depth_K"][i].round(2).tolist()})
            if len(rows) % 15 == 1:
                vis = np.hstack([real, sim, np.abs(sim - real) * 5])
                vis = (np.clip(vis / 1.0, 0, 1) * 255).astype(np.uint8)
                cv2.imwrite(str(OUT / f"depth_{run}_{int(k0)}.png"), cv2.resize(vis, (768 * 2, 192 * 2), interpolation=cv2.INTER_NEAREST))
    s = {"views": len(rows), "runs": len({r["run"] for r in rows}),
         "median_signed_diff_mm": float(np.median([r["median_diff_mm"] for r in rows])),
         "median_abs_diff_mm": float(np.median([r["median_abs_diff_mm"] for r in rows])),
         "p90_of_view_p90_abs_diff_mm": float(np.percentile([r["p90_abs_diff_mm"] for r in rows], 90)),
         "sim_K": sr._Frame().intrinsics_at(256, 192).round(2).tolist()}
    (OUT / "depth_check.json").write_text(json.dumps({"summary": s, "views": rows}, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__" and "--depth" in sys.argv:
    depth_check()
