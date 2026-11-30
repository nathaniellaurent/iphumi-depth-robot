"""Does the policy see the sim's camera picture the way it sees the real one? An open-loop probe.

    python bridge/sim_visual_probe.py --checkpoint <.../pretrained_model> [--runs 234558 ...]

For real runs, at observations shortly before the real arm's first close (and some earlier ones), the policy is given
the same state (measured joints, gripper) twice: once with the real camera frame (from the run's video), once with
the sim's render of the same pose. Same noise seed for both. Compared: the gripper width the policy plans (min over
the chunk, and at row 16) and how far down it plans to go (lowest planned fingertip height above the table). If the
sim frame changes those, the visual gap alone changes the policy's behaviour, whatever the physics does.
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
import iphumi_rollout as ir  # noqa: E402
import sim_rollout as sr  # noqa: E402
import sim_world as sw  # noqa: E402
from yam_console import kinematics_core as kc  # noqa: E402

OLD_RGB = ["234558", "234652", "234740", "234819", "234858", "234931", "235016", "235208"]


def blue(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[..., 0] > 95) & (hsv[..., 0] < 130) & (hsv[..., 1] > 70) & (hsv[..., 2] > 50)


def refit_tape(world, real_rgb, segr) -> dict:
    """Slide the sim tape over the table (coarse 1 cm grid, then 2.5 mm) to the spot where its pixels overlap the real
    frame's blue pixels best. The arm pose is left as it is. Returns how far it moved and the overlap before/after."""
    import mujoco

    import sim_validate_camera as vc

    m, d = world.plant.model, world.plant.data
    a = world.tape_adr
    real = cv2.resize(blue(real_rgb).astype(np.uint8), (480, 360), interpolation=cv2.INTER_NEAREST) > 0

    def score(xy):
        d.qpos[a:a + 2] = xy
        d.qpos[a + 2] = float(world.scene.table_z(*xy)) + 0.0005
        mujoco.mj_forward(m, d)
        segr.update_scene(d, camera=world.renderer.cam_main, scene_option=world.renderer.opt)
        sm = cv2.resize(vc.group_masks(m, segr.render())["tape"].astype(np.uint8), (480, 360),
                        interpolation=cv2.INTER_NEAREST) > 0
        u = (sm | real).sum()
        c = (np.array(np.nonzero(sm)[::-1]).mean(1) - np.array(np.nonzero(real)[::-1]).mean(1)) * 2 \
            if sm.any() and real.any() else np.array([np.nan, np.nan])
        return (float((sm & real).sum() / u) if u else 0.0), float(np.linalg.norm(c))

    xy0 = d.qpos[a:a + 2].copy()
    iou0, px0 = score(xy0)
    best = (iou0, xy0)
    for step, n in ((0.01, 4), (0.0025, 3)):
        c = best[1].copy()
        for dx in range(-n, n + 1):
            for dy in range(-n, n + 1):
                xy = c + step * np.array([dx, dy])
                sc = score(xy)[0]
                if sc > best[0]:
                    best = (sc, xy)
    iou1, px1 = score(best[1])
    return {"moved_mm": float(np.linalg.norm(best[1] - xy0) * 1000), "iou_before": iou0, "iou_after": iou1,
            "px_before": px0, "px_after": px1}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--runs", nargs="*", default=OLD_RGB)
    ap.add_argument("--denoise-steps", type=int, default=32)
    ap.add_argument("--per-run", type=int, default=6)
    ap.add_argument("--out", default=str(sw.SCENE_DIR.parent / "visual_probe.json"))
    ap.add_argument("--refit-tape", action="store_true",
                    help="move the sim tape, per frame, to where it best matches the real frame's blue pixels (the real "
                         "tape may have been pushed, and run placements carry ~1 cm error), to separate placement from looks")
    ap.add_argument("--hybrid", action="store_true", help="also real/sim pictures with the fingers or the bottom 40% swapped")
    ap.add_argument("--pairs", default="", help="also save every (real, sim) picture pair here, 480 x 360, as npz")
    ap.add_argument("--save-frames", default=str(sw.SCENE_DIR.parent / "visual_probe"))
    args = ap.parse_args()
    import torch

    PolicyClient = ir.load_policy_client(Path(ir.IPHUMI / "scripts" / "06_deploy_client.py"))
    client = PolicyClient(args.checkpoint, "put the tape in the bowl", "mps", denoise_steps=args.denoise_steps,
                          execution_horizon=16, rtc=True)
    arm = kc.load_arm(end_effector=sw.END_EFFECTOR)
    meta = json.loads((sr.REPO.parent / "training/data/lerobot/tape-bowl-v3/meta/iphumi.json").read_text())
    X = ir.tcp_in_site(arm, np.array(meta["tcp_pose_in_arkit_frame"]))
    gap = (-0.00104, 0.09396)
    wm = ir.WidthMap(scale=0.1027 / 0.092, offset=0.0, gap_range=gap)
    params, scene = sw.Params.load(), sw.Scene.load()
    world = sr.World(params, scene)
    lay = sr.real_layouts()
    Path(args.save_frames).mkdir(parents=True, exist_ok=True)
    rows, pairs, geo = [], [], []
    segr = None
    if args.refit_tape:
        import mujoco

        segr = mujoco.Renderer(world.plant.model, 720, 960)
        segr.enable_segmentation_rendering()
    for run in args.runs:
        f = sr.real_log_path(run)
        d = dict(np.load(f))
        steps, M = d["step"], d["measured"]
        ev = sr.close_events(d)
        k_close = ev[0]["step"] if ev else steps[-1]
        ks = [k for k in d["chunk_k0"] if k <= k_close]
        ks = ks[-args.per_run:]
        cap = cv2.VideoCapture(str(f.with_suffix(".mp4")))
        vs = d["video_step"]
        L = lay[run]
        world.place(M[0], L["tape_xy"], L["bowl_xy"])
        for k0 in ks:
            r = int(np.searchsorted(steps, k0))
            q, qp = M[r], M[max(r - 1, 0)]
            i = max(int(np.searchsorted(vs, k0, side="right")) - 1, 0)
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = cap.read()
            if not ok:
                continue
            real_rgb = np.ascontiguousarray(fr[:720, :, ::-1])
            qa = M[max(r - int(round(params.camera_age * 20)), 0)]
            world.plant.data.qpos[world.plant.jadr] = qa[:6]
            world.plant.data.qpos[world.plant.fadr] = qa[6] * sw.FINGER_TRAVEL
            world.renderer.snaps = [(0.0, world.plant.data.qpos.copy())]
            if args.refit_tape:  # from the run's measured placement every time
                world.plant.data.qpos[world.tape_adr:world.tape_adr + 2] = L["tape_xy"]
                fit = refit_tape(world, real_rgb, segr)
                geo.append({"run": run, "k0": int(k0), **fit})
                world.renderer.snaps = [(0.0, world.plant.data.qpos.copy())]
            sim = world.renderer.main(0.0)
            ok, jpg = cv2.imencode(".jpg", sim[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, params.jpeg_quality])
            sim_rgb = np.ascontiguousarray(cv2.imdecode(jpg, cv2.IMREAD_COLOR)[:, :, ::-1])
            T_now, T_prev = kc.fk(arm, q[:6]) @ X, kc.fk(arm, qp[:6]) @ X
            width = float(wm.width(q[6]))
            out = {}
            variants = [("real", real_rgb), ("sim", sim_rgb)]
            if args.hybrid:
                hsv = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2HSV)
                fing = (hsv[..., 2] < 90) & (hsv[..., 1] < 80)
                fing[: int(720 * 0.55)] = False
                fing = cv2.dilate(fing.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                a = sim_rgb.copy(); a[fing] = real_rgb[fing]
                b = real_rgb.copy(); b[fing] = sim_rgb[fing]
                c = sim_rgb.copy(); c[int(720 * 0.6):] = real_rgb[int(720 * 0.6):]
                e = real_rgb.copy(); e[int(720 * 0.6):] = sim_rgb[int(720 * 0.6):]
                variants += [("sim+real_fingers", a), ("real+sim_fingers", b), ("sim+real_bottom40", c),
                             ("real+sim_bottom40", e)]
            for name, img in variants:
                res = []
                for seed in (0, 1):
                    torch.manual_seed(seed)
                    poses, widths = client.infer(img, T_now, T_prev, width)
                    z = (poses[:, 2, 3] - scene.table_z(poses[:, 0, 3], poses[:, 1, 3])) * 1000
                    res.append((float(np.min(widths) * 1000), float(widths[16] * 1000), float(z.min()), float(z[16])))
                out[name] = np.mean(res, axis=0).tolist()
            pairs.append((cv2.resize(real_rgb, (480, 360), interpolation=cv2.INTER_AREA),
                          cv2.resize(sim_rgb, (480, 360), interpolation=cv2.INTER_AREA)))
            row = {"run": run, "k0": int(k0), "steps_before_close": int(k_close - k0),
                   "tip_now_mm": float((T_now[2, 3] - scene.table_z(T_now[0, 3], T_now[1, 3])) * 1000), **out}
            rows.append(row)
            print(run, k0, f"{row['steps_before_close']:4d} steps before the close, tip {row['tip_now_mm']:.0f} mm | "
                  f"width min/row16 real {out['real'][0]:.0f}/{out['real'][1]:.0f} sim {out['sim'][0]:.0f}/{out['sim'][1]:.0f} mm | "
                  f"lowest planned real {out['real'][2]:.0f} sim {out['sim'][2]:.0f} mm", flush=True)
            if k0 == ks[-1]:
                cv2.imwrite(str(Path(args.save_frames) / f"{run}_{int(k0)}.jpg"),
                            np.hstack([real_rgb[:, :, ::-1], sim_rgb[:, :, ::-1]]))
    a = np.array([[*r["real"], *r["sim"]] for r in rows])
    summ = {"n": len(rows), "width_min_mm_real_median": float(np.median(a[:, 0])), "width_min_mm_sim_median": float(np.median(a[:, 4])),
            "width_row16_mm_real_median": float(np.median(a[:, 1])), "width_row16_mm_sim_median": float(np.median(a[:, 5])),
            "lowest_planned_mm_real_median": float(np.median(a[:, 2])), "lowest_planned_mm_sim_median": float(np.median(a[:, 6])),
            "share_planning_close_real": float(np.mean(a[:, 0] < 50)), "share_planning_close_sim": float(np.mean(a[:, 4] < 50))}
    if args.pairs:
        np.savez_compressed(args.pairs, real=np.stack([p[0] for p in pairs]), sim=np.stack([p[1] for p in pairs]))
    for name in rows[0]:
        if isinstance(rows[0][name], list):
            v = np.array([r[name] for r in rows])
            summ[f"{name}: width_min_median / share_planning_close / lowest_planned_median"] = [
                float(np.median(v[:, 0])), float(np.mean(v[:, 0] < 50)), float(np.median(v[:, 2]))]
    if geo:
        g = np.array([[r["moved_mm"], r["px_before"], r["px_after"], r["iou_before"], r["iou_after"]] for r in geo])
        summ["tape_refit"] = {"moved_mm_median": float(np.median(g[:, 0])), "centre_px_off_before_median": float(np.median(g[:, 1])),
                              "centre_px_off_after_median": float(np.median(g[:, 2])), "iou_before_median": float(np.median(g[:, 3])),
                              "iou_after_median": float(np.median(g[:, 4]))}
    Path(args.out).write_text(json.dumps({"summary": summ, "tape_refit": geo, "rows": rows, "checkpoint": args.checkpoint}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
