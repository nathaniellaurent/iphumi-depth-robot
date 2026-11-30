"""How far the evaluation overlay (eval_assist.overlay_polys) lands from the real tape and bowl in real start frames.

    python bridge/eval_overlay_check.py [--save sheet.jpg]

For every 25 Nov run whose tape or bowl position was measured well (scene.json quality "good"), the first frame the
policy saw (the start pose) gets the overlay drawn exactly as the evaluation draws it live, from the measured joints;
the real object is the blue (tape) or white (bowl) region of that frame. Reported per object: the distance between the
centre of the drawn outline and the centre of the real region, in pixels at the live 960 x 720 picture and in mm on
the table, and their overlap (intersection over union). The measured positions came from several frames of each run
(scene/scripts/placement.py), so this is the error of one live view against them, not against a ruler.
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
import eval_assist as ea  # noqa: E402

SCRIPTS = ea.REPO.parent / "training" / "outputs" / "sim" / "scene" / "scripts"  # the scene-fitting scripts (not in git)
RUNS = Path(__file__).resolve().parents[1] / "runs"


def masks(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = (hsv[..., i].astype(int) for i in range(3))
    return (H >= 95) & (H <= 130) & (S > 90) & (V > 60), (S < 45) & (V > 150)


def silhouette(polys, shape):
    m = np.zeros(shape, np.uint8)
    pts = np.vstack([p for p, _, _ in polys])
    cv2.fillConvexPoly(m, cv2.convexHull(pts.astype(np.int32)), 1)
    return m.astype(bool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", default="")
    args = ap.parse_args()
    sys.path.insert(0, str(SCRIPTS))
    from common import policy_frame, rollout_ids  # the same frame files the placements were measured on
    from yam_console import kinematics_core as kc

    arm, table = kc.load_arm(end_effector="umi_phone_plate_20deg"), ea.Table.load()
    scene = json.loads(ea.SCENE_JSON.read_text())["placements"]
    ids = rollout_ids()
    res = {"tape": [], "bowl": []}
    tiles = []
    for run, v in sorted(scene.items()):
        if run not in ids or not (v.get("tape_xy") and v.get("bowl_xy")):
            continue
        z = np.load(RUNS / f"iphumi_rollout-20261125-{run}.npz")
        fr = policy_frame(run, 0)
        if fr is None:
            continue
        k0 = int(z["chunk_k0"][0])
        if "step_policy_step" in z.files:
            k0 = dict(zip(z["step_policy_step"].astype(int), z["step_bridge_step"].astype(int))).get(k0, k0)
        q = z["measured"][int(np.argmin(np.abs(z["step"] - (k0 - 1))))]
        h, w = fr.shape[:2]
        place = {"tape_xy": v["tape_xy"], "bowl_xy": v["bowl_xy"]}
        polys = ea.overlay_polys(arm, q, table, place, w, h)
        blue, white = masks(fr)
        vis = fr.copy()
        for kind, real, sel, ok in (("tape", blue, polys[:2], v.get("tape_quality") == "good"),
                                    ("bowl", white, polys[2:], v.get("bowl_quality") == "good")):
            if not ok or len(sel) < 2:
                continue
            sil = silhouette(sel, real.shape)
            # the real region: the connected blobs of that colour touching the drawn outline (grown by 20 px)
            near = cv2.dilate(sil.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
            n, lab = cv2.connectedComponents((real & near).astype(np.uint8))
            if n < 2:
                continue
            big = 1 + int(np.argmax([(lab == i).sum() for i in range(1, n)]))
            blob = lab == big
            on_edge = blob[0].any() or blob[-1].any() or blob[:, 0].any() or blob[:, -1].any()
            if on_edge or blob.sum() < 300:
                continue  # cut off by the picture's edge: its centre is not the object's
            c_sil = np.argwhere(sil).mean(0)[::-1]
            c_real = np.argwhere(blob).mean(0)[::-1]
            px = float(np.linalg.norm(c_sil - c_real)) * (960 / w)
            # mm on the table: the same pixel offset seen at the object's distance from the camera
            T = ea.camera_pose(arm, q)
            xy = place[f"{kind}_xy"]
            depth = float(ea.project(T, ea.camera_K(w, h), np.array([[xy[0], xy[1], float(table.z(*xy))]]))[1][0])
            mm = px / ea.camera_K(960, 720)[0, 0] * depth * 1000
            iou = float((sil & blob).sum() / max((sil | blob).sum(), 1))
            res[kind].append((run, px, mm, iou))
            for p, col, th in sel:
                cv2.polylines(vis, [p], True, col, 1, cv2.LINE_AA)
        if args.save and len(tiles) < 12:
            cv2.putText(vis, run, (4, 14), 0, 0.45, (255, 255, 255), 1)
            tiles.append(vis)
    for kind, rows in res.items():
        if not rows:
            continue
        a = np.array([r[1:] for r in rows])
        print(f"{kind}: {len(rows)} start frames; outline centre to real centre {np.median(a[:, 0]):.0f} px median, "
              f"{np.percentile(a[:, 0], 90):.0f} px at the 90th percentile (960 x 720), = {np.median(a[:, 1]):.0f} mm "
              f"/ {np.percentile(a[:, 1], 90):.0f} mm on the table; overlap {np.median(a[:, 2]):.2f} median")
    if args.save and tiles:
        rows = [np.hstack(tiles[i:i + 4] + [np.zeros_like(tiles[0])] * (4 - len(tiles[i:i + 4])))
                for i in range(0, len(tiles), 4)]
        cv2.imwrite(args.save, np.vstack(rows))


if __name__ == "__main__":
    main()
