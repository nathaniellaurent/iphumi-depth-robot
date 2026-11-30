"""Would a policy close the gripper at the right height? Replays the observations of the real rollouts of 2026-11-25
(robot/runs) through Evo-1 checkpoints, open loop, and measures where each predicted chunk closes.

Three stages, each a subcommand, each reading the files the one before wrote to --out (default
outputs/eval/rollout_close_height):

  inputs   rebuild what the policy was given at every logged chunk, from the run's log (.npz), the console's rollout
           file (runs/rollouts/<id>.json: the rows each chunk submitted and the RTC settings it got) and the
           observation frames (runs/frames/<id>/NNNNN.jpg, one per chunk). Needs the arm model (robot/).
  evo1     run one Evo-1 checkpoint on those inputs: with the same RTC guidance the rollout gave ("logged") and/or
           with none ("off"), several seeds.
  analyze  the tables and plots. The Diffusion Policy's predictions come from
           diffusion_policy/scripts/dp_rollout_replay.py, which reads the same inputs file.

How the rollout (bridge/iphumi_rollout.py) built the policy's inputs, and so how they are rebuilt here:
  image    the phone frame (960 x 720) read just before the joints. The log keeps it only as the 480 x 360 JPEG
           (quality 80) sent to the console; that JPEG, letterboxed to 448 x 448 like the frame was, stands in.
  T_now    FK(measured joints at the observation step k0) @ X, in the arm's base frame (z up, the base on z = 0).
  T_prev   the same one bridge step (50 ms) earlier. State = [pose9(T_now^-1 T_prev), width].
  width    WidthMap.width(measured gripper at k0): width_open 0.1027, width_closed 0, hand_gap_open 0.092.
  leftover the previous accepted chunk's rows from step k0 on, as TCP poses (FK of the rows submitted, after
           smoothing, speed stretch and hold) and widths (WidthMap of the rows' gripper command).
  delay    the inference_delay the rollout passed (the rollout file's rtc.inference_delay).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
YAM = REPO.parent / "robot"
RUNS_DIR = YAM / "runs"
OUT = REPO / "outputs" / "eval" / "rollout_close_height"



def discover_runs() -> dict:
    """npz stamp -> (the console's rollout id, kind, step mode) for every rollout log of 2026-11-25. The rollout file is
    the latest one that started before the log was saved with the same number of chunks. Kind: "depth" when the log
    has depth maps, or for 181441 (a depth run from before the log kept them)."""
    ids = sorted(p.stem for p in (RUNS_DIR / "rollouts").glob("policy-2026-11-25T*.json"))
    counts = {}
    for i in ids:
        d = json.loads((RUNS_DIR / "rollouts" / f"{i}.json").read_text())
        counts[i] = len(d["chunks"]) + len(d["rejected"])
    out = {}
    for fn in sorted(RUNS_DIR.glob("iphumi_rollout-20261125-*.npz")):
        stamp = fn.stem.split("-")[-1]
        z = np.load(fn)
        when = f"2026-11-25T{stamp[:2]}-{stamp[2:4]}-{stamp[4:]}"
        cand = [i for i in ids if i[len("policy-"):] < when and counts[i] == len(z["chunk_k0"])]
        if not cand:
            continue
        kind = "depth" if ("chunk_depth" in z or stamp == "181441") else "rgb"
        out[stamp] = (cand[-1], kind, "step_policy_step" in z)
    return out


FIRST_RGB = ["170659", "170814", "170934", "171123", "171219"]
WIDTH_OPEN, WIDTH_CLOSED, HAND_GAP_OPEN = 0.1027, 0.0, 0.092  # the runs' --width-open (default), --width-closed, --hand-gap-open
H = 32
GI = 6  # the gripper's column in the bridge's joint rows


def letterbox_u8(rgb: np.ndarray, size: int = 448) -> np.ndarray:
    """06_deploy_client.letterbox, kept as uint8: pad to a centred square with black, resize with INTER_AREA."""
    import cv2

    h, w = rgb.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), dtype=np.uint8)
    top, left = (s - h) // 2, (s - w) // 2
    canvas[top: top + h, left: left + w] = rgb
    return canvas if s == size else cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ stage 1: inputs


def build_inputs(a) -> None:
    import cv2

    sys.path.insert(0, str(YAM))
    from yam_console import decode as dc
    from yam_console import kinematics_core as kc

    arm = kc.load_arm(end_effector="umi_phone_plate_20deg")
    n = arm.n
    gap_closed, gap_open = dc.arm_gap_range(arm)
    scale = (WIDTH_OPEN - WIDTH_CLOSED) / HAND_GAP_OPEN

    def width_of(c):
        return WIDTH_CLOSED + scale * (gap_closed + np.asarray(c, float) * (gap_open - gap_closed))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"arm finger gap {gap_closed * 1000:.1f}..{gap_open * 1000:.1f} mm -> dataset width "
          f"{width_of(0) * 1000:.1f}..{width_of(1) * 1000:.1f} mm")
    runs = discover_runs()
    for stamp in (a.runs or list(runs)):
        rid, kind, step_mode = runs[stamp]
        z = np.load(RUNS_DIR / f"iphumi_rollout-20261125-{stamp}.npz")
        doc = json.loads((RUNS_DIR / "rollouts" / f"{rid}.json").read_text())
        X = z["X"]
        chunks = sorted(doc["chunks"] + doc["rejected"], key=lambda c: c["id"])
        assert len(chunks) == len(z["chunk_k0"]), "the rollout file and the log disagree on the chunk count"
        base = int(z["chunk_k0"][0]) - chunks[0]["obs_step"]

        # bridge log: one row per bridge step. In step mode the loop's steps are policy steps: map them.
        log_row = {int(s): i for i, s in enumerate(z["step"])}
        if step_mode:
            p2b = dict(zip(z["step_policy_step"].astype(int), z["step_bridge_step"].astype(int)))
        else:
            p2b = None

        def row_at(k, fallback):
            """Log row of step k; StepBridge.log falls back to the observation's own step when k was never played."""
            if p2b is not None:
                return log_row[p2b.get(k, p2b[fallback])]
            return log_row.get(k, log_row[fallback])

        meas, targ, desi = z["measured"], z["target"], z["desired"]
        tcp_meas = np.stack([kc.fk(arm, q[:n]) for q in meas]) @ X
        tcp_targ = np.stack([kc.fk(arm, q[:n]) for q in targ]) @ X
        if p2b is not None:  # the run's own clock: policy steps
            ps = np.array(sorted(p for p in p2b if p2b[p] in log_row))
            rows = np.array([log_row[p2b[p]] for p in ps])
        else:
            ps, rows = z["step"].astype(int), np.arange(len(z["step"]))

        # the mp4: frame i is tagged with step video_step[i] (run's clock); only used for the DP's t-1 frame option
        vstep = z["video_step"].astype(int)
        vid = cv2.VideoCapture(str(RUNS_DIR / f"iphumi_rollout-20261125-{stamp}.mp4"))
        nv = min(int(vid.get(cv2.CAP_PROP_FRAME_COUNT)), len(vstep))

        def mp4_index(k):
            """The last recorded video frame tagged with step k or before (-1: none)."""
            idx = np.nonzero(vstep[:nv] <= k)[0]
            return int(idx[-1]) if len(idx) else -1

        k0s = z["chunk_k0"].astype(int)
        want = {mp4_index(k) for k in k0s} | {mp4_index(k - 1) for k in k0s} if not a.light else {-1}
        vframes, i = {}, 0
        while i <= max(want):
            ok, fr = vid.read()
            if not ok:
                break
            if i in want:
                vframes[i] = letterbox_u8(fr[:720, :, ::-1])  # the picture without the text strip under it
            i += 1

        def mp4_frame(k):
            j = mp4_index(k)
            return vframes.get(j, np.zeros((448, 448, 3), np.uint8)), (int(vstep[j]) if j >= 0 else -1)

        C = len(chunks)
        rec = {k: [] for k in ("k0", "start", "delay", "land", "accepted", "d_used", "guided", "T_now", "T_prev",
                               "T_prev2", "width_now", "width_prev", "q_now", "left_T", "left_w", "left_n",
                               "img", "img_mp4", "img_mp4_prev", "mp4_step", "mp4_prev_step")}
        plan = None  # (start, rows) of the last accepted chunk
        for ci, c in enumerate(chunks):
            k0 = int(z["chunk_k0"][ci])
            assert c["obs_step"] + base == k0
            iq, ip, ip2 = row_at(k0, k0), row_at(k0 - 1, k0), row_at(k0 - 2, k0 - 1 if (k0 - 1) in (p2b or log_row) else k0)
            q_now, q_prev, q_prev2 = meas[iq], meas[ip], meas[ip2]
            T_now, T_prev, T_prev2 = (kc.fk(arm, q[:n]) @ X for q in (q_now, q_prev, q_prev2))
            L = 0
            left_T, left_w = np.tile(np.eye(4), (H, 1, 1)), np.zeros(H)
            if plan is not None:
                i = k0 - plan[0]
                if i >= 0 and len(plan[1]) - i >= 2:
                    q_rows = plan[1][i:]
                    L = len(q_rows)
                    left_T[:L] = np.stack([kc.fk(arm, q[:n]) for q in q_rows]) @ X
                    left_w[:L] = width_of(q_rows[:, GI])
            jpg = (cv2.imread(str(RUNS_DIR / "frames" / rid / f"{c['frame']:05d}.jpg")) if not a.light
                   else np.zeros((360, 480, 3), np.uint8))
            m_now, s_now = mp4_frame(k0)
            m_prev, s_prev = mp4_frame(k0 - 1)
            for key, v in (("k0", k0), ("start", int(z["chunk_start"][ci])), ("delay", int(z["chunk_delay"][ci])),
                           ("land", int(z["chunk_land"][ci])), ("accepted", bool(z["chunk_accepted"][ci])),
                           ("d_used", int(c["rtc"]["inference_delay"])), ("guided", bool(c["rtc"]["guided"])),
                           ("T_now", T_now), ("T_prev", T_prev), ("T_prev2", T_prev2),
                           ("width_now", float(width_of(q_now[GI]))), ("width_prev", float(width_of(q_prev[GI]))),
                           ("q_now", q_now), ("left_T", left_T), ("left_w", left_w), ("left_n", L),
                           ("img", letterbox_u8(jpg[:, :, ::-1])), ("img_mp4", m_now), ("img_mp4_prev", m_prev),
                           ("mp4_step", s_now), ("mp4_prev_step", s_prev)):
                rec[key].append(v)
            if bool(z["chunk_accepted"][ci]):
                plan = (int(z["chunk_start"][ci]), np.asarray(c.get("q_plan", c["q"]), float))
        arrays = {k: np.stack(v) if not np.isscalar(v[0]) else np.array(v) for k, v in rec.items()}
        extra = {}
        if a.light:
            for k in ("img", "img_mp4", "img_mp4_prev"):
                arrays[k] = arrays[k][:, :1, :1]  # chain-only inputs: no pictures
        if "chunk_depth" in z and not a.light:  # 181441 is a depth run from before the log kept the depth maps
            extra = {"depth": z["chunk_depth"].astype(np.float32), "depth_K": z["chunk_depth_K"].astype(np.float32)}
        np.savez_compressed(
            out / f"inputs_{stamp}.npz", run=stamp, rollout_id=rid, kind=kind, step_mode=step_mode, X=X,
            logged_rel_pos=z["chunk_rel_pos"], logged_rel_deg=z["chunk_rel_deg"], logged_width=z["chunk_width_asked"],
            logged_sent_pos=z["chunk_sent_pos"], limit=z["chunk_limit"], cut=z["chunk_cut"], wait=z["chunk_wait"],
            log_step=ps, log_measured=meas[rows], log_target=targ[rows], log_desired=desi[rows],
            log_tcp_meas=tcp_meas[rows], log_tcp_targ=tcp_targ[rows], **arrays, **extra)
        lefts = arrays["left_n"]
        print(f"{stamp} ({rid}, {kind}{', step mode' if step_mode else ''}): {C} chunks, {int((lefts > 0).sum())} with a "
              f"leftover, d used {np.unique(arrays['d_used']).tolist()}, mp4 frames {nv}, "
              f"mp4 tag lag at k0 {np.median(arrays['k0'] - arrays['mp4_step']):.0f} steps median")


# ------------------------------------------------------------------ stage 2: Evo-1


def run_evo1(a) -> None:
    import torch

    client_mod = load_module(REPO / "scripts" / "06_deploy_client.py", "deploy_client_10")
    client = client_mod.PolicyClient(a.checkpoint, a.task, a.device, denoise_steps=a.denoise_steps,
                                     execution_horizon=16, rtc=True)
    out = Path(a.out)
    for stamp in a.runs:
        f = np.load(out / f"inputs_{stamp}.npz")
        if (str(f["kind"]) == "depth") != (client.depth_mode != "none"):
            print(f"{stamp}: skipped ({f['kind']} run, {client.depth_mode} checkpoint)")
            continue
        C = len(f["k0"])
        image_key = "img_mp4" if a.image == "mp4" else "img"
        for mode in a.rtc:
            P = np.zeros((len(a.seeds), C, H, 3))
            Rm = np.zeros((len(a.seeds), C, H, 3, 3))
            W = np.zeros((len(a.seeds), C, H))
            t0 = time.time()
            for si, seed in enumerate(a.seeds):
                for ci in range(C):
                    T_now = f["T_now"][ci]
                    L = int(f["left_n"][ci])
                    kw = {}
                    if mode == "logged" and L > 0 and bool(f["guided"][ci]):
                        kw = {"leftover_poses": f["left_T"][ci, :L], "leftover_widths": f["left_w"][ci, :L],
                              "inference_delay": int(f["d_used"][ci])}
                    if client.depth_mode != "none":
                        kw.update(depth=f["depth"][ci], depth_intrinsics=f["depth_K"][ci])
                    torch.manual_seed(seed)
                    poses, widths = client.infer(f[image_key][ci], T_now, f["T_prev"][ci], float(f["width_now"][ci]), **kw)
                    rel = np.linalg.inv(T_now) @ poses
                    P[si, ci], Rm[si, ci], W[si, ci] = rel[:, :3, 3], rel[:, :3, :3], widths
            dt = time.time() - t0
            name = f"pred_{a.name}_{mode}{'_mp4' if a.image == 'mp4' else ''}_{stamp}.npz"
            np.savez_compressed(out / name, rel_pos=P, rel_R=Rm, width=W, seeds=np.array(a.seeds),
                                checkpoint=a.checkpoint, rtc=mode, denoise_steps=a.denoise_steps, image=a.image)
            err = np.linalg.norm(P - f["logged_rel_pos"][None], axis=-1) * 1000
            print(f"{stamp} {a.name} rtc {mode}: {C} chunks x {len(a.seeds)} seeds in {dt:.0f} s; vs logged "
                  f"rel_pos median {np.median(err):.1f} mm (row 31 {np.median(err[..., -1]):.1f}), width "
                  f"{np.median(np.abs(W - f['logged_width'][None])) * 1000:.1f} mm -> {name}")


# ------------------------------------------------------------------ stage 3: the table, from depth


CV_TO_ARKIT = np.diag([1.0, -1.0, -1.0, 1.0])


def tcp_in_camera() -> np.ndarray:
    """The TCP in the phone's main camera with OpenCV axes (x right, y down, z forward), 4x4, from the dataset's
    calibration (the same one the rollout's X is built from)."""
    side = json.loads((REPO / "data" / "lerobot" / "tape-bowl-v3" / "meta" / "iphumi.json").read_text())
    return CV_TO_ARKIT @ np.array(side["tcp_pose_in_arkit_frame"], dtype=float)


def table_plane(depth: np.ndarray, K, rng: np.random.Generator, thr: float = 0.004, iters: int = 400):
    """The largest plane in a depth map, in the camera frame: (unit normal n towards the camera, offset d, share of
    usable pixels on it), with n . p + d the height of point p above the plane. None when too few pixels."""
    fx, fy, cx, cy = (float(v) for v in K)
    v, u = np.mgrid[0: depth.shape[0]: 2, 0: depth.shape[1]: 2]
    z = depth[::2, ::2].astype(np.float64)
    ok = np.isfinite(z) & (z > 0.05) & (z < 1.5)
    if ok.sum() < 200:
        return None
    P = np.stack([(u[ok] - cx) / fx * z[ok], (v[ok] - cy) / fy * z[ok], z[ok]], axis=1)
    best, best_in = None, None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((P * n).sum(axis=1) - float((n * s[0]).sum())) < thr  # not "@": Accelerate warns on this shape
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = n, inl
    Q = P[best_in]
    c = Q.mean(axis=0)
    n = np.linalg.svd(Q - c)[2][-1]  # least squares on the inliers
    d = -n @ c
    if d < 0:  # the camera (origin) is above the table: n . 0 + d > 0
        n, d = -n, -d
    return n, d, float(best_in.mean())


def table_stage(a) -> None:
    """TCP height above the table measured the same way in the robot's depth runs and in the demonstrations: the
    largest plane in the phone's depth map, and the TCP placed in the camera by the dataset's calibration. The
    robot side also gives the table's height in the arm's base frame (FK's TCP z minus the height above the plane)."""
    rng = np.random.default_rng(0)
    out = Path(a.out)
    T_tc = tcp_in_camera()
    p_tcp = T_tc[:3, 3]
    rows = []
    for fn in sorted(out.glob("inputs_*.npz")):
        stamp = fn.stem.split("_")[1]
        z = np.load(RUNS_DIR / f"iphumi_rollout-20261125-{stamp}.npz")
        if "chunk_depth" not in z:
            continue
        f = np.load(fn)
        depth, depth_K = z["chunk_depth"].astype(np.float32), z["chunk_depth_K"]
        for ci in range(len(f["k0"])):
            res = table_plane(depth[ci], depth_K[ci], rng)
            if res is None:
                continue
            n, d, share = res
            h = float(n @ p_tcp + d)
            T_tcp = f["T_now"][ci]
            R_cam = (T_tcp @ np.linalg.inv(T_tc))[:3, :3]
            tilt = float(np.degrees(np.arccos(np.clip((R_cam @ n)[2], -1, 1))))
            rows.append({"source": "robot", "run": stamp, "chunk": ci, "k0": int(f["k0"][ci]), "frame": "",
                         "event": "", "h_plane_mm": 1000 * h, "z_fk_mm": 1000 * T_tcp[2, 3],
                         "table_z_mm": 1000 * (T_tcp[2, 3] - h), "plane_share": share, "normal_vs_up_deg": tilt,
                         "width_mm": 1000 * float(f["width_now"][ci])})
    print(f"robot: {len(rows)} depth maps with a plane")

    # demonstrations: the frames where the gripper half-closes and the hand's lowest point, per close (08b's rules)
    from lerobot.datasets import LeRobotDataset

    b08 = load_module(REPO / "scripts" / "08b_demo_close_events.py", "demo_close_08b")
    root = REPO / "data" / "lerobot" / "tape-bowl-v3"
    side = json.loads((root / "meta" / "iphumi.json").read_text())
    action, _, episode, _ = b08.load_frames(root)
    y_up = action[:, 1]  # the TCP's ARKit y (up), the 08b height
    for e in a.demo_episodes:
        m = np.nonzero(episode == e)[0]
        evs, _ = b08.close_events(action[m, 9], y_up[m])
        if not evs:
            continue
        ds = LeRobotDataset("local/t", root=str(root), episodes=[e], depth_output_unit="m")
        ds.meta.info.features.pop("observation.images.wrist", None)  # only the depth video is decoded
        Km = np.array(side["K_depth_by_demo"][side["demo_by_episode"][e]])
        K = (Km[0, 0], Km[1, 1], Km[0, 2], Km[1, 2])
        for ev in evs:
            for name in ("t_half", "t_bottom", "t_closed"):
                t = int(ev[name])
                if t < 0:
                    continue
                dep = ds[t]["observation.depth.wrist"][0].numpy()
                res = table_plane(dep, K, rng)
                if res is None:
                    continue
                n, d, share = res
                rows.append({"source": "demo", "run": int(e), "chunk": int(ev["close"]), "k0": t, "frame": name,
                             "event": "carried" if ev["carried"] else "miss", "h_plane_mm": 1000 * float(n @ p_tcp + d),
                             "z_fk_mm": np.nan, "table_z_mm": np.nan, "plane_share": share, "normal_vs_up_deg": np.nan,
                             "width_mm": 1000 * action[m[t], 9]})
        print(f"\rdemo episode {e}", end="", flush=True)
    print()
    import csv

    with (out / "table_height_from_depth.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out / 'table_height_from_depth.csv'} ({len(rows)} rows)")


def plot(a) -> None:
    """Height over each run with the real closes and the planned half-close points (needs matplotlib only)."""
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(a.out)
    meta = json.loads((out / "analysis_meta.json").read_text())
    gap_closed, gap_open, table_z, z_ref, models, runs = (meta[k] for k in ("gap_closed", "gap_open", "table_z", "z_ref",
                                                                             "models", "runs"))
    models = {k: v for k, v in models.items() if not k.endswith("_rtc") and k != "dp_mp4"}  # a readable legend

    def width_of(c):
        return WIDTH_CLOSED + (WIDTH_OPEN - WIDTH_CLOSED) / HAND_GAP_OPEN * (
            gap_closed + np.asarray(c, float) * (gap_open - gap_closed))

    def num(r):
        out_r = dict(r)
        for k in ("k0", "r_half", "seed", "close_event", "step_half"):
            if k in out_r and out_r[k] != "":
                out_r[k] = int(float(out_r[k]))
        for k in ("z_half",):
            if k in out_r:
                out_r[k] = float(out_r[k])
        for k in ("plans_close", "open_now"):
            if k in out_r:
                out_r[k] = out_r[k] == "True"
        return out_r

    chunk_rows = [num(r) for r in csv.DictReader((out / "chunks_all_models.csv").open())]
    close_rows = [num(r) for r in csv.DictReader((out / "robot_closes.csv").open())]
    # ---- plots: TCP height over the run, the real closes, and where each model plans to half-close
    colors = {"logged": "black", **{m: c for m, c in zip(models, ["tab:blue", "tab:orange", "tab:green", "tab:red",
                                                                  "tab:purple", "tab:brown"])}}
    for stamp in runs:
        f = np.load(out / f"inputs_{stamp}.npz")
        fig, ax = plt.subplots(2, 1, figsize=(14, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        t = f["log_step"]
        ax[0].plot(t, 1000 * f["log_tcp_meas"][:, 2, 3], color="0.3", lw=1, label="measured TCP z")
        ax[0].plot(t, 1000 * f["log_tcp_targ"][:, 2, 3], color="0.7", lw=1, ls="--", label="commanded TCP z")
        ax[0].axhline(table_z, color="saddlebrown", lw=1, label=f"table (depth runs) {table_z:.0f}")
        ax[0].axhline(z_ref, color="green", lw=1, ls=":", label=f"reference grasp height {z_ref:.0f}")
        ax[1].plot(t, 1000 * width_of(f["log_measured"][:, GI]), color="0.3", lw=1, label="measured width")
        ax[1].plot(t, 1000 * width_of(f["log_desired"][:, GI]), color="0.7", lw=1, ls="--", label="desired width")
        for ev in [r for r in close_rows if r["run"] == stamp]:
            for axx in ax:
                axx.axvline(ev["step_half"], color="red", lw=0.8, alpha=0.6)
        for label in ["logged"] + list(models):
            rs = [r for r in chunk_rows if r["run"] == stamp and r["model"] == label and r["plans_close"]
                  and r["seed"] == 0 and (r["open_now"] or r["close_event"] >= 0)]
            ax[0].scatter([r["k0"] + r["r_half"] for r in rs], [r["z_half"] for r in rs], s=14,
                          color=colors.get(label, "gray"), label=f"{label}: planned half-close", zorder=3)
        ax[0].set_ylabel("z, mm (arm base frame)")
        ax[1].set_ylabel("width, mm")
        ax[1].set_xlabel("step (20 Hz)")
        ax[0].legend(fontsize=7, ncol=3)
        ax[0].set_title(f"run {stamp}: planned half-close points (seed 0, chunks with the gripper open or just before a "
                        f"real close); red lines = real half-closes")
        fig.tight_layout()
        fig.savefig(out / f"height_vs_time_{stamp}.png", dpi=110)
        plt.close(fig)
    print(f"plots in {out}")


def chain(a) -> None:
    """Where the height goes, link by link, at every real close and every open descent that ended without one.

    For every step s of the run there is a stack of heights (TCP z, mm, arm base frame), each one the input of the next:
      plan       the logged raw chunk active at s (the latest accepted chunk that had landed by s), its row s - start,
                 placed in the world at that chunk's T_now (as the rollout does)
      smoothed   the same row of chunk_sent_pos (after the rollout's smoothing)
      submitted  FK of the joint row submitted for s (after IK, the speed stretch and any hold at a limit)
      desired    FK of the bridge's desired joints at s (its log)
      target     FK of the bridge's target at s (after its rate limit)
      measured   FK of the measured joints at s
    Over a window around the event the lowest point of each is taken; the loss of a link is its lowest minus the
    lowest of the link before it, and the timing loss is the measured height at the half-close minus the measured
    lowest. With the first term planned-lowest minus the reference grasp height, the terms add up exactly to the
    measured height at the half-close minus that reference.
    """
    import csv

    sys.path.insert(0, str(YAM))
    from yam_console import decode as dc
    from yam_console import kinematics_core as kc

    arm = kc.load_arm(end_effector="umi_phone_plate_20deg")
    gap_closed, gap_open = dc.arm_gap_range(arm)

    def width_of(c):
        return WIDTH_CLOSED + (WIDTH_OPEN - WIDTH_CLOSED) / HAND_GAP_OPEN * (
            gap_closed + np.asarray(c, float) * (gap_open - gap_closed))

    out = Path(a.out)
    meta = json.loads((out / "analysis_meta.json").read_text())
    table_z, z_ref = meta["table_z"], meta["z_ref"]
    links = ["plan", "smoothed", "submitted", "desired", "target", "measured"]
    rows = []
    stamps = a.runs or sorted(p.stem.split("_")[1] for p in out.glob("inputs_*.npz"))
    for stamp in stamps:
        f = np.load(out / f"inputs_{stamp}.npz")
        rid = str(f["rollout_id"])
        doc = json.loads((RUNS_DIR / "rollouts" / f"{rid}.json").read_text())
        chunks = sorted(doc["chunks"] + doc["rejected"], key=lambda c: c["id"])
        X = f["X"]
        ps = f["log_step"]
        n_steps = len(ps)
        pos = {int(s): i for i, s in enumerate(ps)}
        H6 = {k: np.full(n_steps, np.nan) for k in links}
        src = np.full(n_steps, -1)
        lim = np.array([""] * n_steps, dtype=object)
        H6["desired"] = 1000 * np.array([(kc.fk(arm, q[:6]) @ X)[2, 3] for q in f["log_desired"]])
        H6["target"] = 1000 * f["log_tcp_targ"][:, 2, 3]
        H6["measured"] = 1000 * f["log_tcp_meas"][:, 2, 3]
        acc, land, start = f["accepted"], f["land"], f["start"]
        for ci in np.nonzero(acc)[0]:
            T_now = f["T_now"][ci]
            plan_z = 1000 * (f["logged_rel_pos"][ci] @ T_now[:3, :3].T + T_now[:3, 3])[:, 2]
            sent_z = 1000 * (f["logged_sent_pos"][ci] @ T_now[:3, :3].T + T_now[:3, 3])[:, 2]
            q_rows = np.asarray(chunks[ci].get("q_plan", chunks[ci]["q"]), float)
            sub_z = 1000 * np.array([(kc.fk(arm, q[:6]) @ X)[2, 3] for q in q_rows])
            nxt = land[np.nonzero(acc & (np.arange(len(acc)) > ci))[0]]
            end = int(nxt[0]) if len(nxt) else int(start[ci]) + H
            for s in range(int(land[ci]), end):
                i = s - int(start[ci])
                if s in pos and 0 <= i < H:
                    j = pos[s]
                    H6["plan"][j], H6["smoothed"][j], H6["submitted"][j] = plan_z[i], sent_z[i], sub_z[i]
                    src[j], lim[j] = ci, str(f["limit"][ci])
        wm = 1000 * width_of(f["log_measured"][:, GI])
        wd = 1000 * width_of(f["log_desired"][:, GI])
        zm = H6["measured"]
        from scipy.ndimage import uniform_filter1d

        plan_s5 = np.where(np.isfinite(H6["plan"]), uniform_filter1d(np.nan_to_num(H6["plan"], nan=np.nanmedian(H6["plan"])
                                                                                    if np.isfinite(H6["plan"]).any() else 0.0),
                                                                      5, mode="nearest"), np.nan)

        # events: real closes (measured width through 50 mm after > 80 mm) and open descents without a close
        events = []
        armed = False
        for i in range(n_steps):
            if wm[i] > 1000 * OPEN:
                armed = True
            elif armed and wm[i] < 1000 * HALF:
                armed = False
                top = max(0, i - 60)
                j = i
                while j > top and wd[j - 1] >= wd[j] - 0.1 and wd[j] < wd[top: i + 1].max() - 5:
                    j -= 1
                events.append(("close", j, i))
        half_steps = [e[2] for e in events]
        for i in range(10, n_steps - 10):
            lo, hi = max(0, i - 40), min(n_steps, i + 41)
            if zm[i] != zm[lo:hi].min() or zm[i] > 80:
                continue
            if zm[lo:i].max() - zm[i] < 20 or zm[i:hi].max() - zm[i] < 20 or wm[i] < 1000 * HALF:
                continue
            if any(abs(h - i) <= 40 for h in half_steps):
                continue
            events.append(("descent, no close", i, i))
        for kind, i_start, i_half in events:
            lo, hi = max(0, i_start - 40), min(n_steps, i_half + 20)
            w = slice(lo, hi)
            mins = {k: float(np.nanmin(H6[k][w])) if np.isfinite(H6[k][w]).any() else np.nan for k in links}
            i_bot = lo + int(np.nanargmin(zm[w]))
            settle = wm[min(n_steps - 1, i_half + 10): min(n_steps, i_half + 30)]
            chunk_ids = sorted({int(c) for c in src[w] if c >= 0})
            whole_min = [float(np.min(1000 * (f["logged_rel_pos"][c] @ f["T_now"][c][:3, :3].T
                                                + f["T_now"][c][:3, 3])[:, 2])) for c in chunk_ids]
            r = {"run": stamp, "kind": kind, "step_close_cmd": int(ps[i_start]) if kind == "close" else -1,
                 "step_half": int(ps[i_half]) if kind == "close" else -1, "step_meas_lowest": int(ps[i_bot]),
                 "settled_width_mm": float(np.median(settle)) if len(settle) else np.nan,
                 "limits_in_window": ",".join(sorted({x for x in lim[w] if x})),
                 "chunks_in_window": len(chunk_ids),
                 "plan_lowest_whole_chunks": float(np.min(whole_min)) if whole_min else np.nan}
            for k in links:
                r[f"{k}_lowest"] = mins[k]
            if kind == "close":
                for k in links:
                    r[f"{k}_at_half"] = float(H6[k][i_half])
                r["close_cmd_minus_meas_lowest_steps"] = int(i_start - i_bot)
                r["half_minus_meas_lowest_steps"] = int(i_half - i_bot)
                r["plan_at_half_minus_plan_lowest"] = float(H6["plan"][i_half] - mins["plan"])
            # the losses (positive: the gripper ends higher)
            r["A_plan_lowest_minus_ref"] = mins["plan"] - z_ref
            r["B1_smoothing"] = mins["smoothed"] - mins["plan"]
            r["B2_ik_speed_hold"] = mins["submitted"] - mins["smoothed"]
            r["B3_bridge_desired"] = mins["desired"] - mins["submitted"]
            r["B4_bridge_rate_limit"] = mins["target"] - mins["desired"]
            r["B5_tracking"] = mins["measured"] - mins["target"]
            r["C_timing"] = float(zm[i_half] - mins["measured"]) if kind == "close" else np.nan
            r["meas_at_half_minus_ref"] = float(zm[i_half] - z_ref) if kind == "close" else np.nan
            r["meas_lowest_above_table"] = mins["measured"] - table_z
            terms = {"A": r["A_plan_lowest_minus_ref"],
                     "B": sum(r[k] for k in ("B1_smoothing", "B2_ik_speed_hold", "B3_bridge_desired",
                                              "B4_bridge_rate_limit", "B5_tracking")),
                     "C": r["C_timing"] if kind == "close" else -np.inf}
            r["B_total"] = terms["B"]
            if kind == "close":  # the same height split at the moment of the half-close, along the time-aligned stack
                r["AT_plan_at_half_minus_ref"] = r["plan_at_half"] - z_ref
                r["AT_plan_bottom_minus_ref"] = mins["plan"] - z_ref
                r["AT_plan_close_above_plan_bottom"] = r["plan_at_half"] - mins["plan"]
                ps5 = plan_s5[w]
                r["AT_plan_close_above_plan_bottom_s5"] = float(plan_s5[i_half] - np.nanmin(ps5)) if np.isfinite(ps5).any() else np.nan
                r["AT_exec_smoothing"] = r["smoothed_at_half"] - r["plan_at_half"]
                r["AT_exec_ik_speed_hold"] = r["submitted_at_half"] - r["smoothed_at_half"]
                r["AT_exec_bridge"] = r["target_at_half"] - r["submitted_at_half"]
                r["AT_exec_tracking"] = r["measured_at_half"] - r["target_at_half"]
                r["AT_exec_total"] = r["measured_at_half"] - r["plan_at_half"]
                parts = {"plan bottom": r["AT_plan_bottom_minus_ref"], "plan timing": r["AT_plan_close_above_plan_bottom"],
                         "execution": r["AT_exec_total"]}
                r["AT_largest"] = max(parts, key=lambda k: parts[k] if np.isfinite(parts[k]) else -np.inf)
            r["largest"] = max(terms, key=lambda k: terms[k] if np.isfinite(terms[k]) else -np.inf)
            rows.append(r)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "close_chain.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows([{k: (f"{v:.1f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    print(f"wrote {out / 'close_chain.csv'} ({len(rows)} rows); reference grasp height {z_ref:.1f} mm, table {table_z:.1f}")
    for kind in ("close", "descent, no close"):
        rs = [r for r in rows if r["kind"] == kind]
        print(f"\n{kind}: n {len(rs)}")
        for k in ("A_plan_lowest_minus_ref", "B1_smoothing", "B2_ik_speed_hold", "B3_bridge_desired",
                  "B4_bridge_rate_limit", "B5_tracking", "B_total", "C_timing", "meas_at_half_minus_ref",
                  "meas_lowest_above_table", "plan_lowest_whole_chunks", "plan_at_half_minus_plan_lowest",
                  "half_minus_meas_lowest_steps", "close_cmd_minus_meas_lowest_steps", "settled_width_mm"):
            d = dist([r.get(k, np.nan) for r in rs])
            print(f"  {k:36s} median {d['median']:7.1f}  p10 {d['p10']:7.1f}  p90 {d['p90']:7.1f}  n {d['n']}")
        print("  largest term: " + ", ".join(f"{t} {sum(r['largest'] == t for r in rs)}" for t in "ABC"))
        if kind == "close":
            for k in ("AT_plan_at_half_minus_ref", "AT_plan_bottom_minus_ref", "AT_plan_close_above_plan_bottom",
                      "AT_plan_close_above_plan_bottom_s5",
                      "AT_exec_smoothing", "AT_exec_ik_speed_hold", "AT_exec_bridge", "AT_exec_tracking", "AT_exec_total"):
                d = dist([r.get(k, np.nan) for r in rs])
                print(f"  {k:36s} median {d['median']:7.1f}  p10 {d['p10']:7.1f}  p90 {d['p90']:7.1f}  n {d['n']}")
            print("  at the half-close, largest: " + ", ".join(
                f"{t} {sum(r.get('AT_largest') == t for r in rs)}" for t in ("plan bottom", "plan timing", "execution")))


def demo_table(a) -> None:
    """The demonstrations' TCP height above the table at the half-close, full close and lowest point.

    Per episode: the table is the largest near-level plane (normal within 15 deg of ARKit +y) in the depth maps of
    frames spread over the episode, each map put in the ARKit world with that frame's camera pose (the recorded TCP pose
    composed with the inverse of tcp_pose_in_arkit_frame) and the recording's own intrinsics. Its height at the TCP's
    place gives the TCP's height above the table. Depth in metres (depth_output_unit="m").
    """
    import csv

    from lerobot.datasets import LeRobotDataset

    from iphumi_vla.geometry import pose9_to_mat

    rng = np.random.default_rng(0)
    out = Path(a.out)
    root = REPO / "data" / "lerobot" / "tape-bowl-v3"
    side = json.loads((root / "meta" / "iphumi.json").read_text())
    tcp_in_cam = np.array(side["tcp_pose_in_arkit_frame"], dtype=float)  # ARKit camera <- TCP
    b08 = load_module(REPO / "scripts" / "08b_demo_close_events.py", "demo_close_08b")
    action, _, episode, _ = b08.load_frames(root)
    rows = []
    for e in a.episodes:
        m = np.nonzero(episode == e)[0]
        evs, _ = b08.close_events(action[m, 9], action[m, 1])
        if len(evs) != 1:
            print(f"episode {e}: {len(evs)} closes, skipped")
            continue
        ev = evs[0]
        T_tcp = pose9_to_mat(action[m, :9])
        T_cam = T_tcp @ np.linalg.inv(tcp_in_cam)  # ARKit world <- ARKit camera (x right, y up, z back)
        ds = LeRobotDataset("local/t", root=str(root), episodes=[e], depth_output_unit="m")
        ds.meta.info.features.pop("observation.images.wrist", None)
        Km = np.array(side["K_depth_by_demo"][side["demo_by_episode"][e]])
        fx, fy, cx, cy = Km[0, 0], Km[1, 1], Km[0, 2], Km[1, 2]
        frames = sorted(set(np.linspace(0, len(m) - 1, a.frames_per_episode).astype(int)) | {ev["t_half"], ev["t_bottom"]})
        per = []
        for t in frames:
            dep = ds[t]["observation.depth.wrist"][0].numpy().astype(np.float64)
            v, u = np.mgrid[0: dep.shape[0]: 3, 0: dep.shape[1]: 3]
            z = dep[::3, ::3]
            ok = np.isfinite(z) & (z > 0.12) & (z < 2.5)
            if ok.sum() < 300:
                continue
            p_cam = np.stack([(u[ok] - cx) / fx * z[ok], -(v[ok] - cy) / fy * z[ok], -z[ok]], axis=1)  # ARKit camera
            P = np.einsum("ij,nj->ni", T_cam[t][:3, :3], p_cam) + T_cam[t][:3, 3]
            best, best_n = None, 0
            for _ in range(300):
                s = P[rng.choice(len(P), 3, replace=False)]
                n = np.cross(s[1] - s[0], s[2] - s[0])
                if np.linalg.norm(n) < 1e-9:
                    continue
                n /= np.linalg.norm(n)
                if abs(n[1]) < np.cos(np.radians(15)):
                    continue
                inl = np.abs(((P - s[0]) * n).sum(axis=1)) < 0.006
                if inl.sum() > best_n:
                    best, best_n = (n * np.sign(n[1]), s[0]), int(inl.sum())
            if best is None:
                continue
            n, p0 = best
            tcp = T_tcp[t][:3, 3]
            h = float(((tcp - p0) * n).sum())  # TCP height above that plane
            per.append({"t": t, "h_tcp_mm": 1000 * h, "share": best_n / len(P), "table_y_at_tcp_mm": 1000 * (tcp[1] - h),
                        "cam_to_plane_m": float(((T_cam[t][:3, 3] - p0) * n).sum())})
        if a.verbose:
            for r in per:
                print(f"   frame {r['t']:3d} TCP y {1000 * T_tcp[r['t']][1, 3]:7.0f}  plane y {r['table_y_at_tcp_mm']:7.0f}  "
                      f"camera to plane {r['cam_to_plane_m']:.2f} m  share {r['share']:.2f}")
        good = [r for r in per if r["share"] > a.min_share]
        if len(good) < 3:
            print(f"episode {e}: only {len(good)} of {len(per)} frames show a level plane on over 20% of the map "
                  f"(shares {[round(r['share'], 2) for r in per]})")
            continue
        ty = np.median([r["table_y_at_tcp_mm"] for r in good])
        y = 1000 * T_tcp[:, 1, 3]
        row = {"episode": int(e), "frames_with_plane": len(good), "table_y_mm": float(ty),
               "table_y_spread_mm": float(np.percentile([r["table_y_at_tcp_mm"] for r in good], 75)
                                          - np.percentile([r["table_y_at_tcp_mm"] for r in good], 25)),
               "h_half_mm": float(y[ev["t_half"]] - ty), "h_bottom_mm": float(y[ev["t_bottom"]] - ty),
               "h_closed_mm": float(y[ev["t_closed"]] - ty) if ev["t_closed"] >= 0 else np.nan,
               "h_start_mm": float(y[0] - ty), "cam_to_plane_median_m": float(np.median([r["cam_to_plane_m"] for r in good])),
               "h_half_from_own_frame_mm": next((r["h_tcp_mm"] for r in per if r["t"] == ev["t_half"]), np.nan),
               "half_above_bottom_mm": float(y[ev["t_half"]] - y[ev["t_bottom"]])}
        rows.append(row)
        print(f"episode {e}: table y {ty:.0f} mm (IQR {row['table_y_spread_mm']:.0f} over {len(good)} frames); TCP above table "
              f"at half-close {row['h_half_mm']:.0f}, lowest {row['h_bottom_mm']:.0f}, closed {row['h_closed_mm']:.0f}, "
              f"start {row['h_start_mm']:.0f} mm", flush=True)
    keys = list(rows[0])
    with (out / "demo_tcp_above_table.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for k in ("h_half_mm", "h_closed_mm", "h_bottom_mm", "h_start_mm", "table_y_spread_mm", "half_above_bottom_mm"):
        d = dist([r[k] for r in rows])
        print(f"{k:22s} median {d['median']:6.1f}  p10 {d['p10']:6.1f}  p90 {d['p90']:6.1f}  n {d['n']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inputs")
    s.add_argument("--runs", nargs="*", default=[], help="npz stamps; default: every run of the day")
    s.add_argument("--light", action="store_true", help="no pictures or depth (enough for the chain stage)")
    s.add_argument("--out", default=str(OUT))
    s = sub.add_parser("evo1")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--runs", nargs="+", default=FIRST_RGB)
    s.add_argument("--rtc", nargs="+", default=["logged", "off"], choices=["logged", "off"])
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument("--denoise-steps", type=int, default=10)
    s.add_argument("--image", default="jpg", choices=["jpg", "mp4"])
    s.add_argument("--task", default="put the tape in the bowl")
    s.add_argument("--device", default="mps")
    s.add_argument("--out", default=str(OUT))
    s = sub.add_parser("table")
    s.add_argument("--demo-episodes", type=int, nargs="*", default=[], help="also the demonstrations (their depth reads 0.6-1 m at the grasp: not usable as it is)")
    s.add_argument("--out", default=str(OUT))
    s = sub.add_parser("chain")
    s.add_argument("--runs", nargs="*", default=[], help="default: every run with an inputs file")
    s.add_argument("--out", default=str(OUT))
    s = sub.add_parser("demo_table")
    s.add_argument("--episodes", type=int, nargs="+", default=list(range(0, 196, 5)))
    s.add_argument("--frames-per-episode", type=int, default=14)
    s.add_argument("--min-share", type=float, default=0.2)
    s.add_argument("--verbose", action="store_true")
    s.add_argument("--out", default=str(OUT))
    s = sub.add_parser("plot")
    s.add_argument("--out", default=str(OUT))
    s = sub.add_parser("analyze")
    s.add_argument("--models", nargs="+", default=[], help="label=prediction prefix, e.g. new=rowema_off")
    s.add_argument("--reference", default="old", help="the label the paired differences are taken against")
    s.add_argument("--validate", nargs="*", default=[], help="prediction prefixes to compare with the logged chunks")
    s.add_argument("--runs", nargs="+", default=["170659", "170814", "170934", "171123", "171219"])
    s.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    {"inputs": build_inputs, "evo1": run_evo1, "table": table_stage, "analyze": lambda a: analyze(a), "plot": lambda a: plot(a), "chain": lambda a: chain(a), "demo_table": lambda a: demo_table(a)}[a.cmd](a)


# ------------------------------------------------------------------ stage 4: analysis

HALF, CLOSED, OPEN = 0.050, 0.020, 0.080  # m of dataset width: half-open, fully closed, open (robot open reads ~96)
GRASP_H = 0.015  # m: TCP height above the table taken as "right" (fingertips half-way down a ~32-36 mm tape wall)


def q(x, p):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else np.nan


def dist(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"n": len(x), "median": q(x, 50), "p10": q(x, 10), "p90": q(x, 90)}


def plan_metrics(T_now: np.ndarray, rel: np.ndarray, w: np.ndarray) -> dict:
    """Where one chunk (positions relative to T_now, widths) closes, in the arm's base frame, mm."""
    z = 1000 * (rel @ T_now[:3, :3].T + T_now[:3, 3])[:, 2]
    below = np.nonzero(w < HALF)[0]
    shut = np.nonzero(w < CLOSED)[0]
    r_half = int(below[0]) if len(below) else -1
    r_closed = int(shut[0]) if len(shut) else -1
    zmin = float(z.min())
    from scipy.ndimage import uniform_filter1d

    zs = uniform_filter1d(z, 5, mode="nearest")  # the planned height with the row-to-row jitter averaged out
    smooth = {"z_min_s5": float(zs.min()), "z_half_s5": float(zs[r_half]) if r_half >= 0 else np.nan,
              "rel_half_s5": float(zs[r_half] - zs.min()) if r_half >= 0 else np.nan}
    return {**smooth, "plans_close": r_half >= 0, "r_half": r_half, "r_closed": r_closed,
            "z_half": float(z[r_half]) if r_half >= 0 else np.nan,
            "z_closed": float(z[r_closed]) if r_closed >= 0 else np.nan,
            "z_min": zmin, "r_min": int(z.argmin()),
            "z_min_to_half": float(z[: r_half + 1].min()) if r_half >= 0 else np.nan,
            "rel_half": float(z[r_half]) - zmin if r_half >= 0 else np.nan, "z_end": float(z[-1])}


def validation(out: Path, names: list, runs: list) -> list:
    """Replay vs logged chunk, against the replay's own seed-to-seed spread, by row band (mm)."""
    rows = []
    bands = {"rows 0-7": slice(0, 8), "rows 8-15": slice(8, 16), "rows 16-31": slice(16, 32), "row 31": slice(31, 32)}
    for name in names:
        for stamp in runs:
            fn = out / f"pred_{name}_{stamp}.npz"
            if not fn.exists():
                continue
            f, p = np.load(out / f"inputs_{stamp}.npz"), np.load(fn)
            P, L = p["rel_pos"][..., :32, :], f["logged_rel_pos"]
            S = len(P)
            e = np.linalg.norm(P - L[None], axis=-1) * 1000  # S, C, H
            pairs = [(i, j) for i in range(S) for j in range(i + 1, S)]
            sp = np.stack([np.linalg.norm(P[i] - P[j], axis=-1) * 1000 for i, j in pairs])
            ew = np.abs(p["width"][..., :32] - f["logged_width"][None]) * 1000
            sw = np.stack([np.abs(p["width"][i] - p["width"][j])[..., :32] * 1000 for i, j in pairs])
            row = {"model": name, "run": stamp, "chunks": P.shape[1], "seeds": S}
            for b, sl in bands.items():
                row[f"vs_logged_{b}"] = float(np.median(e[..., sl].mean(-1)))
                row[f"seed_spread_{b}"] = float(np.median(sp[..., sl].mean(-1)))
            row["vs_logged_width"] = float(np.median(ew.mean(-1)))
            row["seed_spread_width"] = float(np.median(sw.mean(-1)))
            row["ratio_rows_8_31"] = float(np.median(e[..., 8:].mean(-1)) / np.median(sp[..., 8:].mean(-1)))
            rows.append(row)
    return rows


def robot_closes(f, width_of) -> list:
    """The real gripper's closes in one run: measured width falls through HALF after having been above OPEN."""
    ps = f["log_step"]
    wm, wd = width_of(f["log_measured"][:, GI]), width_of(f["log_desired"][:, GI])
    z = 1000 * f["log_tcp_meas"][:, 2, 3]
    zc = 1000 * f["log_tcp_targ"][:, 2, 3]
    ev, armed = [], False
    for i in range(len(ps)):
        if wm[i] > OPEN:
            armed = True
        elif armed and wm[i] < HALF:
            armed = False
            top = max(0, i - 60)
            j = i
            while j > top and wd[j - 1] >= wd[j] - 1e-4 and wd[j] < wd[top: i + 1].max() - 0.005:
                j -= 1
            lo, hi = max(0, i - 40), min(len(ps), i + 40)
            k_shut = next((k for k in range(i, min(len(ps), i + 60)) if wm[k] < CLOSED + 0.01), -1)
            ev.append({"i_start": j, "i_half": i, "step_start": int(ps[j]), "step_half": int(ps[i]),
                       "z_meas_start": z[j], "z_meas_half": z[i], "z_cmd_half": zc[i],
                       "z_meas_min_2s": float(z[lo:hi].min()), "z_meas_shut": z[k_shut] if k_shut >= 0 else np.nan,
                       "width_shut_mm": 1000 * wm[k_shut] if k_shut >= 0 else np.nan})
    return ev


def analyze(a) -> None:
    import csv

    sys.path.insert(0, str(YAM))
    from yam_console import decode as dc
    from yam_console import kinematics_core as kc

    gap_closed, gap_open = dc.arm_gap_range(kc.load_arm(end_effector="umi_phone_plate_20deg"))

    def width_of(c):
        return WIDTH_CLOSED + (WIDTH_OPEN - WIDTH_CLOSED) / HAND_GAP_OPEN * (
            gap_closed + np.asarray(c, float) * (gap_open - gap_closed))

    out = Path(a.out)
    models = dict(m.split("=", 1) for m in a.models)  # label -> prediction file prefix
    runs = a.runs

    def write(name, rows):
        if not rows:
            return
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (out / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows([{k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
        print(f"wrote {out / name} ({len(rows)} rows)")

    # ---- step 1: how well the replays reproduce the logged chunks
    val = validation(out, a.validate, runs)
    write("validation_vs_logged.csv", val)
    for r in val:
        print(f"  {r['model']:34s} {r['run']} vs logged / seed spread (mm): rows 8-15 {r['vs_logged_rows 8-15']:.1f} / "
              f"{r['seed_spread_rows 8-15']:.1f}, rows 16-31 {r['vs_logged_rows 16-31']:.1f} / "
              f"{r['seed_spread_rows 16-31']:.1f}, ratio {r['ratio_rows_8_31']:.2f}; width {r['vs_logged_width']:.1f} / "
              f"{r['seed_spread_width']:.1f}")

    # ---- the table in the arm's frame, from the depth runs
    tab = [r for r in csv.DictReader((out / "table_height_from_depth.csv").open()) if r["source"] == "robot"]
    # only planes that look like the table: level in the arm's frame and covering a good share of the picture. The
    # depth of the runs from 22:51 on (the app's ARKit depth) puts the "table" 0.4-0.9 m down and 20-40 deg off level:
    # not usable, like the demonstrations' depth
    tz = np.array([float(r["table_z_mm"]) for r in tab if float(r["z_fk_mm"]) < 60
                   and float(r["normal_vs_up_deg"]) < 8 and float(r["plane_share"]) > 0.3])
    table_z = float(np.median(tz))
    z_ref = table_z + 1000 * GRASP_H
    print(f"table at z = {table_z:.1f} mm in the base frame (median of {len(tz)} low depth views, IQR "
          f"{q(tz, 25):.1f}..{q(tz, 75):.1f}); reference TCP height for the grasp {z_ref:.1f} mm")

    # ---- step 3: every chunk, every model, every seed
    chunk_rows, close_rows = [], []
    for stamp in runs:
        f = np.load(out / f"inputs_{stamp}.npz")
        C = len(f["k0"])
        preds = {"logged": (f["logged_rel_pos"][None], f["logged_width"][None])}
        for label, prefix in models.items():
            fn = out / f"pred_{prefix}_{stamp}.npz"
            if fn.exists():
                p = np.load(fn)
                preds[label] = (p["rel_pos"], p["width"])
        evs = robot_closes(f, width_of)
        k0, land, acc = f["k0"], f["land"], f["accepted"]
        window = np.full(C, -1)  # the close event a chunk precedes (observed in the 2 s before the close starts)
        for e_i, ev in enumerate(evs):
            sel = (k0 <= ev["step_start"]) & (k0 >= ev["step_start"] - 40)
            window[sel & (window < 0)] = e_i
        for ci in range(C):
            T_now = f["T_now"][ci]
            base = {"run": stamp, "chunk": ci, "k0": int(k0[ci]), "z_now": 1000 * T_now[2, 3],
                    "width_now_mm": 1000 * float(f["width_now"][ci]), "open_now": bool(f["width_now"][ci] > OPEN),
                    "close_event": int(window[ci]), "limit": str(f["limit"][ci])}
            for label, (P, W) in preds.items():
                for s in range(len(P)):
                    m = plan_metrics(T_now, P[s, ci], W[s, ci])
                    chunk_rows.append({**base, "model": label, "seed": s, **m})
        # the actual closes, and the logged chunk that was playing when each began
        for e_i, ev in enumerate(evs):
            playing = np.nonzero(acc & (land <= ev["step_start"]))[0]
            row = {"run": stamp, "event": e_i, **{k: v for k, v in ev.items() if not k.startswith("i_")}}
            if len(playing):
                ci = int(playing[-1])
                m = plan_metrics(f["T_now"][ci], f["logged_rel_pos"][ci], f["logged_width"][ci])
                ms = plan_metrics(f["T_now"][ci], f["logged_sent_pos"][ci], f["logged_width"][ci])
                row.update({"cmd_chunk": ci, "cmd_k0": int(k0[ci]), "cmd_z_now": 1000 * f["T_now"][ci][2, 3],
                            "plan_r_half": m["r_half"], "plan_step_half": int(k0[ci]) + m["r_half"] if m["r_half"] >= 0 else -1,
                            "plan_z_half": m["z_half"], "plan_z_min": m["z_min"], "plan_rel_half": m["rel_half"],
                            "sent_z_half": ms["z_half"], "meas_minus_plan_half": ev["z_meas_half"] - m["z_half"],
                            "steps_late_vs_plan": ev["step_half"] - (int(k0[ci]) + m["r_half"]) if m["r_half"] >= 0 else np.nan,
                            "limit_in_window": ",".join(sorted(set(str(x) for x in f["limit"][(k0 <= ev["step_half"]) & (k0 >= ev["step_start"] - 40)]))) })
            close_rows.append(row)
    # per real close: does each model plan a close in the 2 s before it, and where
    ev_rows = []
    for ev in close_rows:
        for label in ["logged"] + list(models):
            rs = [r for r in chunk_rows if r["run"] == ev["run"] and r["close_event"] == ev["event"] and r["model"] == label]
            if not rs:
                continue
            c = [r for r in rs if r["plans_close"]]
            ev_rows.append({"run": ev["run"], "event": ev["event"], "model": label,
                            "chunks": len({r["chunk"] for r in rs}), "samples": len(rs),
                            "share_planning_close": len(c) / len(rs),
                            "z_half_median": q([r["z_half"] for r in c], 50),
                            "rel_half_median": q([r["rel_half"] for r in c], 50),
                            "z_min_median": q([r["z_min"] for r in rs], 50),
                            "z_meas_half_real": ev["z_meas_half"], "z_meas_min_2s_real": ev["z_meas_min_2s"]})
    write("per_real_close_by_model.csv", ev_rows)
    write("chunks_all_models.csv", chunk_rows)
    write("robot_closes.csv", close_rows)

    # ---- step 4: distributions per model on the same chunks
    labels = ["logged"] + list(models)
    by = {}
    for r in chunk_rows:
        by.setdefault(r["model"], []).append(r)
    summary = []
    sets = {
        "open, close planned": lambda r: r["open_now"] and r["plans_close"],
        "pre-close window (2 s before a real close), close planned": lambda r: r["close_event"] >= 0 and r["plans_close"],
    }
    for run_sel in ["all"] + runs:
        for set_name, keep in sets.items():
            for label in labels:
                mine = [r for r in by.get(label, []) if run_sel == "all" or r["run"] == run_sel]
                rs = [r for r in mine if keep(r)]
                pool = [r for r in mine if (r["open_now"] if set_name.startswith("open") else r["close_event"] >= 0)]
                row = {"runs": run_sel, "set": set_name, "model": label, "samples_in_set": len(pool),
                       "chunks_in_set": len({(r["run"], r["chunk"]) for r in pool}),
                       "share_planning_close": len(rs) / max(len(pool), 1)}
                for key in ("r_half", "z_half", "z_closed", "z_min", "z_min_to_half", "rel_half", "z_now", "rel_half_s5",
                            "z_min_s5"):
                    d = dist([r[key] for r in rs])
                    row.update({f"{key}_{k}": v for k, v in d.items() if k != "n" or key == "z_half"})
                d = dist([r["z_half"] - z_ref for r in rs])
                row.update({f"abs_margin_{k}": v for k, v in d.items() if k != "n"})
                d = dist([r["z_half"] - table_z for r in rs])
                row.update({f"above_table_{k}": v for k, v in d.items() if k != "n"})
                d = dist([r["z_min_to_half"] - r["z_now"] for r in rs])
                row.update({f"descent_before_half_{k}": v for k, v in d.items() if k != "n"})
                summary.append(row)
    write("summary_by_model.csv", summary)
    for r in [r for r in summary if r["runs"] == "all"]:
        print(f"  [{r['set'][:12]}] {r['model']:10s} n {r['z_half_n']:4d} of {r['samples_in_set']:4d} "
              f"({100 * r['share_planning_close']:.0f}%): half-close row {r['r_half_median']:.0f}, z_half "
              f"{r['z_half_median']:.0f} [{r['z_half_p10']:.0f}, {r['z_half_p90']:.0f}] mm = {r['above_table_median']:.0f} above "
              f"table; above own lowest {r['rel_half_median']:.1f} [{r['rel_half_p10']:.1f}, {r['rel_half_p90']:.1f}]; "
              f"lowest {r['z_min_median']:.0f}; now {r['z_now_median']:.0f}")

    # paired: per chunk, the seed-median of each model, chunks where both plan a close
    paired = []
    per = {}
    for r in chunk_rows:
        if r["open_now"]:
            per.setdefault((r["run"], r["chunk"], r["model"]), []).append(r)
    for label in [m for m in models if m != a.reference]:
        for key in ("z_half", "rel_half", "rel_half_s5", "z_min", "z_min_s5", "r_half"):
            d = []
            for (run, ci, mdl), rs in per.items():
                if mdl != label or (run, ci, a.reference) not in per:
                    continue
                x = [r[key] for r in rs if r["plans_close"]]
                y = [r[key] for r in per[(run, ci, a.reference)] if r["plans_close"]]
                if x and y:
                    d.append(np.median(x) - np.median(y))
            paired.append({"model": label, "minus": a.reference, "metric": key, **dist(d)})
    write("paired_vs_reference.csv", paired)
    for r in paired:
        print(f"  paired {r['model']} - {r['minus']} {r['metric']}: median {r['median']:.1f} [{r['p10']:.1f}, {r['p90']:.1f}] n {r['n']}")

    (out / "analysis_meta.json").write_text(json.dumps({"gap_closed": gap_closed, "gap_open": gap_open, "table_z": table_z,
                                                        "z_ref": z_ref, "models": models, "runs": runs}))
    print("plots: run the plot stage (matplotlib is not in this environment)")


if __name__ == "__main__":
    main()
