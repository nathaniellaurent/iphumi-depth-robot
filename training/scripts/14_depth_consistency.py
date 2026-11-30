"""Does the wrist depth follow the true distance to the table, in the demonstrations and on the robot, and does the
depth policy use it?

Stages (each writes CSVs into --out, default outputs/eval/depth_consistency):
  decode    every depth frame of the dataset as 12-bit codes at half resolution (96 x 128), into --cache (a .npy).
  demos     per demonstration frame from the start of the first descent to its lowest point: the measured depth in a
            fixed table window (tape, bowl, dark pixels and anything geometry puts past 1 m left out) and on the tape,
            against the depth that geometry predicts for the same pixels. Geometry: camera pose = action pose x
            inverse(tcp_pose_in_arkit_frame), ARKit +y up, the table from the tape's apparent size
            (outputs/eval/grasp_height/tape_demo_pictures.csv) or, without it, 16 mm below the lowest TCP point.
  robot     the same numbers for every robot observation with depth (outputs/eval/grasp_height/replay/inputs_*.npz:
            the picture, depth and intrinsics the policy got, and the TCP pose from the arm's forward kinematics),
            table at z = -18.8 mm in the arm's base frame.
  fits      per episode / run: slope, correlation and scatter of measured against predicted depth; per distance bin:
            the slope inside the bin (a floor shows as a slope near 0), invalid pixels, nearest 1% of pixels.
  openloop  held-out episodes, stride-5 anchors: the policy's plan with the recorded depth against the plan with the
            depth replaced (constant, +-0.3 m, 20 frames later), measured against a second start noise.

Depth codes -> metres: exp(code / 4095 * (ln 6.5 - ln 3.55) + ln 3.55) - 3.5 (LeRobot's log quantisation with
depth_min 0.05, depth_max 3.0, shift 3.5; meta/info.json). The openloop stage checks this against LeRobot's decoder.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "data" / "lerobot" / "tape-bowl-v3"
GH = REPO / "outputs" / "eval" / "grasp_height"
CV_TO_ARKIT = np.diag([1.0, -1.0, -1.0, 1.0])
TABLE_Z_ROBOT = -0.0188  # m, arm base frame (second-phone depth views; 11_grasp_height.py)
TAPE_TOP = 0.0306  # m above the table (tape_calibration.json)
FALLBACK_BELOW_LOWEST = 0.016  # m: median lowest TCP height above the table in the demonstrations
GRID = (96, 128)  # half-resolution depth grid; grid pixel (r, c) is full-resolution pixel (2r, 2c)
WIN_R, WIN_C = (12, 60), (16, 112)  # fixed table window on the grid
FINGER_ROW = 88  # grid rows from here down can hold the fingers
BINS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80, 1.20]
DMIN, DMAX = 0.05, 3.0


def depth_from_code(code):
    return np.exp(np.asarray(code, float) / 4095 * (np.log(6.5) - np.log(3.55)) + np.log(3.55)) - 3.5


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def side():
    return json.loads((ROOT / "meta" / "iphumi.json").read_text())


def tcp_cv():
    return CV_TO_ARKIT @ np.array(side()["tcp_pose_in_arkit_frame"], float)  # OpenCV camera <- TCP


# ---------------------------------------------------------------- decode
def decode(a):
    files = sorted((ROOT / "videos" / "observation.depth.wrist" / "chunk-000").glob("file-*.mp4"))
    n = json.loads((ROOT / "meta" / "info.json").read_text())["total_frames"]
    mm = np.lib.format.open_memmap(a.cache, mode="w+", dtype=np.uint16, shape=(n, *GRID))
    k, fs = 0, 192 * 256 * 2
    for p in files:
        pr = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(p), "-f", "rawvideo", "-pix_fmt", "gray12le", "-"],
                              stdout=subprocess.PIPE)
        while True:
            b = pr.stdout.read(fs)
            if len(b) < fs:
                break
            mm[k] = np.frombuffer(b, np.uint16).reshape(192, 256)[::2, ::2]
            k += 1
        pr.wait()
    assert k == n, (k, n)
    mm.flush()
    print(f"decoded {k} frames into {a.cache}")


# ---------------------------------------------------------------- shared per-picture measurement
def masks(img448):
    """Tape (blue), bowl (white) and dark pixels of the 448 x 448 letterboxed picture, sampled on the depth grid."""
    import cv2

    hsv = cv2.cvtColor(np.ascontiguousarray(img448), cv2.COLOR_RGB2HSV)
    blue = ((hsv[..., 0] >= 95) & (hsv[..., 0] <= 130) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 50)).astype(np.uint8)
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    white = ((hsv[..., 1] < 50) & (hsv[..., 2] > 190)).astype(np.uint8)
    dark = (hsv[..., 2] < 35).astype(np.uint8)
    rr = np.clip(np.round(56 + 3.5 * np.arange(GRID[0]) + 0.875).astype(int), 0, 447)
    cc = np.clip(np.round(3.5 * np.arange(GRID[1]) + 0.875).astype(int), 0, 447)
    g = lambda m: m[np.ix_(rr, cc)]  # noqa: E731
    k3 = np.ones((3, 3), np.uint8)
    tape_excl = cv2.dilate(g(blue), k3, iterations=2).astype(bool)
    tape_core = cv2.erode(g(blue), k3, iterations=1).astype(bool)
    white_excl = cv2.dilate(g(white), k3, iterations=1).astype(bool)
    return tape_excl, tape_core, white_excl, g(dark).astype(bool)


def predicted_depth(T_cam, K, up_axis, plane_height):
    """Depth along the optical axis to the horizontal plane at plane_height (world units) for every grid pixel.
    T_cam: world <- OpenCV camera. NaN where the ray does not reach the plane in front of the camera."""
    fx, fy, cx, cy = (float(x) for x in K)
    v, u = np.mgrid[0:GRID[0], 0:GRID[1]] * 2.0
    ray = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1) @ T_cam[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = (plane_height - T_cam[up_axis, 3]) / ray[..., up_axis]
    Z[~(Z > 0)] = np.nan
    return Z


def measure(depth, img448, T_cam, K, up_axis, table_h):
    """One picture's numbers. depth: grid metres."""
    tape_excl, tape_core, white_excl, dark = masks(img448)
    valid = (depth > DMIN + 1e-3) & (depth < DMAX - 1e-3)
    P = predicted_depth(T_cam, K, up_axis, table_h)
    Pt = predicted_depth(T_cam, K, up_axis, table_h + TAPE_TOP)
    win = np.zeros(GRID, bool)
    win[WIN_R[0]:WIN_R[1], WIN_C[0]:WIN_C[1]] = True
    tab = win & ~tape_excl & ~white_excl & ~dark & np.isfinite(P) & (P < 1.0)
    tab_v = tab & valid
    tp = tape_core & (np.arange(GRID[0])[:, None] < FINGER_ROW) & np.isfinite(Pt)
    tp_v = tp & valid
    d = valid.sum()
    out = {
        "cam_height_m": float(T_cam[up_axis, 3] - table_h),
        "view_tilt_deg": float(np.degrees(np.arccos(np.clip(-T_cam[up_axis, 2], -1, 1)))),
        "table_px": int(tab.sum()), "table_invalid_frac": float(1 - tab_v.sum() / max(tab.sum(), 1)),
        "table_measured_m": float(np.median(depth[tab_v])) if tab_v.sum() >= 200 else np.nan,
        "table_predicted_m": float(np.median(P[tab_v])) if tab_v.sum() >= 200 else np.nan,
        "tape_px": int(tp.sum()),
        "tape_measured_m": float(np.median(depth[tp_v])) if tp_v.sum() >= 30 else np.nan,
        "tape_predicted_m": float(np.median(Pt[tp_v])) if tp_v.sum() >= 30 else np.nan,
        "frame_invalid_frac": float(1 - d / depth.size),
        "frame_nearest1pct_m": float(np.percentile(depth[valid], 1)) if d else np.nan,
        "frame_median_m": float(np.median(depth[valid])) if d else np.nan,
        "centre_measured_m": float(np.median(depth[40:56, 56:72][valid[40:56, 56:72]])) if valid[40:56, 56:72].any() else np.nan,
        "centre_predicted_m": float(np.nanmedian(P[40:56, 56:72])) if np.isfinite(P[40:56, 56:72]).any() else np.nan,
    }
    return out


# ---------------------------------------------------------------- demonstrations
def demos(a):
    import av

    from iphumi_vla.geometry import pose9_to_mat

    b08 = load_module("close_events", "08b_demo_close_events.py")
    action, _, ep, index = b08.load_frames(ROOT)
    sd = side()
    names = sd["demo_by_episode"]
    Kd = {n: np.array(sd["K_depth_by_demo"][n], float) for n in names}
    T_inv = np.linalg.inv(tcp_cv())
    codes = np.load(a.cache, mmap_mode="r")
    E = pd.read_parquet(ROOT / "meta" / "episodes" / "chunk-000" / "file-000.parquet").set_index("episode_index")
    tape = pd.read_csv(GH / "tape_demo_pictures.csv")
    tape_y = {}
    for e, g in tape.groupby("episode"):
        g = g.nsmallest(5, "cam_h")  # the closest pictures, as 11_grasp_height.py does
        if len(g) >= 3:
            tape_y[int(e)] = float(g.table_y_mm.median()) / 1000

    want = {}  # global frame -> (episode, frame in episode, frames to the bottom)
    eps_info = {}
    for e in np.unique(ep):
        m = np.nonzero(ep == e)[0]
        y = action[m, 1]
        evs, _ = b08.close_events(action[m, 9], y)
        if not evs:
            continue
        tb = evs[0]["t_bottom"]
        lo = max(0, tb - 60)
        t0 = lo + int(np.argmax(y[lo:tb + 1]))
        if tb - t0 < 6:
            continue
        eps_info[int(e)] = (m, t0, tb)
        for t in range(t0, tb + 1):
            want[int(index[m[t]])] = (int(e), t, tb - t)

    rows = []
    t_start = time.time()
    for fi in sorted(E["videos/observation.images.wrist/file_index"].unique()):
        sub = E[E["videos/observation.images.wrist/file_index"] == fi]
        local = {}
        for e, r in sub.iterrows():
            if int(e) not in eps_info:
                continue
            m, t0, tb = eps_info[int(e)]
            off = round(float(r["videos/observation.images.wrist/from_timestamp"]) * 20)
            for t in range(t0, tb + 1):
                local[off + t] = int(index[m[t]])
        if not local:
            continue
        top = max(local)
        with av.open(str(ROOT / "videos" / "observation.images.wrist" / "chunk-000" / f"file-{int(fi):03d}.mp4")) as c:
            for i, fr in enumerate(c.decode(video=0)):
                if i in local:
                    g = local[i]
                    e, t, to_bottom = want[g]
                    m, t0, tb = eps_info[e]
                    n = names[e]
                    T_cam = pose9_to_mat(action[g, :9]) @ T_inv  # ARKit world <- OpenCV camera
                    if e in tape_y:
                        table_h, src = tape_y[e], "tape size"
                    else:
                        table_h, src = float(action[m, 1].min()) - FALLBACK_BELOW_LOWEST, "lowest point minus 16 mm"
                    K = [Kd[n][0, 0], Kd[n][1, 1], Kd[n][0, 2], Kd[n][1, 2]]
                    meas = measure(depth_from_code(codes[g]), fr.to_ndarray(format="rgb24"), T_cam, K, 1, table_h)
                    rows.append({"group": "demo " + b08.session_of(n), "source": "demo", "episode": e, "frame": g, "t": t,
                                 "frames_to_bottom": to_bottom, "table_from": src,
                                 "tcp_height_above_bottom_m": float(action[g, 1] - action[m[tb], 1]), **meas})
                if i >= top:
                    break
        print(f"rgb file {fi}: {len(rows)} frames measured, {time.time() - t_start:.0f} s", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(Path(a.out) / "demo_frames.csv", index=False, float_format="%.5f")
    print(f"demo frames: {len(D)} from {D.episode.nunique()} episodes")


# ---------------------------------------------------------------- robot
def robot(a):
    T_inv = np.linalg.inv(tcp_cv())
    rows = []
    for f in sorted((GH / "replay").glob("inputs_*.npz")):
        zf = np.load(f)
        if "depth" not in zf.files:
            continue
        z = {k: zf[k] for k in ("img", "depth", "depth_K", "T_now", "k0", "width_now")}  # npz re-reads a key on every access
        if z["img"].shape[1] < 448:
            continue
        stamp = f.stem.split("_")[1]
        phone = "second phone" if "204000" < stamp < "210000" else ("first phone" if stamp > "220000" else "other")
        for ci in range(len(z["k0"])):
            T_cam = z["T_now"][ci] @ T_inv  # base <- OpenCV camera
            dep = z["depth"][ci].astype(float)[::2, ::2]
            meas = measure(dep, z["img"][ci], T_cam, z["depth_K"][ci], 2, TABLE_Z_ROBOT)
            rows.append({"group": phone, "source": "robot", "run": stamp, "chunk": ci, "k0": int(z["k0"][ci]),
                         "width_now": float(z["width_now"][ci]), "fx": float(z["depth_K"][ci][0]), **meas})
    R = pd.DataFrame(rows)
    R.to_csv(Path(a.out) / "robot_frames.csv", index=False, float_format="%.5f")
    print(R.groupby("group").agg(runs=("run", "nunique"), observations=("chunk", "size")))


# ---------------------------------------------------------------- fits
def fit(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 6 or np.ptp(x) < 0.03:
        return None
    s, c = np.polyfit(x, y, 1)
    res = y - (s * x + c)
    return {"n": int(len(x)), "range_m": float(np.ptp(x)), "slope": float(s), "intercept_m": float(c),
            "corr": float(np.corrcoef(x, y)[0, 1]), "scatter_mm": float(1000 * res.std(ddof=2)),
            "offset_median_m": float(np.median(y - x))}


def fits(a):
    out = Path(a.out)
    D = pd.read_csv(out / "demo_frames.csv")
    R = pd.read_csv(out / "robot_frames.csv", dtype={"run": str})
    R = R[R.group != "other"]
    D["unit"] = D.episode.astype(str)
    R["unit"] = R.run
    A = pd.concat([D, R], ignore_index=True)
    # collapsed pictures: the whole depth map reads under 0.15 m where geometry puts the table past 0.2 m. They last
    # 1 to 3 frames, are counted here and left out of every fit (they would dominate a least-squares line).
    A["collapsed"] = (A.frame_median_m < 0.15) & (A.table_predicted_m > 0.2)
    A.groupby("group").agg(pictures=("collapsed", "size"), collapsed=("collapsed", "sum"),
                           units=("unit", "nunique"),
                           units_with_collapsed=("unit", lambda u: u[A.loc[u.index, "collapsed"]].nunique())
                           ).to_csv(out / "collapsed_pictures.csv")
    A = A[~A.collapsed].copy()
    D = A[A.source == "demo"]

    # at the grasp: one value per demo episode (median of its last 4 frames before the lowest point), and every
    # robot observation with the table under 0.25 m. Does the reading tell one grasp's distance from another's?
    gr = []
    bot = D[D.frames_to_bottom <= 3].groupby("episode").agg(m=("table_measured_m", "median"), p=("table_predicted_m", "median"))
    near = {g: A[(A.group == g) & (A.table_predicted_m < 0.25)].rename(columns={"table_measured_m": "m", "table_predicted_m": "p"})
            for g in ("first phone", "second phone")}
    for name, t in (("demos, lowest point of each descent", bot), *((f"{g}, observations under 0.25 m", near[g]) for g in near)):
        t = t.dropna(subset=["m", "p"])
        gr.append({"what": name, "count": len(t), "true_distance_median_m": t.p.median(),
                   "true_distance_p10_m": t.p.quantile(0.1), "true_distance_p90_m": t.p.quantile(0.9),
                   "measured_median_m": t.m.median(), "measured_p10_m": t.m.quantile(0.1), "measured_p90_m": t.m.quantile(0.9),
                   "corr_measured_with_true": float(np.corrcoef(t.m, t.p)[0, 1])})
    pd.DataFrame(gr).to_csv(out / "at_the_grasp.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(gr).round(3).to_string(index=False))

    # timing check on the demonstrations: does depth line up better with the pose some frames earlier or later?
    lag_rows = []
    for k in range(-4, 5):
        xs, ys = [], []
        for e, g in D.sort_values("t").groupby("episode"):
            x = g.table_predicted_m.to_numpy()
            y = g.table_measured_m.to_numpy()
            if len(g) < 12:
                continue
            xx = np.roll(x, -k)[max(0, -k): len(x) - max(0, k)]
            yy = y[max(0, -k): len(y) - max(0, k)]
            ok = np.isfinite(xx) & np.isfinite(yy)
            xs.append(xx[ok] - xx[ok].mean())
            ys.append(yy[ok] - yy[ok].mean())
        x, y = np.concatenate(xs), np.concatenate(ys)
        lag_rows.append({"depth_compared_with_pose_frames_later": k, "within_episode_corr": float(np.corrcoef(x, y)[0, 1])})
    pd.DataFrame(lag_rows).to_csv(out / "demo_timing_check.csv", index=False, float_format="%.4f")

    unit_rows = []
    for (grp, unit), g_all in A.groupby(["group", "unit"]):
        for region in ("table", "tape", "table under 0.35 m"):
            g = g_all[g_all.table_predicted_m < 0.35] if region == "table under 0.35 m" else g_all
            region_col = "table" if region == "table under 0.35 m" else region
            r = fit(g[f"{region_col}_predicted_m"].to_numpy(), g[f"{region_col}_measured_m"].to_numpy())
            if r is None:
                continue
            h = fit(g.cam_height_m.to_numpy(), g[f"{region_col}_measured_m"].to_numpy())
            unit_rows.append({"group": grp, "source": g.source.iloc[0], "unit": unit, "region": region, **r,
                              "slope_per_camera_height": h["slope"] if h else np.nan,
                              "table_from": g.table_from.iloc[0] if "table_from" in g and isinstance(g.table_from.iloc[0], str) else "arm kinematics"})
    U = pd.DataFrame(unit_rows)
    # demonstrations: how much of the scatter is frame-to-frame jitter (neighbouring frames, 50 ms apart) and how much
    # changes over half a second (10 frames), around each episode's line
    jit = []
    for e, g in D.sort_values("t").groupby("episode"):
        r = fit(g.table_predicted_m.to_numpy(), g.table_measured_m.to_numpy())
        if r is None:
            continue
        res = pd.Series(g.table_measured_m.to_numpy() - (r["slope"] * g.table_predicted_m.to_numpy() + r["intercept_m"]),
                        index=g.t.to_numpy()).reindex(range(int(g.t.min()), int(g.t.max()) + 1))
        jit.append({"group": g.group.iloc[0], "episode": e,
                    "noise_neighbouring_frames_mm": float(1000 * res.diff(1).std() / np.sqrt(2)),
                    "noise_half_second_apart_mm": float(1000 * res.diff(10).std() / np.sqrt(2))})
    J = pd.DataFrame(jit)
    J.to_csv(out / "demo_noise_by_time_apart.csv", index=False, float_format="%.2f")
    print(J.groupby("group")[["noise_neighbouring_frames_mm", "noise_half_second_apart_mm"]].median().round(1))
    print("all demos", J[["noise_neighbouring_frames_mm", "noise_half_second_apart_mm"]].median().round(1).to_dict())
    U.to_csv(out / "fits_per_episode_or_run.csv", index=False, float_format="%.4f")

    def q(x, p):
        return float(np.nanpercentile(x, p)) if len(x) else np.nan

    grp_rows = []
    for (grp, region), g in U.groupby(["group", "region"]):
        grp_rows.append({"group": grp, "region": region, "units": len(g), "frames": int(g.n.sum()),
                         "slope_median": g.slope.median(), "slope_p10": q(g.slope, 10), "slope_p90": q(g.slope, 90),
                         "corr_median": g["corr"].median(), "corr_p10": q(g["corr"], 10), "corr_p90": q(g["corr"], 90),
                         "scatter_mm_median": g.scatter_mm.median(), "scatter_mm_p10": q(g.scatter_mm, 10),
                         "scatter_mm_p90": q(g.scatter_mm, 90), "offset_m_median": g.offset_median_m.median(),
                         "offset_m_p10": q(g.offset_median_m, 10), "offset_m_p90": q(g.offset_median_m, 90),
                         "share_slope_between_0p8_and_1p2": float(((g.slope > 0.8) & (g.slope < 1.2)).mean()),
                         "share_slope_below_0p3": float((g.slope < 0.3).mean())})
    for src, sel in (("all demos", U.source == "demo"),):
        for region in ("table", "tape", "table under 0.35 m"):
            g = U[sel & (U.region == region)]
            grp_rows.append({"group": src, "region": region, "units": len(g), "frames": int(g.n.sum()),
                             "slope_median": g.slope.median(), "slope_p10": q(g.slope, 10), "slope_p90": q(g.slope, 90),
                             "corr_median": g["corr"].median(), "corr_p10": q(g["corr"], 10), "corr_p90": q(g["corr"], 90),
                             "scatter_mm_median": g.scatter_mm.median(), "scatter_mm_p10": q(g.scatter_mm, 10),
                             "scatter_mm_p90": q(g.scatter_mm, 90), "offset_m_median": g.offset_median_m.median(),
                             "offset_m_p10": q(g.offset_median_m, 10), "offset_m_p90": q(g.offset_median_m, 90),
                             "share_slope_between_0p8_and_1p2": float(((g.slope > 0.8) & (g.slope < 1.2)).mean()),
                             "share_slope_below_0p3": float((g.slope < 0.3).mean())})
    G = pd.DataFrame(grp_rows)
    G.to_csv(out / "fits_per_group.csv", index=False, float_format="%.4f")

    # per distance bin: pooled slope inside the bin after removing each episode's / run's mean in that bin
    A["all_demos"] = np.where(A.source == "demo", "all demos", A.group)
    bin_rows = []
    for gcol in ("group", "all_demos"):
        for region in ("table", "tape"):
            x_all, y_all = A[f"{region}_predicted_m"], A[f"{region}_measured_m"]
            b = pd.cut(x_all, BINS)
            for (grp, bb), g in A.assign(_b=b).groupby([gcol, "_b"], observed=True):
                if gcol == "all_demos" and not grp.startswith("all demos"):
                    continue
                x, y = g[f"{region}_predicted_m"], g[f"{region}_measured_m"]
                ok = x.notna() & y.notna()
                g, x, y = g[ok], x[ok], y[ok]
                if len(g) < 10:
                    continue
                xc = x - g.groupby("unit")[f"{region}_predicted_m"].transform("mean")
                yc = y - g.groupby("unit")[f"{region}_measured_m"].transform("mean")
                ss = float((xc ** 2).sum())
                slope = float((xc * yc).sum() / ss) if ss > 0 and np.sqrt(ss / len(g)) > 0.004 else np.nan
                bin_rows.append({"group": grp, "region": region, "bin_from_m": bb.left, "bin_to_m": bb.right,
                                 "frames": len(g), "units": g.unit.nunique(),
                                 "predicted_median_m": float(x.median()), "measured_median_m": float(y.median()),
                                 "measured_p10_m": float(y.quantile(0.1)), "measured_p90_m": float(y.quantile(0.9)),
                                 "slope_inside_bin": slope,
                                 "spread_of_x_inside_bin_mm": float(1000 * np.sqrt(ss / len(g))),
                                 "table_invalid_frac_median": float(g.table_invalid_frac.median()),
                                 "frame_invalid_frac_median": float(g.frame_invalid_frac.median()),
                                 "frame_nearest1pct_median_m": float(g.frame_nearest1pct_m.median())})
    B = pd.DataFrame(bin_rows)
    B.to_csv(out / "by_distance_bin.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(lag_rows).to_string(index=False))
    print(G.round(3).to_string(index=False))
    print(B[B.region == "table"].round(3).to_string(index=False))


# ---------------------------------------------------------------- open loop
H = 32
FUTURE = 20


def anchor_noise(frames, seed):
    import torch

    out = []
    for f in frames:
        g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(f))
        out.append(torch.rand(H, 10, generator=g) * 2 - 1)
    return torch.stack(out)


def openloop(a):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets import EpisodeAwareSampler, LeRobotDataset
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    import lerobot_policy_evo1_depth  # noqa: F401
    from iphumi_vla.geometry import pose9_to_mat

    out = Path(a.out)
    name, ckpt = a.checkpoint
    per_anchor = out / f"openloop_{name}_per_anchor.csv"
    if per_anchor.exists():
        raise SystemExit(f"{per_anchor} exists")
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = a.device
    cfg.num_inference_timesteps = a.denoise_steps
    policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg)
    pre, post = make_pre_post_processors(cfg, pretrained_path=ckpt,
                                         preprocessor_overrides={"device_processor": {"device": a.device}})
    assert cfg.chunk_size == H and cfg.depth_mode != "none"
    n_exec = cfg.n_action_steps
    meta = LeRobotDatasetMetadata(a.repo_id, root=ROOT)
    eps = list(range(a.first_episode, a.last_episode + 1))
    ds = LeRobotDataset(a.repo_id, root=ROOT, episodes=eps, delta_timestamps=resolve_delta_timestamps(cfg, meta),
                        depth_output_unit="m")
    anchors = list(EpisodeAwareSampler(ds.meta.episodes["dataset_from_index"], ds.meta.episodes["dataset_to_index"],
                                       episode_indices_to_use=ds.episodes, drop_n_last_frames=H - 1, shuffle=False,
                                       absolute_to_relative_idx=ds.absolute_to_relative_idx))[::5]
    a2r = ds.absolute_to_relative_idx
    rel = (lambda g: g) if a2r is None else (lambda g: a2r[g])
    ep_end = pd.read_parquet(ROOT / "meta" / "episodes" / "chunk-000" / "file-000.parquet").set_index(
        "episode_index")["dataset_to_index"]
    sd = side()
    fxk = lambda K: [K[0][0], K[1][1], K[0][2], K[1][2]]  # noqa: E731
    depth_K = torch.tensor([fxk(sd["K_depth_by_demo"][n]) for n in sd["demo_by_episode"]])
    codes = np.load(a.cache, mmap_mode="r") if a.cache else None

    cache, use = {}, {"on": False}
    original = type(policy)._compute_fused_tokens.__get__(policy)

    def cached(*args, **kw):
        if not use["on"]:
            return original(*args, **kw)
        if "v" not in cache:
            cache["v"] = original(*args, **kw)
        return cache["v"]

    policy._compute_fused_tokens = cached

    def predict(obs, ep_idx, noise):
        mi = pre(obs)
        mi["depth_intrinsics"] = depth_K[ep_idx.long()]
        with torch.no_grad():
            return post(policy.predict_action_chunk(mi, noise=noise)).float().cpu().numpy()

    dkey = cfg.depth_key
    variants = ["recorded", "second noise", "constant", "plus 0.3 m", "minus 0.3 m", "20 frames later"]
    rows, decode_diff = [], []
    t0 = time.time()
    batches = [anchors[i:i + a.batch_size] for i in range(0, len(anchors), a.batch_size)]
    for bi, idx in enumerate(batches):
        items = [ds[i] for i in idx]
        gframes = [int(it["index"]) for it in items]
        epi = [int(it["episode_index"]) for it in items]
        fut = []
        for it, gf, e in zip(items, gframes, epi):
            ft = ds[rel(min(gf + FUTURE, int(ep_end[e]) - 1))]
            assert int(ft["episode_index"]) == e
            fut.append(ft[dkey])
        batch = torch.utils.data.default_collate(items)
        obs = {k: v for k, v in batch.items() if k.startswith("observation.") or k == "task"}
        dep = obs[dkey].float()
        if codes is not None:  # the decoding used by the demos stage against LeRobot's
            d0 = dep.reshape(len(idx), -1, *dep.shape[-2:])[:, -1, ::2, ::2].numpy()
            mine = depth_from_code(codes[gframes])
            decode_diff.append(float(np.abs(d0 - mine).max()))
        valid = (dep > DMIN + 1e-3) & (dep < DMAX - 1e-3)
        med = torch.stack([dep[j][valid[j]].median() for j in range(len(idx))])
        lo, hi = DMIN + 2e-3, DMAX - 2e-3
        shape = (-1,) + (1,) * (dep.dim() - 1)
        alt = {"constant": med.view(shape).expand_as(dep).clone(),
               "plus 0.3 m": torch.clamp(dep + 0.3, lo, hi), "minus 0.3 m": torch.clamp(dep - 0.3, lo, hi),
               "20 frames later": torch.stack(fut).float().reshape(dep.shape)}
        ep_idx = batch["episode_index"]
        nA, nB = anchor_noise(gframes, a.seed), anchor_noise(gframes, a.seed + 1)
        P = {}
        cache.clear()
        use["on"] = True
        P["recorded"] = predict(obs, ep_idx, nA)
        P["second noise"] = predict(obs, ep_idx, nB)
        use["on"] = False
        for v, d in alt.items():
            o = dict(obs)
            o[dkey] = d.to(batch[dkey].dtype)
            P[v] = predict(o, ep_idx, nA)
        T_anchor = pose9_to_mat(batch["action"][:, 0, :9].numpy())  # recorded pose at the anchor (ARKit world)
        for v in variants:
            pr = P[v]
            T = T_anchor[:, None] @ pose9_to_mat(pr[..., :9])  # chunk is relative to the anchor's TCP frame
            for j in range(len(idx)):
                w = pr[j, :, 9]
                below = np.nonzero(w < a.half_width_m)[0]
                hr = int(below[0]) if len(below) else -1
                rows.append({"variant": v, "episode": epi[j], "frame": gframes[j],
                             "depth_median_m": float(med[j]),
                             "x": T[j, :, 0, 3], "y": T[j, :, 1, 3], "z": T[j, :, 2, 3], "w": w,
                             "half_row": hr, "half_height_m": float(T[j, hr, 1, 3] - T_anchor[j, 1, 3]) if hr >= 0 else np.nan})
        el = time.time() - t0
        print(f"\r{name}: batch {bi + 1}/{len(batches)}  {el:.0f} s ({el / (bi + 1):.1f} s/batch)", end="", flush=True)
    print()
    del policy._compute_fused_tokens
    if decode_diff:
        print(f"largest difference between LeRobot's depth and the demos stage's decoding: {max(decode_diff) * 1000:.3f} mm")

    # per anchor and variant, against the recorded-depth plan
    base = {r["frame"]: r for r in rows if r["variant"] == "recorded"}
    pa = []
    for r in rows:
        b = base[r["frame"]]
        pv = np.stack([r["x"], r["y"], r["z"]], -1)
        pb = np.stack([b["x"], b["y"], b["z"]], -1)
        dpos = 1000 * np.linalg.norm(pv - pb, axis=-1)
        pa.append({"model": name, "variant": r["variant"], "episode": r["episode"], "frame": r["frame"],
                   "depth_median_m": r["depth_median_m"],
                   "executed_path_change_mm_mean": float(dpos[:n_exec].mean()),
                   "executed_end_change_mm": float(dpos[n_exec - 1]),
                   "executed_end_height_change_mm": float(1000 * (pv[n_exec - 1, 1] - pb[n_exec - 1, 1])),
                   "whole_chunk_change_mm_mean": float(dpos.mean()),
                   "half_row": r["half_row"], "half_row_recorded": b["half_row"],
                   "half_height_mm": 1000 * r["half_height_m"], "half_height_recorded_mm": 1000 * b["half_height_m"],
                   "width_change_mm_mean": float(1000 * np.abs(r["w"][:n_exec] - b["w"][:n_exec]).mean())})
    PA = pd.DataFrame(pa)
    PA.to_csv(per_anchor, index=False, float_format="%.3f")
    print(f"{len(anchors)} anchors, {time.time() - t0:.0f} s; written {per_anchor}")


def openloop_summary(a):
    out = Path(a.out)
    rows = []
    for f in sorted(out.glob("openloop_*_per_anchor.csv")):
        PA = pd.read_csv(f)
        for (m, v), g in PA.groupby(["model", "variant"], sort=False):
            if v == "recorded":
                continue
            both = g[(g.half_row >= 0) & (g.half_row_recorded >= 0)]
            dh = both.half_height_mm - both.half_height_recorded_mm
            dr = both.half_row - both.half_row_recorded
            rows.append({"model": m, "variant": v, "anchors": len(g),
                         "executed_path_change_mm_median": g.executed_path_change_mm_mean.median(),
                         "executed_path_change_mm_p90": g.executed_path_change_mm_mean.quantile(0.9),
                         "executed_end_change_mm_median": g.executed_end_change_mm.median(),
                         "executed_end_height_change_mm_median": g.executed_end_height_change_mm.median(),
                         "executed_end_height_change_mm_mean": g.executed_end_height_change_mm.mean(),
                         "width_change_mm_median": g.width_change_mm_mean.median(),
                         "half_close_anchors_both": len(both),
                         "half_close_planned_share": float((g.half_row >= 0).mean()),
                         "half_close_planned_share_recorded": float((g.half_row_recorded >= 0).mean()),
                         "half_close_row_change_median_abs": float(dr.abs().median()) if len(both) else np.nan,
                         "half_close_row_change_mean": float(dr.mean()) if len(both) else np.nan,
                         "half_close_height_change_mm_median_abs": float(dh.abs().median()) if len(both) else np.nan,
                         "half_close_height_change_mm_mean": float(dh.mean()) if len(both) else np.nan})
    S = pd.DataFrame(rows)
    S.to_csv(out / "openloop_summary.csv", index=False, float_format="%.3f")
    print(S.round(2).to_string(index=False))

    # the same, split by how high the hand is above its episode's lowest point at the anchor
    b08 = load_module("close_events", "08b_demo_close_events.py")
    action, _, ep, index = b08.load_frames(ROOT)
    low = pd.Series(action[:, 1]).groupby(ep).transform("min").to_numpy()
    height = pd.Series(1000 * (action[:, 1] - low), index=index)
    rows = []
    for f in sorted(out.glob("openloop_*_per_anchor.csv")):
        PA = pd.read_csv(f)
        PA["band"] = pd.cut(height.reindex(PA.frame).to_numpy(), [-1, 30, 80, 2000],
                            labels=["within 30 mm of the lowest point", "30 to 80 mm above", "more than 80 mm above"])
        for (m, v, b), g in PA.groupby(["model", "variant", "band"], sort=False, observed=True):
            if v == "recorded":
                continue
            rows.append({"model": m, "variant": v, "height_band": b, "anchors": len(g),
                         "executed_path_change_mm_median": g.executed_path_change_mm_mean.median(),
                         "executed_end_height_change_mm_median": g.executed_end_height_change_mm.median(),
                         "width_change_mm_median": g.width_change_mm_mean.median()})
    S2 = pd.DataFrame(rows).sort_values(["model", "height_band", "variant"])
    S2.to_csv(out / "openloop_by_height.csv", index=False, float_format="%.3f")
    print(S2.round(2).to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["decode", "demos", "robot", "fits", "openloop", "openloop_summary"])
    p.add_argument("--out", default=str(REPO / "outputs" / "eval" / "depth_consistency"))
    p.add_argument("--cache", default=None, help="the decode stage's .npy of depth codes")
    p.add_argument("--checkpoint", nargs=2, metavar=("NAME", "PATH"))
    p.add_argument("--repo-id", default="local/iphumi-tape-bowl-v3")
    p.add_argument("--first-episode", type=int, default=196)
    p.add_argument("--last-episode", type=int, default=217)
    p.add_argument("--denoise-steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--half-width-m", type=float, default=0.05)
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    {"decode": decode, "demos": demos, "robot": robot, "fits": fits, "openloop": openloop,
     "openloop_summary": openloop_summary}[a.stage](a)


if __name__ == "__main__":
    main()
