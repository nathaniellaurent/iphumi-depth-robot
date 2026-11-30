"""Does a slow velocity in the state, by itself, make the policy plan slower motion?

Runs the policy open loop on demonstration frames, as 05_eval_open_loop.py does, once per speed factor s. Before
the preprocessor sees it, the velocity in observation.state is scaled by s: the state's pose9 holds
T_rel = T_t^-1 T_{t-1}, and its translation and its rotation angle (same axis) are multiplied by s. Pictures,
depth, task text and gripper width stay untouched. Every factor sees the same anchors, the same batches and the
same start noise, so the state is the only difference between factors.

Per checkpoint, episode set and factor it measures:
  - distance along the recorded path (path_metrics) at rows 8, 16 and 31, policy against recording;
  - net displacement from row 0 at rows 8 and 16, policy against recording;
  - both again on "fast" anchors, where the recorded hand speed at the anchor (the unscaled state velocity) is
    above --fast-mm-s;
  - gripper timing on anchors whose recording goes from open to half-closed inside the chunk: the row where the
    width first drops below --half-width-m, and how high the hand is at that row above the chunk's lowest point
    (ARKit +y, world frame), for the policy and for the recording.

All factors run inside one pass over the data: each batch is loaded once, the vision-language part is computed
once (it does not see the state), and the random-number state is put back before every factor, so each factor
gets exactly the noise a separate pass seeded with --seed would get.
"""
from __future__ import annotations

import argparse
import csv
import filecmp
import json
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import EpisodeAwareSampler, LeRobotDataset
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from scipy.spatial.transform import Rotation

import lerobot_policy_evo1_depth  # noqa: F401  (registers evo1_depth)
from iphumi_vla.data.stats import load_lowdim
from iphumi_vla.eval.open_loop import chunk_errors, horizon_curve, path_metrics, stay_still
from iphumi_vla.geometry import mat_to_pose9, pos_rotvec_to_mat, pose9_to_mat, relative, relative_chunk

PATH_ROWS = (8, 16, 31)
DISP_ROWS = (8, 16)


def scale_state_speed(state: np.ndarray, s: float) -> np.ndarray:
    """(..., 10) state [pose9 of T_t^-1 T_{t-1}, width] -> same, with that one-step motion scaled by s.

    Translation times s, rotation angle times s about the same axis, width unchanged. s = 1 returns the state
    as it is (no rounding through a matrix); s = 0 gives the identity pose [0,0,0, 1,0,0, 0,1,0].
    """
    state = np.asarray(state)
    if s == 1.0:
        return state.copy()
    T = pose9_to_mat(state[..., :9])
    batch = T.shape[:-2]
    rotvec = Rotation.from_matrix(T[..., :3, :3].reshape(-1, 3, 3)).as_rotvec().reshape(batch + (3,))
    T_new = pos_rotvec_to_mat(s * T[..., :3, 3], s * rotvec)
    return np.concatenate([mat_to_pose9(T_new), state[..., 9:10]], axis=-1).astype(state.dtype)


def state_speed_mm_s(state: np.ndarray, fps: float) -> np.ndarray:
    """Hand speed carried by the state: length of the one-step translation, in mm/s."""
    return 1000.0 * fps * np.linalg.norm(np.asarray(state, dtype=np.float64)[..., :3], axis=-1)


def first_row_below(width: np.ndarray, threshold: float) -> np.ndarray:
    """(N, H) widths -> (N,) first row whose width is below threshold, -1 if none."""
    below = width < threshold
    return np.where(below.any(axis=1), below.argmax(axis=1), -1)


def height_above_lowest_mm(pos_rel: np.ndarray, R_anchor: np.ndarray, row: np.ndarray) -> np.ndarray:
    """Height of the hand at `row` above the chunk's lowest point, in mm, world up = ARKit +y.

    pos_rel (N, H, 3) positions relative to the anchor frame, R_anchor (N, 3, 3) anchor rotation in the world,
    row (N,) row index (-1 gives nan).
    """
    y = np.einsum("nj,nhj->nh", R_anchor[:, 1, :], pos_rel)  # world y offset of each row from the anchor
    out = 1000.0 * (y[np.arange(len(y)), np.maximum(row, 0)] - y.min(axis=1))
    return np.where(row >= 0, out, np.nan)


def rng_states(device: str) -> dict:
    states = {"cpu": torch.random.get_rng_state()}
    if device.startswith("mps"):
        states["mps"] = torch.mps.get_rng_state()
    elif device.startswith("cuda"):
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def set_rng_states(states: dict) -> None:
    torch.random.set_rng_state(states["cpu"])
    if "mps" in states:
        torch.mps.set_rng_state(states["mps"])
    if "cuda" in states:
        torch.cuda.set_rng_state_all(states["cuda"])


def write_curve_csv(path: Path, pred, target, dev, prog_pred, prog_true, fps) -> None:
    """The per-step table 05_eval_open_loop.py writes, same columns and number format."""
    H = pred.shape[1]
    curve, still = horizon_curve(chunk_errors(pred, target)), horizon_curve(chunk_errors(stay_still(target), target))
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "t_s", "pos_cm", "rot_deg", "width_mm", "x_cm", "y_cm", "z_cm", "still_pos_cm", "still_rot_deg",
                    "still_width_mm", "still_x_cm", "still_y_cm", "still_z_cm", "off_path_cm", "along_path_policy_cm",
                    "along_path_recording_cm"])
        for k in range(H):
            w.writerow([k, f"{k / fps:.3f}"] + [f"{v:.4f}" for v in (
                curve["pos_cm"][k], curve["rot_deg"][k], curve["width_mm"][k], *curve["axis_cm"][k],
                still["pos_cm"][k], still["rot_deg"][k], still["width_mm"][k], *still["axis_cm"][k],
                dev[:, k].mean(), prog_pred[:, k].mean(), prog_true[:, k].mean())])


def run_set(policy, pre, post, cfg, root, repo_id, episodes, a, factors, all_action, all_episode):
    """One pass over one episode set, every factor per batch. Returns per-factor predictions and shared data."""
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    # depth in metres, as in training; LeRobot's default is mm, which the depth policy reads as no depth
    dataset = LeRobotDataset(
        repo_id, root=root, episodes=episodes, delta_timestamps=resolve_delta_timestamps(cfg, meta),
        depth_output_unit="m",
    )
    H = cfg.chunk_size

    depth_K = None
    if getattr(cfg, "depth_mode", "none") != "none":
        side = json.loads((Path(root) / "meta" / "iphumi.json").read_text())
        fxfycxcy = lambda K: [K[0][0], K[1][1], K[0][2], K[1][2]]  # noqa: E731
        depth_K = torch.tensor([fxfycxcy(side["K_depth_by_demo"][n]) for n in side["demo_by_episode"]])

    anchors = list(
        EpisodeAwareSampler(
            dataset.meta.episodes["dataset_from_index"],
            dataset.meta.episodes["dataset_to_index"],
            episode_indices_to_use=dataset.episodes,
            drop_n_last_frames=H - 1,
            shuffle=False,
            absolute_to_relative_idx=dataset.absolute_to_relative_idx,
        )
    )[:: a.anchor_stride]
    loader = torch.utils.data.DataLoader(dataset, batch_size=a.batch_size, sampler=anchors, num_workers=0)

    # the vision-language tokens do not depend on the state: compute them once per batch, reuse for every factor
    fused_cache: dict = {}
    original = type(policy)._compute_fused_tokens.__get__(policy)

    def cached_fused_tokens(*args, **kwargs):
        if "v" not in fused_cache:
            fused_cache["v"] = original(*args, **kwargs)
        return fused_cache["v"]

    policy._compute_fused_tokens = cached_fused_tokens

    preds = {s: [] for s in factors}
    targets, abs0, states, frame_idx, ep_idx = [], [], [], [], []
    torch.manual_seed(a.seed)
    t0 = time.time()
    try:
        for i, batch in enumerate(loader):
            assert not batch["action_is_pad"].any(), "anchor selection let a padded chunk through"
            targets.append(relative_chunk(batch["action"].numpy()))
            abs0.append(batch["action"][:, 0].numpy().astype(np.float64))  # anchor pose in the world
            states.append(batch["observation.state"].numpy().astype(np.float64))
            obs = {k: v for k, v in batch.items() if k.startswith("observation.") or k == "task"}
            fused_cache.clear()
            start = rng_states(a.device)
            for s in factors:
                set_rng_states(start)  # every factor draws the same start noise as a pass seeded alone would
                o = dict(obs)
                if s != 1.0:
                    st = obs["observation.state"]
                    o["observation.state"] = torch.from_numpy(scale_state_speed(st.numpy(), s)).to(st.dtype)
                model_in = pre(o)
                if depth_K is not None:
                    model_in["depth_intrinsics"] = depth_K[batch["episode_index"].long()]
                with torch.no_grad():
                    chunk = post(policy.predict_action_chunk(model_in))
                preds[s].append(chunk.float().cpu().numpy())
            frame_idx.append(batch["index"].numpy())
            ep_idx.append(batch["episode_index"].numpy())
            el = time.time() - t0
            print(f"\rbatch {i + 1}/{len(loader)}  {el:.0f} s  ({el / (i + 1):.2f} s/batch)", end="", flush=True)
    finally:
        del policy._compute_fused_tokens  # back to the class method
    print()

    frame_idx = np.concatenate(frame_idx)
    # recorded path from each anchor on (up to 2H frames, as in 05), anchor frame
    paths = []
    for i in frame_idx:
        end = i + 1
        while end < len(all_episode) and end < i + 2 * H and all_episode[end] == all_episode[i]:
            end += 1
        T_path = pose9_to_mat(all_action[i:end, :9])
        paths.append(relative(T_path[0], T_path)[:, :3, 3])
    return {
        "pred": {s: np.concatenate(v) for s, v in preds.items()},
        "target": np.concatenate(targets),
        "abs0": np.concatenate(abs0),
        "state": np.concatenate(states).reshape(len(frame_idx), -1)[:, -10:],
        "frame": frame_idx,
        "episode": np.concatenate(ep_idx),
        "paths": paths,
        "fps": meta.fps,
        "seconds": time.time() - t0,
    }


def measure(pred, target, abs0, paths, H):
    """Per-anchor measures of one factor's predictions."""
    n = len(pred)
    pos_pred = pose9_to_mat(pred[..., :9])[..., :3, 3]
    pos_rec = pose9_to_mat(target[..., :9])[..., :3, 3]
    dev, prog_pred, prog_true = (np.zeros((n, H)) for _ in range(3))
    for j in range(n):
        dev[j], prog_pred[j] = path_metrics(pos_pred[j], paths[j])
        prog_true[j] = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(paths[j][:H], axis=0), axis=-1))]) * 100.0
    R_anchor = pose9_to_mat(abs0[:, :9])[:, :3, :3]
    return {
        "dev": dev, "prog_pred": prog_pred, "prog_true": prog_true,
        "along_pred_mm": 10.0 * prog_pred, "along_rec_mm": 10.0 * prog_true,
        "disp_pred_mm": 1000.0 * np.linalg.norm(pos_pred - pos_pred[:, :1], axis=-1),
        "disp_rec_mm": 1000.0 * np.linalg.norm(pos_rec - pos_rec[:, :1], axis=-1),
        "pos_pred": pos_pred, "pos_rec": pos_rec, "R_anchor": R_anchor,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", action="append", nargs=2, metavar=("NAME", "PATH"), required=True,
                   help="name and .../pretrained_model; repeat for several checkpoints")
    p.add_argument("--set", action="append", nargs="+", metavar="NAME_THEN_EPISODES", required=True,
                   help="a set name followed by its episode indices; repeat for several sets")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--factors", type=float, nargs="+", default=[1.0, 0.7, 0.4, 0.2, 0.0])
    p.add_argument("--denoise-steps", type=int, default=10, help="flow-matching steps per chunk (the rollout uses 10)")
    p.add_argument("--anchor-stride", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fast-mm-s", type=float, default=150.0, help="'fast' anchors: recorded speed above this")
    p.add_argument("--open-width-m", type=float, default=0.08, help="recorded width at row 0 counted as open")
    p.add_argument("--half-width-m", type=float, default=0.05, help="half-open width (full opening is about 0.10 m)")
    p.add_argument("--summary-out", default="outputs/eval/state_speed_summary.csv")
    p.add_argument("--control-csv", default=None,
                   help="a 05_eval_open_loop.py per-step CSV that the s = 1.0 pass should reproduce byte for byte")
    a = p.parse_args()

    summary_out = Path(a.summary_out)
    sets = [(s[0], [int(e) for e in s[1:]]) for s in a.set]
    anchor_files = {(c, sname): summary_out.with_name(f"{summary_out.stem}_anchors_{c}_{sname}.csv")
                    for c, _ in a.checkpoint for sname, _ in sets}
    for f in [summary_out, *anchor_files.values()]:
        if f.exists():
            raise SystemExit(f"{f} exists; pick another --summary-out (this script never overwrites).")
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    all_action, all_episode = load_lowdim(Path(a.root))

    summary_rows, t_start = [], time.time()
    for cname, ckpt in a.checkpoint:
        cfg = PreTrainedConfig.from_pretrained(ckpt)
        cfg.device = a.device
        print(f"\n== {cname}: checkpoint config num_inference_timesteps = {cfg.num_inference_timesteps}, "
              f"running with {a.denoise_steps}")
        cfg.num_inference_timesteps = a.denoise_steps
        policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg)
        pre, post = make_pre_post_processors(
            cfg, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": a.device}}
        )
        H = cfg.chunk_size
        for sname, episodes in sets:
            print(f"-- {cname} / {sname}: episodes {episodes}")
            r = run_set(policy, pre, post, cfg, a.root, a.repo_id, episodes, a, a.factors, all_action, all_episode)
            print(f"   {len(r['frame'])} anchors, {r['seconds']:.0f} s")
            speed = state_speed_mm_s(r["state"], r["fps"])
            fast = speed > a.fast_mm_s
            w_rec = r["target"][..., 9]
            rec_row = first_row_below(w_rec, a.half_width_m)
            closing = (w_rec[:, 0] > a.open_width_m) & (rec_row > 0)

            if a.control_csv is not None and 1.0 in r["pred"]:
                m1 = measure(r["pred"][1.0], r["target"], r["abs0"], r["paths"], H)
                mine = summary_out.with_name(f"{summary_out.stem}_control_{cname}_{sname}.csv")
                write_curve_csv(mine, r["pred"][1.0], r["target"], m1["dev"], m1["prog_pred"], m1["prog_true"], r["fps"])
                same = filecmp.cmp(mine, a.control_csv, shallow=False)
                print(f"   control: s = 1.0 per-step CSV {mine} {'IS' if same else 'is NOT'} byte-identical to {a.control_csv}")

            with anchor_files[(cname, sname)].open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["checkpoint", "set", "factor", "episode", "frame", "state_speed_mm_s", "fast", "closing"]
                           + [f"along{k}_{who}_mm" for k in PATH_ROWS for who in ("policy", "rec")]
                           + [f"disp{k}_{who}_mm" for k in DISP_ROWS for who in ("policy", "rec")]
                           + ["close_row_policy", "close_row_rec", "height_policy_mm", "height_rec_mm"])
                for s in a.factors:
                    m = measure(r["pred"][s], r["target"], r["abs0"], r["paths"], H)
                    pred_row = first_row_below(r["pred"][s][..., 9], a.half_width_m)
                    h_pred = height_above_lowest_mm(m["pos_pred"], m["R_anchor"], pred_row)
                    h_rec = height_above_lowest_mm(m["pos_rec"], m["R_anchor"], rec_row)
                    for j in range(len(r["frame"])):
                        w.writerow([cname, sname, s, int(r["episode"][j]), int(r["frame"][j]), f"{speed[j]:.1f}",
                                    int(fast[j]), int(closing[j])]
                                   + [f"{m[key][j, k]:.2f}" for k in PATH_ROWS for key in ("along_pred_mm", "along_rec_mm")]
                                   + [f"{m[key][j, k]:.2f}" for k in DISP_ROWS for key in ("disp_pred_mm", "disp_rec_mm")]
                                   + [int(pred_row[j]), int(rec_row[j]), f"{h_pred[j]:.2f}", f"{h_rec[j]:.2f}"])

                    row = {"checkpoint": cname, "set": sname, "factor": s, "denoise_steps": a.denoise_steps,
                           "n_anchors": len(r["frame"]),
                           "state_speed_mm_s": float(state_speed_mm_s(scale_state_speed(r["state"], s), r["fps"]).mean())}
                    for tag, sel in (("", np.ones(len(fast), bool)), ("fast_", fast)):
                        if tag:
                            row["n_fast"] = int(sel.sum())
                            row["fast_state_speed_mm_s"] = float(
                                state_speed_mm_s(scale_state_speed(r["state"][sel], s), r["fps"]).mean()) if sel.any() else np.nan
                        for k in PATH_ROWS:
                            row[f"{tag}along{k}_policy_mm"] = m["along_pred_mm"][sel, k].mean() if sel.any() else np.nan
                            row[f"{tag}along{k}_rec_mm"] = m["along_rec_mm"][sel, k].mean() if sel.any() else np.nan
                        for k in DISP_ROWS:
                            row[f"{tag}disp{k}_policy_mm"] = m["disp_pred_mm"][sel, k].mean() if sel.any() else np.nan
                            row[f"{tag}disp{k}_rec_mm"] = m["disp_rec_mm"][sel, k].mean() if sel.any() else np.nan
                    both = closing & (pred_row >= 0)
                    row["n_closing"] = int(closing.sum())
                    row["n_closing_policy_closes"] = int(both.sum())
                    row["close_row_rec_all"] = rec_row[closing].mean() if closing.any() else np.nan
                    row["close_row_policy"] = pred_row[both].mean() if both.any() else np.nan
                    row["close_row_rec"] = rec_row[both].mean() if both.any() else np.nan
                    row["close_row_shift_median"] = float(np.median(pred_row[both] - rec_row[both])) if both.any() else np.nan
                    row["height_policy_mm"] = np.nanmean(h_pred[both]) if both.any() else np.nan
                    row["height_policy_mm_median"] = float(np.median(h_pred[both])) if both.any() else np.nan
                    row["height_rec_mm"] = np.nanmean(h_rec[closing]) if closing.any() else np.nan
                    row["height_rec_mm_median"] = float(np.median(h_rec[closing])) if closing.any() else np.nan
                    summary_rows.append(row)
            print(f"   per-anchor table saved to {anchor_files[(cname, sname)]}")
        del policy

    keys = list(summary_rows[0].keys())
    with summary_out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for row in summary_rows:
            w.writerow([f"{v:.3f}" if isinstance(v, (float, np.floating)) else v for v in (row[k] for k in keys)])

    print(f"\nall anchors: along-path and net displacement in mm, policy / recording; "
          f"fast = recorded speed > {a.fast_mm_s:g} mm/s; close = recording goes from open to below "
          f"{a.half_width_m * 1000:g} mm inside the chunk")
    head = (f"{'ckpt':>10s}{'set':>9s}{'s':>5s}{'n':>5s}{'v_state':>8s}{'along8':>13s}{'along16':>13s}{'along31':>13s}"
            f"{'disp8':>13s}{'disp16':>13s}{'n_fast':>7s}{'f_along16':>13s}{'f_disp8':>13s}{'f_disp16':>13s}"
            f"{'n_cl':>6s}{'n_pcl':>6s}{'row_pol':>8s}{'row_rec':>8s}{'h_pol':>7s}{'h_rec':>7s}")
    print(head)
    for r in summary_rows:
        pr = lambda key: f"{r[key + '_policy_mm']:6.1f}/{r[key + '_rec_mm']:6.1f}"  # noqa: E731
        print(f"{r['checkpoint']:>10s}{r['set']:>9s}{r['factor']:5.1f}{r['n_anchors']:5d}{r['state_speed_mm_s']:8.0f}"
              f"{pr('along8'):>13s}{pr('along16'):>13s}{pr('along31'):>13s}{pr('disp8'):>13s}{pr('disp16'):>13s}"
              f"{r['n_fast']:7d}{pr('fast_along16'):>13s}{pr('fast_disp8'):>13s}{pr('fast_disp16'):>13s}"
              f"{r['n_closing']:6d}{r['n_closing_policy_closes']:6d}{r['close_row_policy']:8.1f}{r['close_row_rec']:8.1f}"
              f"{r['height_policy_mm']:7.1f}{r['height_rec_mm']:7.1f}")
    print(f"\nsummary saved to {summary_out}; total {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
