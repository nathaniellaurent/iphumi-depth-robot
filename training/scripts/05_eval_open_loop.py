"""Open-loop evaluation: predicted action chunks against the recorded ones, on episodes of your choice.

For each anchor frame t the policy sees the recorded observation and predicts H steps; the prediction is compared
with the recorded chunk in the gripper frame at t. Nothing is executed. See iphumi_vla/eval/open_loop.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import EpisodeAwareSampler, LeRobotDataset
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

import lerobot_policy_evo1_depth  # noqa: F401  (registers evo1_depth)
from iphumi_vla.data.stats import load_lowdim
from iphumi_vla.eval.open_loop import chunk_errors, horizon_curve, path_metrics, stay_still, summarize
from iphumi_vla.geometry import pose9_to_mat, relative, relative_chunk


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help=".../checkpoints/<step or last>/pretrained_model")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--episodes", type=int, nargs="+", default=None, help="held-out episode indices (default: all)")
    p.add_argument("--anchor-stride", type=int, default=5, help="evaluate every n-th valid frame")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default=default_device())
    p.add_argument("--seed", type=int, default=0, help="fixes the flow-matching start noise")
    p.add_argument("--out", default="outputs/eval/open_loop.csv")
    a = p.parse_args()

    # policy + the processors saved with it (normalization stats, relative-action step)
    cfg = PreTrainedConfig.from_pretrained(a.checkpoint)
    cfg.device = a.device
    policy = get_policy_class(cfg.type).from_pretrained(a.checkpoint, config=cfg)
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=a.checkpoint, preprocessor_overrides={"device_processor": {"device": a.device}}
    )

    # dataset: same delta_timestamps as training, so "action" is the (H, 10) absolute chunk starting at t
    meta = LeRobotDatasetMetadata(a.repo_id, root=a.root)
    # depth in metres, as in training (04_train.sh: --dataset.depth_output_unit=m); LeRobot's default is mm
    dataset = LeRobotDataset(
        a.repo_id, root=a.root, episodes=a.episodes, delta_timestamps=resolve_delta_timestamps(cfg, meta),
        depth_output_unit="m",
    )
    H = cfg.chunk_size

    # depth policies: fx, fy, cx, cy of the recording each episode came from, as the deploy client passes them
    depth_K = None
    if getattr(cfg, "depth_mode", "none") != "none":
        side = json.loads((Path(a.root) / "meta" / "iphumi.json").read_text())
        if "demo_by_episode" not in side:
            raise SystemExit(f"{a.root}/meta/iphumi.json has no demo_by_episode: run 02_convert.py --sidecar-only first.")
        fxfycxcy = lambda K: [K[0][0], K[1][1], K[0][2], K[1][2]]  # noqa: E731
        depth_K = torch.tensor([fxfycxcy(side["K_depth_by_demo"][n]) for n in side["demo_by_episode"]])

    # anchors whose whole chunk lies inside one episode (drop the last H-1 frames of each), then every n-th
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
    if not anchors:
        raise SystemExit(f"No episode has {H} frames or more.")
    loader = torch.utils.data.DataLoader(dataset, batch_size=a.batch_size, sampler=anchors, num_workers=0)

    torch.manual_seed(a.seed)
    preds, targets, frame_idx, ep_idx = [], [], [], []
    for i, batch in enumerate(loader):
        assert not batch["action_is_pad"].any(), "anchor selection let a padded chunk through"
        targets.append(relative_chunk(batch["action"].numpy()))  # (B, H, 10), same function as training
        obs = {k: v for k, v in batch.items() if k.startswith("observation.") or k == "task"}
        model_in = pre(obs)
        if depth_K is not None:
            model_in["depth_intrinsics"] = depth_K[batch["episode_index"].long()]
        with torch.no_grad():
            chunk = post(policy.predict_action_chunk(model_in))  # (B, H, 10), metres, relative to frame t
        preds.append(chunk.float().cpu().numpy())
        frame_idx.append(batch["index"].numpy())  # global frame number of each anchor
        ep_idx.append(batch["episode_index"].numpy())
        print(f"\rbatch {i + 1}/{len(loader)}", end="", flush=True)
    print()
    pred, target = np.concatenate(preds), np.concatenate(targets)
    frame_idx, ep_idx = np.concatenate(frame_idx), np.concatenate(ep_idx)

    err = chunk_errors(pred, target)
    err_still = chunk_errors(stay_still(target), target)
    curve, still = horizon_curve(err), horizon_curve(err_still)

    # Timing-free check: compare each predicted chunk with the recorded PATH (the next 2H frames, so a prediction
    # that runs up to twice as fast still has a path to land on), not with the recorded pose at the same instant.
    all_action, all_episode = load_lowdim(Path(a.root))  # absolute pose10 of every frame, in frame order
    dev, prog_pred, prog_true = (np.zeros((len(pred), H)) for _ in range(3))
    for n, i in enumerate(frame_idx):
        end = i + 1
        while end < len(all_episode) and end < i + 2 * H and all_episode[end] == all_episode[i]:
            end += 1
        T_path = pose9_to_mat(all_action[i:end, :9])
        path = relative(T_path[0], T_path)[:, :3, 3]  # recorded positions from the anchor on, anchor frame
        dev[n], prog_pred[n] = path_metrics(pose9_to_mat(pred[n, :, :9])[:, :3, 3], path)
        prog_true[n] = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path[:H], axis=0), axis=-1))]) * 100.0
    n_exec = cfg.n_action_steps
    rows_p, rows_s = summarize(curve, n_exec), summarize(still, n_exec)

    episodes = "all" if a.episodes is None else a.episodes
    print(f"\n{len(pred)} anchors, episodes {episodes}, chunk {H} steps at {meta.fps} Hz = {H / meta.fps:.1f} s")
    print(f"{'':28s}{'pos cm':>9s}{'rot deg':>9s}{'width mm':>10s}")
    for label, key in ((f"executed (k < {n_exec})", "executed"), (f"whole chunk (k < {H})", "all"), (f"last step (k = {H - 1})", "last")):
        for who, rows in (("policy", rows_p), ("still", rows_s)):
            print(f"{who:7s}{label:21s}{rows['pos_cm'][key]:9.2f}{rows['rot_deg'][key]:9.2f}{rows['width_mm'][key]:10.2f}")
    for who, c in (("policy", curve), ("still ", still)):
        ax = c["axis_cm"][:n_exec].mean(axis=0)
        print(f"{who} position error by gripper-frame axis, executed steps: x {ax[0]:.2f}  y {ax[1]:.2f}  z {ax[2]:.2f} cm")

    k = n_exec - 1
    print("\ntiming-free (policy against the recorded path, ignoring when the recording gets there)")
    print(f"  off-path distance, cm:  executed {dev[:, :n_exec].mean():.2f}   whole chunk {dev.mean():.2f}   last step {dev[:, -1].mean():.2f}")
    print(f"  distance along the path after {(k + 1) / meta.fps:.1f} s, cm:  policy {prog_pred[:, k].mean():.2f}   recording {prog_true[:, k].mean():.2f}"
          f"   (ratio {prog_pred[:, k].mean() / max(prog_true[:, k].mean(), 1e-9):.2f}; above 1 = policy moves faster)")

    print(f"\nper episode, executed steps (k < {n_exec})")
    print(f"{'episode':>8s}{'anchors':>9s}{'pos cm':>8s}{'still cm':>10s}{'off-path cm':>13s}{'z cm':>7s}{'pace':>7s}")
    ep_rows = []
    for e in np.unique(ep_idx):
        m = ep_idx == e
        row = (int(e), int(m.sum()), err["pos_cm"][m, :n_exec].mean(), err_still["pos_cm"][m, :n_exec].mean(),
               dev[m, :n_exec].mean(), err["axis_cm"][m, :n_exec, 2].mean(),
               prog_pred[m, k].mean() / max(prog_true[m, k].mean(), 1e-9))
        ep_rows.append(row)
        print(f"{row[0]:8d}{row[1]:9d}{row[2]:8.2f}{row[3]:10.2f}{row[4]:13.2f}{row[5]:7.2f}{row[6]:7.2f}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "t_s", "pos_cm", "rot_deg", "width_mm", "x_cm", "y_cm", "z_cm", "still_pos_cm", "still_rot_deg",
                    "still_width_mm", "still_x_cm", "still_y_cm", "still_z_cm", "off_path_cm", "along_path_policy_cm",
                    "along_path_recording_cm"])
        for k in range(H):
            w.writerow([k, f"{k / meta.fps:.3f}"] + [f"{v:.4f}" for v in (
                curve["pos_cm"][k], curve["rot_deg"][k], curve["width_mm"][k], *curve["axis_cm"][k],
                still["pos_cm"][k], still["rot_deg"][k], still["width_mm"][k], *still["axis_cm"][k],
                dev[:, k].mean(), prog_pred[:, k].mean(), prog_true[:, k].mean())])
    ep_out = out.with_name(out.stem + "_episodes.csv")
    with ep_out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "anchors", "pos_cm", "still_pos_cm", "off_path_cm", "z_cm", "pace_ratio"])
        w.writerows([[r[0], r[1]] + [f"{v:.4f}" for v in r[2:]] for r in ep_rows])
    print(f"\nper-step curve saved to {out}, per-episode table to {ep_out}")


if __name__ == "__main__":
    main()