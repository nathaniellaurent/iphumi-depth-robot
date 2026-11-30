"""Open-loop evaluation of a dp_iphumi checkpoint, scored exactly like scripts/05_eval_open_loop.py scores Evo-1.

Same anchors as the Evo-1 evaluation: every --anchor-stride-th frame of the chosen episodes whose 32-step recorded
chunk t .. t+31 lies inside the episode (drop the last 31 frames of each episode). The policy sees the recorded
frames t-1 and t (n_obs_steps 2; at an episode's first frame, frame t stands in for t-1, as LeRobot pads it).

The diffusion policy predicts rows t-1 .. t+30, so from the current frame t it predicts 31 steps (k = 0 .. 30), one
fewer than Evo-1's 32. "Whole chunk" and "last step" are therefore over k < 31 and k = 30 here; the executed steps
(k < 16) are the same. scripts/dp_compare_evals.py recomputes the Evo-1 numbers over k < 31 too.

The metric functions are iphumi_vla.eval.open_loop's, the same ones 05_eval_open_loop.py uses.

Run:
    PYTHONPATH=$PWD/src python scripts/dp_eval_open_loop.py --checkpoint <.../pretrained_model> \
        --root data/lerobot/tape-bowl-v3 --out outputs/eval_dp/<name>.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lerobot_policy_dp_iphumi  # noqa: F401,E402
from dp_compute_stats import load_lowdim  # noqa: E402
from dp_train_full import open_dataset  # noqa: E402
from lerobot.datasets.sampler import EpisodeAwareSampler  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot_policy_dp_iphumi import DpIphumiConfig, DpIphumiPolicy  # noqa: E402

from iphumi_vla.eval.open_loop import chunk_errors, horizon_curve, path_metrics, stay_still, summarize  # noqa: E402
from iphumi_vla.geometry import pose9_to_mat, relative, relative_chunk  # noqa: E402

EVO1_CHUNK = 32  # anchors and recorded paths are chosen as in the Evo-1 evaluation (chunk_size 32)
FPS = 20


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--episodes", type=int, nargs="+", default=list(range(196, 218)))
    p.add_argument("--anchor-stride", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    p.add_argument("--seed", type=int, default=0, help="fixes the DDIM start noise")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    cfg = DpIphumiConfig.from_pretrained(a.checkpoint)
    cfg.device = a.device
    policy = DpIphumiPolicy.from_pretrained(a.checkpoint, config=cfg).to(a.device).eval()
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=a.checkpoint, preprocessor_overrides={"device_processor": {"device": a.device}}
    )
    n_exec = cfg.n_action_steps  # 16: what the robot executes per chunk
    H = cfg.horizon - cfg.n_obs_steps + 1  # 31 predicted steps from the current frame on
    policy.config.n_action_steps = H  # return every predicted future step, not only the executed ones
    print(f"[eval] {type(policy.diffusion.noise_scheduler).__name__}, {policy.diffusion.num_inference_steps} steps; "
          f"scoring {H} steps from the current frame, executed = first {n_exec}")

    dataset = open_dataset(a.root, cfg, a.episodes)
    anchors = list(EpisodeAwareSampler(
        dataset.meta.episodes["dataset_from_index"], dataset.meta.episodes["dataset_to_index"],
        episode_indices_to_use=dataset.episodes, drop_n_last_frames=EVO1_CHUNK - 1, shuffle=False,
        absolute_to_relative_idx=dataset.absolute_to_relative_idx,
    ))[:: a.anchor_stride]
    loader = torch.utils.data.DataLoader(dataset, batch_size=a.batch_size, sampler=anchors, num_workers=4)
    all_action, _, all_episode = load_lowdim(Path(a.root))  # absolute pose10 of every frame, frame order

    torch.manual_seed(a.seed)
    preds, targets, frame_idx, ep_idx, padded_first = [], [], [], [], 0
    for i, batch in enumerate(loader):
        gidx = batch["index"].numpy()
        absolute = np.stack([all_action[g : g + EVO1_CHUNK] for g in gidx])  # recorded t .. t+31
        assert (all_episode[gidx + EVO1_CHUNK - 1] == all_episode[gidx]).all(), "a recorded chunk leaves its episode"
        # the dataset's action window (t-1 .. t+30) must be the same recording
        assert np.allclose(batch["action"][:, 1:].numpy(), absolute[:, : EVO1_CHUNK - 1], atol=1e-6)
        targets.append(relative_chunk(absolute))  # (B, 32, 10), same function as the Evo-1 evaluation
        padded_first += int(batch["observation.images.wrist_is_pad"][:, 0].sum())
        obs = {k: v for k, v in batch.items() if k.startswith("observation.") and not k.endswith("_is_pad")}
        obs["observation.images.wrist"] = obs["observation.images.wrist"].float() / 255.0
        obs["task"] = batch["task"]
        policy.reset()
        with torch.no_grad():
            chunk = post(policy.predict_action_chunk(pre(obs)))  # (B, 31, 10), metres, relative to frame t
        preds.append(chunk.float().cpu().numpy())
        frame_idx.append(gidx)
        ep_idx.append(batch["episode_index"].numpy())
        print(f"\rbatch {i + 1}/{len(loader)}", end="", flush=True)
    print()
    pred, target = np.concatenate(preds), np.concatenate(targets)[:, :H]
    frame_idx, ep_idx = np.concatenate(frame_idx), np.concatenate(ep_idx)

    err = chunk_errors(pred, target)
    err_still = chunk_errors(stay_still(target), target)
    curve, still = horizon_curve(err), horizon_curve(err_still)

    dev, prog_pred, prog_true = (np.zeros((len(pred), H)) for _ in range(3))
    for n, i in enumerate(frame_idx):
        end = i + 1
        while end < len(all_episode) and end < i + 2 * EVO1_CHUNK and all_episode[end] == all_episode[i]:
            end += 1
        T_path = pose9_to_mat(all_action[i:end, :9])
        path = relative(T_path[0], T_path)[:, :3, 3]
        dev[n], prog_pred[n] = path_metrics(pose9_to_mat(pred[n, :, :9])[:, :3, 3], path)
        prog_true[n] = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path[:H], axis=0), axis=-1))]) * 100.0
    rows_p, rows_s = summarize(curve, n_exec), summarize(still, n_exec)

    print(f"\n{len(pred)} anchors ({padded_first} at an episode's first frame, where frame t also stands in for t-1), "
          f"episodes {a.episodes[0]}..{a.episodes[-1]}, {H} predicted steps at {FPS} Hz = {H / FPS:.2f} s")
    print(f"{'':28s}{'pos cm':>9s}{'rot deg':>9s}{'width mm':>10s}")
    for label, key in ((f"executed (k < {n_exec})", "executed"), (f"whole chunk (k < {H})", "all"),
                       (f"last step (k = {H - 1})", "last")):
        for who, rows in (("policy", rows_p), ("still", rows_s)):
            print(f"{who:7s}{label:21s}{rows['pos_cm'][key]:9.2f}{rows['rot_deg'][key]:9.2f}{rows['width_mm'][key]:10.2f}")
    for who, c in (("policy", curve), ("still ", still)):
        ax = c["axis_cm"][:n_exec].mean(axis=0)
        print(f"{who} position error by gripper-frame axis, executed steps: x {ax[0]:.2f}  y {ax[1]:.2f}  z {ax[2]:.2f} cm")

    k = n_exec - 1
    print("\ntiming-free (policy against the recorded path, ignoring when the recording gets there)")
    print(f"  off-path distance, cm:  executed {dev[:, :n_exec].mean():.2f}   whole chunk {dev.mean():.2f}   last step {dev[:, -1].mean():.2f}")
    print(f"  distance along the path after {(k + 1) / FPS:.1f} s, cm:  policy {prog_pred[:, k].mean():.2f}   recording {prog_true[:, k].mean():.2f}"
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
            w.writerow([k, f"{k / FPS:.3f}"] + [f"{v:.4f}" for v in (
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
