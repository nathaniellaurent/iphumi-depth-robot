"""How smooth are the predicted chunks? Open loop on the recorded frames, compared with the recorded chunks.

    python scripts/09_eval_smoothness.py --checkpoint old outputs/ckpt_v3_none_030000/pretrained_model \
        --checkpoint new outputs/ckpt_rowema_none_030000/pretrained_model --repo-id local/iphumi-tape-bowl-v3 \
        --root data/lerobot/tape-bowl-v3 --episodes 196 ... 217 --denoise-steps 10 32

Anchors, seed and inference are those of 05_eval_open_loop.py (same anchors, same start noise per pass). Per chunk:
  - acceleration: |p[k+1] - 2 p[k] + p[k-1]| in mm (20 Hz rows), and the same for rotation (deg) and width (mm);
  - jerk: the third difference of position, mm;
  - first-step jump: |p[1] - p[0]| in mm against the recording's;
  - chunk-to-chunk disagreement: two anchors 5 frames apart in the same episode, both placed in the world with the
    recorded pose at their anchor; the distance between their predictions for the same future frame, mm. This is
    what the robot feels when it switches from one chunk to the next.
Rows 0..15 are the executed part, 0..31 the whole chunk. The recorded chunks get the same numbers as a reference.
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
from scipy.spatial.transform import Rotation

import lerobot_policy_evo1_depth  # noqa: F401
from iphumi_vla.geometry import pose9_to_mat, relative_chunk


def predict(ckpt: str, a, denoise: int):
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = a.device
    cfg.num_inference_timesteps = denoise
    policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg)
    pre, post = make_pre_post_processors(cfg, pretrained_path=ckpt,
                                         preprocessor_overrides={"device_processor": {"device": a.device}})
    meta = LeRobotDatasetMetadata(a.repo_id, root=a.root)
    ds = LeRobotDataset(a.repo_id, root=a.root, episodes=a.episodes, delta_timestamps=resolve_delta_timestamps(cfg, meta),
                        depth_output_unit="m")
    H = cfg.chunk_size
    depth_K = None  # depth policies: each episode's own recording intrinsics, as 05_eval_open_loop.py passes them
    if getattr(cfg, "depth_mode", "none") != "none":
        side = json.loads((Path(a.root) / "meta" / "iphumi.json").read_text())
        depth_K = torch.tensor([[K[0][0], K[1][1], K[0][2], K[1][2]]
                                for K in (side["K_depth_by_demo"][n] for n in side["demo_by_episode"])])
    anchors = list(EpisodeAwareSampler(ds.meta.episodes["dataset_from_index"], ds.meta.episodes["dataset_to_index"],
                                       episode_indices_to_use=ds.episodes, drop_n_last_frames=H - 1, shuffle=False,
                                       absolute_to_relative_idx=ds.absolute_to_relative_idx))[:: a.anchor_stride]
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, sampler=anchors, num_workers=0)
    torch.manual_seed(a.seed)
    P, T, A0, F, E = [], [], [], [], []
    for i, b in enumerate(loader):
        T.append(relative_chunk(b["action"].numpy()))
        A0.append(b["action"][:, 0].numpy())
        obs = {k: v for k, v in b.items() if k.startswith("observation.") or k == "task"}
        model_in = pre(obs)
        if depth_K is not None:
            model_in["depth_intrinsics"] = depth_K[b["episode_index"].long()]
        with torch.no_grad():
            P.append(post(policy.predict_action_chunk(model_in)).float().cpu().numpy())
        F.append(b["index"].numpy())
        E.append(b["episode_index"].numpy())
        print(f"\r{denoise} steps: batch {i + 1}/{len(loader)}", end="", flush=True)
    print()
    return [np.concatenate(x) for x in (P, T, A0, F, E)], cfg.n_action_steps


def chunk_stats(c: np.ndarray, n_exec: int) -> dict:
    """c: (N, H, 10) relative chunks. Mean per-row smoothness numbers over the executed rows and the whole chunk."""
    M = pose9_to_mat(c[..., :9].reshape(-1, 9)).reshape(*c.shape[:2], 4, 4)
    p = M[..., :3, 3] * 1000.0
    w = c[..., 9] * 1000.0
    R = M[..., :3, :3]
    # angular velocity per row: rotation from row k to row k+1, as a rotation vector in degrees
    dR = np.einsum("nkji,nkjl->nkil", R[:, :-1], R[:, 1:])
    omega = Rotation.from_matrix(dR.reshape(-1, 3, 3)).as_rotvec().reshape(*dR.shape[:2], 3) * 180 / np.pi
    acc = np.linalg.norm(np.diff(p, 2, axis=1), axis=-1)  # (N, H-2), centred on rows 1..H-2
    jerk = np.linalg.norm(np.diff(p, 3, axis=1), axis=-1)
    racc = np.linalg.norm(np.diff(omega, axis=1), axis=-1)
    wacc = np.abs(np.diff(w, 2, axis=1))
    out = {}
    for tag, n in (("exec", n_exec), ("all", c.shape[1])):
        out[f"acc_mm_{tag}"] = acc[:, : n - 2].mean()
        out[f"jerk_mm_{tag}"] = jerk[:, : n - 3].mean()
        out[f"rot_acc_deg_{tag}"] = racc[:, : n - 2].mean()
        out[f"width_acc_mm_{tag}"] = wacc[:, : n - 2].mean()
        out[f"acc_p90_mm_{tag}"] = np.percentile(acc[:, : n - 2].mean(axis=1), 90)
    out["first_step_mm"] = np.linalg.norm(p[:, 1] - p[:, 0], axis=-1).mean()
    out["speed_mm_per_row_exec"] = np.linalg.norm(np.diff(p[:, :n_exec], axis=1), axis=-1).mean()
    return out


def disagreement(c: np.ndarray, a0: np.ndarray, frame: np.ndarray, ep: np.ndarray, gap: int, n_exec: int) -> dict:
    """Distance (mm) between overlapping predictions of anchors `gap` frames apart, in the world frame."""
    H = c.shape[1]
    W = pose9_to_mat(a0[:, :9])  # recorded pose at each anchor
    M = pose9_to_mat(c[..., :9].reshape(-1, 9)).reshape(*c.shape[:2], 4, 4)
    world = np.einsum("nij,nkjl->nkil", W, M)[..., :3, 3] * 1000.0
    width = c[..., 9] * 1000.0
    d_exec, d_all, d_w = [], [], []
    for i in range(len(c) - 1):
        j = i + 1
        if ep[j] != ep[i] or frame[j] - frame[i] != gap:
            continue
        # chunk i row gap+k and chunk j row k are the same future frame
        k = np.arange(H - gap)
        d = np.linalg.norm(world[i, gap + k] - world[j, k], axis=-1)
        d_all.append(d.mean())
        d_exec.append(d[: n_exec].mean())
        d_w.append(np.abs(width[i, gap + k] - width[j, k])[:n_exec].mean())
    return {"chunk_switch_mm_exec": np.mean(d_exec), "chunk_switch_mm_all": np.mean(d_all),
            "chunk_switch_width_mm_exec": np.mean(d_w), "chunk_pairs": len(d_exec)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", action="append", nargs=2, metavar=("NAME", "PATH"), required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--episodes", type=int, nargs="+", default=None)
    p.add_argument("--denoise-steps", type=int, nargs="+", default=[10])
    p.add_argument("--anchor-stride", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/eval/smoothness.csv")
    a = p.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: choose another --out")
    rows = []
    recorded_done = False
    for name, ckpt in a.checkpoint:
        for steps in a.denoise_steps:
            (pred, target, a0, frame, ep), n_exec = predict(ckpt, a, steps)
            if not recorded_done:
                r = {"model": "recording", "denoise_steps": "", "anchors": len(target),
                     **chunk_stats(target, n_exec), **disagreement(target, a0, frame, ep, a.anchor_stride, n_exec)}
                rows.append(r)
                recorded_done = True
            rows.append({"model": name, "denoise_steps": steps, "anchors": len(pred), **chunk_stats(pred, n_exec),
                         **disagreement(pred, a0, frame, ep, a.anchor_stride, n_exec)})
            np.savez_compressed(Path(a.out).with_name(f"{Path(a.out).stem}_{name}_{steps}.npz"),
                                pred=pred.astype(np.float32), frame=frame, episode=ep)
    keys = list(rows[0])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    show = ["acc_mm_exec", "acc_mm_all", "jerk_mm_exec", "rot_acc_deg_exec", "width_acc_mm_exec", "first_step_mm",
            "speed_mm_per_row_exec", "chunk_switch_mm_exec", "chunk_switch_mm_all", "chunk_switch_width_mm_exec"]
    print(f"{'model':12s}{'steps':>6s}" + "".join(f"{k[:18]:>20s}" for k in show))
    for r in rows:
        print(f"{r['model']:12s}{str(r['denoise_steps']):>6s}" + "".join(f"{r[k]:20.3f}" for k in show))
    print(f"anchors {rows[0]['anchors']}, chunk pairs {rows[0]['chunk_pairs']}; saved {a.out}")


if __name__ == "__main__":
    main()
