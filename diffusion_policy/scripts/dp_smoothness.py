"""Smoothness of a dp_iphumi checkpoint's chunks, measured exactly as training/scripts/09_eval_smoothness.py
measures Evo-1's (its chunk_stats and disagreement functions, same anchors, same recorded chunks).

    PYTHONPATH=$PWD/src python scripts/dp_smoothness.py --checkpoint outputs/dp_run1/060000/pretrained_model \
        --root data/lerobot/tape-bowl-v3 --out ../training/outputs/eval/smoothness_dp_060000.csv

The diffusion policy predicts 31 steps from the current frame (Evo-1: 32), so "all" is k < 31 here.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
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

from iphumi_vla.geometry import relative_chunk  # noqa: E402

MAIN = Path(__file__).resolve().parents[2] / "training" / "scripts" / "09_eval_smoothness.py"
spec = importlib.util.spec_from_file_location("smooth09", MAIN)
smooth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smooth)
EVO1_CHUNK = 32


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--episodes", type=int, nargs="+", default=list(range(196, 218)))
    p.add_argument("--anchor-stride", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists")

    cfg = DpIphumiConfig.from_pretrained(a.checkpoint)
    cfg.device = a.device
    policy = DpIphumiPolicy.from_pretrained(a.checkpoint, config=cfg).to(a.device).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=a.checkpoint,
                                         preprocessor_overrides={"device_processor": {"device": a.device}})
    n_exec = cfg.n_action_steps
    H = cfg.horizon - cfg.n_obs_steps + 1
    policy.config.n_action_steps = H
    steps = policy.diffusion.num_inference_steps
    dataset = open_dataset(a.root, cfg, a.episodes)
    anchors = list(EpisodeAwareSampler(
        dataset.meta.episodes["dataset_from_index"], dataset.meta.episodes["dataset_to_index"],
        episode_indices_to_use=dataset.episodes, drop_n_last_frames=EVO1_CHUNK - 1, shuffle=False,
        absolute_to_relative_idx=dataset.absolute_to_relative_idx))[:: a.anchor_stride]
    loader = torch.utils.data.DataLoader(dataset, batch_size=a.batch_size, sampler=anchors, num_workers=4)
    all_action, _, all_episode = load_lowdim(Path(a.root))

    torch.manual_seed(a.seed)
    P, T, A0, F, E = [], [], [], [], []
    for i, batch in enumerate(loader):
        gidx = batch["index"].numpy()
        absolute = np.stack([all_action[g: g + EVO1_CHUNK] for g in gidx])
        T.append(relative_chunk(absolute))
        A0.append(absolute[:, 0])
        obs = {k: v for k, v in batch.items() if k.startswith("observation.") and not k.endswith("_is_pad")}
        obs["observation.images.wrist"] = obs["observation.images.wrist"].float() / 255.0
        obs["task"] = batch["task"]
        policy.reset()
        with torch.no_grad():
            P.append(post(policy.predict_action_chunk(pre(obs))).float().cpu().numpy())
        F.append(gidx)
        E.append(batch["episode_index"].numpy())
        print(f"\rbatch {i + 1}/{len(loader)}", end="", flush=True)
    print()
    pred, target, a0, frame, ep = (np.concatenate(x) for x in (P, T, A0, F, E))
    rows = [
        {"model": "recording_k<31", "denoise_steps": "", "anchors": len(target),
         **smooth.chunk_stats(target[:, :H], n_exec), **smooth.disagreement(target[:, :H], a0, frame, ep, a.anchor_stride, n_exec)},
        {"model": "dp_060000", "denoise_steps": steps, "anchors": len(pred),
         **smooth.chunk_stats(pred, n_exec), **smooth.disagreement(pred, a0, frame, ep, a.anchor_stride, n_exec)},
    ]
    np.savez_compressed(Path(a.out).with_suffix(".npz"), pred=pred.astype(np.float32), frame=frame, episode=ep)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
