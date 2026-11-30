"""Offline checks of scripts/dp_deploy_client.py on the held-out episodes, scored like scripts/dp_eval_open_loop.py.

Every --anchor-stride-th frame t whose recorded 32-step chunk lies inside its episode (the evaluation's anchors).
Each anchor's DDIM start noise is fixed by (seed, anchor), so variants differ only in what is varied.

  inputs     the client's observation (true previous frame) against the dataset loader's: largest difference
  prev       predictions with the true observation at t-1, with t's copied for t-1 ("dup", what the rollout
             gets by default), and with the true state but t's image ("dup_image"), plus a second seed of the true
             one: executed position error against the recording, and each variant's distance from the true one
  steps      the same with --denoise-steps DDIM steps instead of the checkpoint's 16
  leftover   real-time chunking: a chunk observed at t - --replan, then one at t given what that chunk holds for
             ticks t .. (the leftover) and a delay d. With and without inpainting: the jump at the hand-over
             (new row d against the leftover's row d), the step into row d against the old chunk's own step there,
             and the error of the rows played (d .. 15) against the recording. "inp": rows < d inpainted
             (hard), "soft": the client's default, rows up to its execution horizon (16) too, fading out. "tracked": the old chunk moved
             so that its target for tick t is the pose at t, as for an arm that followed it (the rollout's case);
             "raw": as predicted, so it starts off by the old chunk's own error (open loop only).

    PYTHONPATH=$PWD/src python scripts/dp_deploy_check.py --checkpoint outputs/dp_run1/060000/pretrained_model \
        --root data/lerobot/tape-bowl-v3 --out outputs/eval_dp/deploy_check_060000.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dp_compute_stats import load_lowdim  # noqa: E402
from dp_deploy_client import DpPolicyClient  # noqa: E402
from dp_train_full import open_dataset  # noqa: E402
from lerobot.datasets.sampler import EpisodeAwareSampler  # noqa: E402

from iphumi_vla.eval.open_loop import chunk_errors  # noqa: E402
from iphumi_vla.geometry import pose9_to_mat, pose10, relative, relative_chunk  # noqa: E402

EVO1_CHUNK = 32
IMAGE_KEY = "observation.images.wrist"


def anchors_of(dataset) -> list[int]:
    return list(EpisodeAwareSampler(
        dataset.meta.episodes["dataset_from_index"], dataset.meta.episodes["dataset_to_index"],
        episode_indices_to_use=dataset.episodes, drop_n_last_frames=EVO1_CHUNK - 1, shuffle=False,
        absolute_to_relative_idx=dataset.absolute_to_relative_idx))


def start_noise(seed: int, gidx: np.ndarray, shape) -> torch.Tensor:
    return torch.cat([torch.randn((1, *shape), generator=torch.Generator().manual_seed(seed * 1_000_003 + int(g)))
                      for g in gidx])


class Frames:
    """Absolute poses and widths of every dataset frame, with indices clamped at an episode's first frame."""

    def __init__(self, root: Path):
        self.action, self.state, self.episode = load_lowdim(root)
        self.T = pose9_to_mat(self.action[:, :9])

    def back(self, g: int, j: int) -> int:
        while j > 0 and g > 0 and self.episode[g - 1] == self.episode[g]:
            g, j = g - 1, j - 1
        return g


def client_obs(client, batch, frames: Frames, variant: str) -> dict:
    """The client's observation for every sample of a loader batch, concatenated."""
    out = []
    for b, g in enumerate(batch["index"].numpy()):
        img = batch[IMAGE_KEY][b].permute(0, 2, 3, 1).numpy()  # (2, 448, 448, 3) uint8: t-1, t
        g1, g2 = frames.back(g, 1), frames.back(g, 2)
        kw = {}
        if variant in ("true", "dup_image"):
            kw = {"T_prev2": frames.T[g2], "width_prev": frames.action[g1, 9]}
        if variant == "true":
            kw["rgb_prev"] = img[0]
        out.append(client.observation(img[1], frames.T[g], frames.T[g1], frames.action[g, 9], **kw))
    return {IMAGE_KEY: torch.cat([o[IMAGE_KEY] for o in out]),
            "observation.state": torch.cat([o["observation.state"] for o in out]), "task": [client.task] * len(out)}


def loader_obs(batch, task) -> dict:
    return {IMAGE_KEY: batch[IMAGE_KEY].float() / 255.0, "observation.state": batch["observation.state"].float(),
            "task": [task] * len(batch["index"])}


def predict(client, obs, noise, known=None, weights=None) -> np.ndarray:
    with torch.no_grad():
        return client.post(client.sample(client.pre(obs), noise, known, weights)).float().cpu().numpy()  # (B, 31, 10)


def executed_cm(pred, target, k0=0, k1=16) -> np.ndarray:
    return chunk_errors(pred[:, k0:k1], target[:, k0:k1])["pos_cm"].mean(axis=1)


def diff_mm(a, b, k1=16) -> np.ndarray:
    return 1000 * np.linalg.norm(a[:, :k1, :3] - b[:, :k1, :3], axis=-1).mean(axis=1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--episodes", type=int, nargs="+", default=list(range(196, 218)))
    p.add_argument("--anchor-stride", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--denoise-steps", type=int, default=10, help="for the steps check")
    p.add_argument("--replan", type=int, default=8, help="ticks between the old chunk's observation and the new one's")
    p.add_argument("--delays", type=int, nargs="+", default=[2, 4, 6])
    p.add_argument("--checks", nargs="+", default=["inputs", "prev", "steps", "leftover"])
    p.add_argument("--max-batches", type=int, default=0, help="0 = all")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    client = DpPolicyClient(a.checkpoint, "put the tape in the bowl", a.device)
    fewer = DpPolicyClient(a.checkpoint, "put the tape in the bowl", a.device, denoise_steps=a.denoise_steps) \
        if "steps" in a.checks else None
    H, shape = client.horizon, (client.cfg.horizon, client.action_dim)
    root = Path(a.root)
    frames = Frames(root)
    dataset = open_dataset(a.root, client.cfg, a.episodes)
    anchors = anchors_of(dataset)[:: a.anchor_stride]
    loader = torch.utils.data.DataLoader(dataset, batch_size=a.batch_size, sampler=anchors, num_workers=4)
    # leftover: the same anchors, each with the frame --replan ticks earlier in its episode (others are skipped)
    ep_of = {i: int(frames.episode[i]) for i in range(len(frames.episode))}

    res = {k: [] for k in ("gidx", "err_true", "err_true_seed1", "err_dup", "err_dup_image", "err_loader", "d_dup",
                           "d_dup_image", "d_seed", "d_loader", "err_steps", "d_steps")}
    worst = {"image": 0.0, "state": 0.0}
    lo = {(m, d): {k: [] for k in ("jump_free", "jump_inp", "jump_soft", "step_old", "step_free", "step_inp",
                                    "step_soft", "err_free", "err_inp", "err_soft", "err_old", "d_inp_free",
                                    "d_soft_free")} for m in ("tracked", "raw") for d in a.delays}
    t_start = time.time()
    for bi, batch in enumerate(loader):
        if a.max_batches and bi >= a.max_batches:
            break
        gidx = batch["index"].numpy()
        target = relative_chunk(np.stack([frames.action[g : g + EVO1_CHUNK] for g in gidx]))[:, :H]
        noise, noise1 = start_noise(a.seed, gidx, shape), start_noise(a.seed + 1, gidx, shape)
        obs_true = client_obs(client, batch, frames, "true")
        if "inputs" in a.checks:
            ref = loader_obs(batch, client.task)
            worst["image"] = max(worst["image"], float((obs_true[IMAGE_KEY] - ref[IMAGE_KEY]).abs().max()))
            worst["state"] = max(worst["state"], float((obs_true["observation.state"] - ref["observation.state"])
                                                       .abs().max()))
        res["gidx"].append(gidx)
        if "prev" in a.checks or "steps" in a.checks:
            true = predict(client, obs_true, noise)
            res["err_true"].append(executed_cm(true, target))
        if "prev" in a.checks:
            seed1 = predict(client, obs_true, noise1)
            dup = predict(client, client_obs(client, batch, frames, "dup"), noise)
            dup_img = predict(client, client_obs(client, batch, frames, "dup_image"), noise)
            via_loader = predict(client, loader_obs(batch, client.task), noise)
            for k, v in (("err_true_seed1", seed1), ("err_dup", dup), ("err_dup_image", dup_img),
                         ("err_loader", via_loader)):
                res[k].append(executed_cm(v, target))
            for k, v in (("d_dup", dup), ("d_dup_image", dup_img), ("d_seed", seed1), ("d_loader", via_loader)):
                res[k].append(diff_mm(v, true))
        if "steps" in a.checks:
            few = predict(fewer, obs_true, noise)
            res["err_steps"].append(executed_cm(few, target))
            res["d_steps"].append(diff_mm(few, true))
        if "leftover" in a.checks:
            keep = [b for b, g in enumerate(gidx) if g - a.replan >= 0 and ep_of[g - a.replan] == ep_of[g]]
            if keep:
                old_rel_idx = [anchors[bi * a.batch_size + b] - a.replan for b in keep]
                old_batch = torch.utils.data.default_collate([dataset[i] for i in old_rel_idx])
                g_old = old_batch["index"].numpy()
                assert np.array_equal(g_old, gidx[keep] - a.replan)
                obs_old = client_obs(client, old_batch, frames, "true")
                old = predict(client, obs_old, start_noise(a.seed + 2, g_old, shape))  # relative to T at t - replan
                obs_new = {IMAGE_KEY: obs_true[IMAGE_KEY][keep], "observation.state": obs_true["observation.state"][keep],
                           "task": [client.task] * len(keep)}
                tgt, nz = target[keep], noise[keep]
                free = predict(client, obs_new, nz)
                for mode in ("tracked", "raw"):
                    for d in a.delays:
                        r = lo[(mode, d)]
                        left_T, left_w, L_abs = [], [], []
                        for j, b in enumerate(keep):
                            T_old, T_now = frames.T[g_old[j]], frames.T[gidx[b]]
                            P = T_old @ pose9_to_mat(old[j, :, :9].astype(np.float64))  # the old chunk, absolute
                            L = P[a.replan :]  # its targets for ticks t, t+1, ...
                            if mode == "tracked":  # an arm that followed the old chunk: at its target for tick t
                                L = T_now @ np.linalg.inv(L[0]) @ L
                            rel = relative(T_now, L)
                            left_T.append(rel)
                            left_w.append(old[j, a.replan :, 9])
                            L_abs.append((T_now, L))
                        inp = {}
                        for mode_i in ("hard", "soft"):
                            client.inpaint = mode_i
                            rows = [client.leftover_rows(Tn, L, lw, d) for (Tn, L), lw in zip(L_abs, left_w)]
                            inp[mode_i] = predict(client, obs_new, nz, torch.cat([k for k, _ in rows]), rows[0][1])
                        client.inpaint = "soft"
                        Lp = np.stack([x[:, :3, 3] for x in left_T])  # (B, 23, 3) leftover positions, from T_now
                        for name, c in (("free", free), ("inp", inp["hard"]), ("soft", inp["soft"])):
                            r[f"jump_{name}"].append(1000 * np.linalg.norm(c[:, d, :3] - Lp[:, d], axis=-1))
                            # what plays at the hand-over: the old chunk's row d - 1, then this one's row d
                            r[f"step_{name}"].append(1000 * np.linalg.norm(c[:, d, :3] - Lp[:, d - 1], axis=-1))
                            r[f"err_{name}"].append(executed_cm(c, tgt, d, 16))
                        r["step_old"].append(1000 * np.linalg.norm(Lp[:, d] - Lp[:, d - 1], axis=-1))
                        old_rel10 = np.stack([pose10(lt[:16], lw[:16]) for lt, lw in zip(left_T, left_w)])
                        r["err_old"].append(executed_cm(old_rel10, tgt[:, :16], d, 16))
                        r["d_inp_free"].append(diff_mm(inp["hard"][:, d:], free[:, d:], 16 - d))
                        r["d_soft_free"].append(diff_mm(inp["soft"][:, d:], free[:, d:], 16 - d))
        n = sum(len(x) for x in res["gidx"])
        print(f"\rbatch {bi + 1}/{len(loader)} ({n} anchors, {time.time() - t_start:.0f} s)", end="", flush=True)
    print()

    cat = {k: np.concatenate(v) for k, v in res.items() if v}
    summary = {"checkpoint": a.checkpoint, "anchors": int(len(cat["gidx"])), "seed": a.seed,
               "inputs_worst": worst if "inputs" in a.checks else None}
    mean = lambda k: float(cat[k].mean()) if k in cat else None  # noqa: E731
    summary["prev"] = {k: mean(k) for k in ("err_true", "err_true_seed1", "err_dup", "err_dup_image", "err_loader",
                                            "d_dup", "d_dup_image", "d_seed", "d_loader")}
    summary["steps"] = {"denoise_steps": a.denoise_steps, "err": mean("err_steps"), "d_vs_16": mean("d_steps")}
    if "leftover" in a.checks:
        summary["leftover"] = {}
        for (m, d), r in lo.items():
            v = {k: np.concatenate(x) for k, x in r.items() if x}
            summary["leftover"][f"{m}_d{d}"] = {**{k: float(x.mean()) for k, x in v.items()},
                                      **{f"{k}_p95": float(np.percentile(x, 95)) for k, x in v.items()
                                         if k.startswith("jump")}, "n": int(len(v["jump_free"]))}
    print(json.dumps(summary, indent=1))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    np.savez_compressed(out.with_suffix(".npz"), **cat)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
