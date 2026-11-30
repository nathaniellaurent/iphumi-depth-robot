"""Inference check for a dp_iphumi checkpoint: one action chunk from one dataset frame, timed.

Times pre-processing + DDIM sampling + un-scaling (median of --calls calls after warm-up), then checks that the
output is in metres, that row 0 (the current tick) is close to the identity pose, and that turning the chunk
back into absolute poses with T_now @ A_k reproduces the recorded poses for the ground-truth chunk.

Run:
    PYTHONPATH=$PWD/src python scripts/dp_infer_timing.py --checkpoint outputs/dp_step1b_bs64/pretrained_model \
        --root data/lerobot/tape-bowl-v3
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lerobot_policy_dp_iphumi  # noqa: F401,E402
from dp_train import make_dataset, sync  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot_policy_dp_iphumi import DpIphumiPolicy  # noqa: E402

from iphumi_vla.geometry import mat_to_pose9, pose9_to_mat, relative  # noqa: E402

IMAGE_KEY = "observation.images.wrist"


def rot_angle_deg(R: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    p.add_argument("--frame", type=int, default=20000, help="dataset frame used as the observation")
    p.add_argument("--calls", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    a = p.parse_args()

    policy = DpIphumiPolicy.from_pretrained(a.checkpoint).to(a.device).eval()
    cfg = policy.config
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=a.checkpoint, preprocessor_overrides={"device_processor": {"device": a.device}}
    )
    sched = policy.diffusion.noise_scheduler
    print(f"[infer] {type(sched).__name__}, {policy.diffusion.num_inference_steps} denoising steps, "
          f"horizon {cfg.horizon}, returns {cfg.n_action_steps} rows, device {a.device}")

    ds = make_dataset(a.root, cfg)
    item = ds[a.frame]
    assert not item["action_is_pad"].any() and not item[f"{IMAGE_KEY}_is_pad"].any(), "pick a frame mid-episode"
    obs = {IMAGE_KEY: (item[IMAGE_KEY].float() / 255.0)[None], "observation.state": item["observation.state"][None],
           "task": [item["task"]]}

    def one_chunk() -> torch.Tensor:
        policy.reset()
        out = post(policy.predict_action_chunk(pre(dict(obs))))
        sync(a.device)
        return out

    def model_only(batch) -> None:
        policy.reset()
        policy.predict_action_chunk(batch)
        sync(a.device)

    for _ in range(a.warmup):
        one_chunk()
    full, model = [], []
    batch = pre(dict(obs))
    for _ in range(a.calls):
        t0 = time.perf_counter()
        chunk = one_chunk()
        full.append(1000 * (time.perf_counter() - t0))
        t0 = time.perf_counter()
        model_only(batch)
        model.append(1000 * (time.perf_counter() - t0))
    print(f"[infer] TIMING one chunk, median of {a.calls}: {statistics.median(full):.1f} ms end to end "
          f"(scale + DDIM {policy.diffusion.num_inference_steps} steps + unscale), "
          f"{statistics.median(model):.1f} ms sampling only; all end-to-end calls (ms): {[round(x) for x in full]}")

    c = chunk[0].float().cpu().numpy()  # (n_action_steps, 10) relative to the current pose, metres
    print(f"[infer] output shape {tuple(chunk.shape)}; positions {c[:, :3].min():.4f} .. {c[:, :3].max():.4f} m, "
          f"width {c[:, 9].min():.4f} .. {c[:, 9].max():.4f} m")
    R0 = pose9_to_mat(c[0, :9])
    print(f"[infer] row 0 (current tick): position {1000 * np.linalg.norm(c[0, :3]):.1f} mm from the identity, "
          f"rotation {rot_angle_deg(R0[:3, :3]):.2f} deg; raw 6D {np.round(c[0, 3:9], 3)}")

    # ground truth for the same frame, through the same steps
    absolute = item["action"].numpy().astype(np.float64)  # rows t-1 .. t+30, absolute
    anchor = cfg.n_obs_steps - 1
    T = pose9_to_mat(absolute[:, :9])
    gt_rel = mat_to_pose9(relative(T[anchor : anchor + 1], T))[anchor : anchor + cfg.n_action_steps]
    scaled = pre({**obs, "action": item["action"][None]})["action"]
    back = post(scaled)[0, anchor : anchor + cfg.n_action_steps].cpu().numpy()
    print(f"[infer] ground truth through scale -> unscale: max |err| {np.abs(back[:, :9] - gt_rel).max():.2e} "
          f"(metres / 6D units); ground-truth row 0 = identity: {np.allclose(gt_rel[0], [0, 0, 0, 1, 0, 0, 0, 1, 0], atol=1e-6)}")
    T_now = T[anchor]
    rebuilt = T_now @ pose9_to_mat(back[:, :9])
    err_mm = 1000 * np.abs(rebuilt[:, :3, 3] - T[anchor : anchor + cfg.n_action_steps, :3, 3]).max()
    print(f"[infer] absolute poses rebuilt as T_now @ A_k vs recorded poses: max position error {err_mm:.3f} mm")
    pred_err = 1000 * np.linalg.norm(c[:, :3] - gt_rel[:, :3], axis=-1)
    gt_move = 1000 * np.linalg.norm(gt_rel[:, :3], axis=-1)
    print(f"[infer] prediction vs ground truth (this barely-trained checkpoint): position error mean "
          f"{pred_err.mean():.1f} mm, at row 15 {pred_err[-1]:.1f} mm; the recorded motion reaches {gt_move[-1]:.1f} mm")


if __name__ == "__main__":
    main()
