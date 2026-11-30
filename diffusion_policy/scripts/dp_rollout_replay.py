"""The Diffusion Policy on the observations of the real rollouts, open loop: the DP side of
training/scripts/10_rollout_close_height.py, reading the inputs file that script's "inputs" stage
wrote (one per run: outputs/eval/rollout_close_height/inputs_<run>.npz in the main repo).

The DP sees two observations, t-1 and t (n_obs_steps 2, one 20 Hz tick apart), each an image and a state
[pose9(T_k^-1 T_{k-1}), width_k]. So at a rollout chunk observed at step k0 it needs the joints measured at k0, k0-1
and k0-2 (the inputs file has T_now, T_prev, T_prev2 and the widths at k0 and k0-1) and the frames at k0 and k0-1.
The rollout kept only the frame at k0 (as a JPEG); for k0-1 there are two stand-ins (--prev):
  dup  the k0 frame twice (as LeRobot pads at an episode's first frame)
  mp4  the newest frame of the run's video tagged with step k0-1 or before (the video runs at 15 fps on its own
       thread, so this may be the same picture as at k0, or one up to ~70 ms older)
It predicts rows t-1 .. t+30; the 31 rows from t on are kept, relative to the pose at t, as Evo-1's are.

--check-dataset: the same observation builder fed with recorded training frames, compared with what the dataset
loader (dp_train_full.open_dataset, the training path) gives for those frames, inputs and outputs.

    PYTHONPATH=$PWD/src python scripts/dp_rollout_replay.py --checkpoint outputs/dp_run1/060000/pretrained_model --check-dataset
    PYTHONPATH=$PWD/src python scripts/dp_rollout_replay.py --checkpoint outputs/dp_run1/060000/pretrained_model --prev dup mp4
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lerobot_policy_dp_iphumi  # noqa: F401,E402
from dp_train_full import open_dataset  # noqa: E402
from lerobot.datasets import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot_policy_dp_iphumi import DpIphumiConfig, DpIphumiPolicy  # noqa: E402

from iphumi_vla.geometry import mat_to_pose9, pose9_to_mat, relative  # noqa: E402

MAIN = Path(__file__).resolve().parents[2] / "training"
INPUTS = MAIN / "outputs" / "eval" / "rollout_close_height"
RGB_RUNS = ["170659", "170814", "170934", "171123", "171219"]
TASK = "put the tape in the bowl"


def make_obs(img_prev, img_now, T_prev2, T_prev, T_now, w_prev, w_now, device):
    """One DP observation from two 448 x 448 uint8 RGB frames (HWC, letterboxed) and three TCP poses one tick apart."""
    s_prev = np.concatenate([mat_to_pose9(relative(T_prev, T_prev2)), [w_prev]])
    s_now = np.concatenate([mat_to_pose9(relative(T_now, T_prev)), [w_now]])
    img = torch.from_numpy(np.stack([img_prev, img_now])).permute(0, 3, 1, 2)[None]  # (1, 2, 3, 448, 448) uint8
    return {
        "observation.images.wrist": img.float() / 255.0,
        "observation.state": torch.from_numpy(np.stack([s_prev, s_now]).astype(np.float32))[None],
        "task": [TASK],
    }


def load(a):
    cfg = DpIphumiConfig.from_pretrained(a.checkpoint)
    cfg.device = a.device
    policy = DpIphumiPolicy.from_pretrained(a.checkpoint, config=cfg).to(a.device).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=a.checkpoint,
                                         preprocessor_overrides={"device_processor": {"device": a.device}})
    policy.config.n_action_steps = cfg.horizon - cfg.n_obs_steps + 1  # every predicted row from t on: 31
    return cfg, policy, pre, post


def predict(policy, pre, post, cfg, obs, seed):
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn((1, cfg.horizon, cfg.output_features["action"].shape[0]), generator=g)
    policy.reset()
    with torch.no_grad():
        return post(policy.predict_action_chunk(pre(obs), noise=noise)).float().cpu().numpy()[0]  # (31, 10)


def check_dataset(a, cfg, policy, pre, post) -> None:
    root = str(MAIN / "data" / "lerobot" / "tape-bowl-v3")
    ds = open_dataset(root, cfg, [a.check_episode])
    raw = LeRobotDataset("local/dp", root=root, episodes=[a.check_episode], return_uint8=True)
    raw.meta.info.features.pop(cfg.depth_key, None)
    worst = {"img": 0, "state": 0.0, "width": 0.0, "out": 0.0}
    for t in a.check_frames:
        b = ds[t]
        f = [raw[max(t - j, 0)] for j in (2, 1, 0)]  # frames t-2, t-1, t (clamped at the episode's start)
        T = [pose9_to_mat(x["action"][:9].numpy().astype(np.float64)) for x in f]
        w = [float(x["action"][9]) for x in f]
        hwc = [x["observation.images.wrist"].permute(1, 2, 0).numpy() for x in f]
        mine = make_obs(hwc[1], hwc[2], T[0], T[1], T[2], w[1], w[2], a.device)
        theirs = {"observation.images.wrist": b["observation.images.wrist"][None].float() / 255.0,
                  "observation.state": b["observation.state"][None].float(), "task": [TASK]}
        d_img = int((mine["observation.images.wrist"] * 255).round().sub(theirs["observation.images.wrist"] * 255)
                    .abs().max())
        d_state = (mine["observation.state"] - theirs["observation.state"]).abs()
        out_m, out_t = predict(policy, pre, post, cfg, mine, 0), predict(policy, pre, post, cfg, theirs, 0)
        d_out = float(np.abs(out_m - out_t).max())
        recorded_w = float(b["observation.state"][1, 9])
        print(f"episode {a.check_episode} frame {t}: image max diff {d_img} (0..255), state pose max diff "
              f"{float(d_state[..., :9].max()):.2e}, state width (mine from the action column {w[2] * 1000:.2f} mm, "
              f"dataset {recorded_w * 1000:.2f} mm), output max diff {d_out:.2e}")
        worst["img"] = max(worst["img"], d_img)
        worst["state"] = max(worst["state"], float(d_state[..., :9].max()))
        worst["width"] = max(worst["width"], float(d_state[..., 9].max()))
        worst["out"] = max(worst["out"], d_out)
    print(f"worst over {len(a.check_frames)} frames: {worst}")


def replay(a, cfg, policy, pre, post) -> None:
    for stamp in a.runs:
        f = np.load(INPUTS / f"inputs_{stamp}.npz")
        C = len(f["k0"])
        for prev in a.prev:
            Hp = policy.config.n_action_steps
            P, R, W = (np.zeros((len(a.seeds), C, Hp, 3)), np.zeros((len(a.seeds), C, Hp, 3, 3)),
                       np.zeros((len(a.seeds), C, Hp)))
            t0 = time.time()
            for ci in range(C):
                img_prev = f["img"][ci] if prev == "dup" else f["img_mp4_prev"][ci]
                obs = make_obs(img_prev, f["img"][ci], f["T_prev2"][ci], f["T_prev"][ci], f["T_now"][ci],
                               float(f["width_prev"][ci]), float(f["width_now"][ci]), a.device)
                for si, seed in enumerate(a.seeds):
                    out = predict(policy, pre, post, cfg, obs, seed)
                    T = pose9_to_mat(out[:, :9].astype(np.float64))
                    P[si, ci], R[si, ci], W[si, ci] = T[:, :3, 3], T[:, :3, :3], out[:, 9]
            name = f"pred_dp_{prev}_off_{stamp}.npz"
            np.savez_compressed(INPUTS / name, rel_pos=P, rel_R=R, width=W, seeds=np.array(a.seeds),
                                checkpoint=a.checkpoint, prev=prev)
            print(f"{stamp} DP prev={prev}: {C} chunks x {len(a.seeds)} seeds in {time.time() - t0:.0f} s -> {name}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--runs", nargs="+", default=RGB_RUNS)
    p.add_argument("--prev", nargs="+", default=["dup", "mp4"], choices=["dup", "mp4"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="mps")
    p.add_argument("--check-dataset", action="store_true")
    p.add_argument("--check-episode", type=int, default=200)
    p.add_argument("--check-frames", type=int, nargs="+", default=[0, 1, 2, 57, 140])
    a = p.parse_args()
    cfg, policy, pre, post = load(a)
    if a.check_dataset:
        check_dataset(a, cfg, policy, pre, post)
    else:
        replay(a, cfg, policy, pre, post)


if __name__ == "__main__":
    main()
