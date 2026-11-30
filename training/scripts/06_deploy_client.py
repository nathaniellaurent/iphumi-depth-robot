"""Stage 11: the policy side of a real-robot rollout, with real-time chunking (RTC).

Division of work
  controller (teammate)  reads the camera and the robot's TCP pose, runs the 20 Hz control loop, keeps a queue of
                         ABSOLUTE target poses, and calls PolicyClient.infer() from a background thread.
  PolicyClient (here)    everything the policy needs: image letterbox, the state vector, relative <-> absolute
                         poses, action normalization, and the RTC arguments.

A depth policy (depth_mode "pointmap") also needs, every call, the ARKit sceneDepth frame taken with the RGB frame
(metres, at the resolution the dataset was built with, 192 x 256) and that frame's intrinsics fx, fy, cx, cy at the
same resolution: ARKit's main-camera intrinsics scaled by depth width / main width (autofocus changes them).

The controller never sees relative actions. It passes absolute 4x4 poses (base <- TCP, metres) in and gets absolute
4x4 target poses back. Two things on its side must match the training data:
  - the TCP frame: same origin and axes as the dataset's TCP (configs/gripper_calibration.yaml, 00_calibrate_tcp.py);
  - the gripper width: metres of opening from fully closed.

Time convention (dt = 1 / fps = 0.05 s). The observation is taken at control tick t0. Then
  returned poses[k], widths[k]   are the targets for tick t0 + k           (k = 0 is "where the gripper is now")
  leftover_poses[i]              is what the queue holds for tick t0 + i   (ALL unexecuted targets, from t0 on)
  inference_delay d              = ceil(expected inference time / dt)
When infer() returns after d_actual ticks, drop poses[:d_actual] and replace the queue with poses[d_actual:].

Offline check (no robot): replays a recorded episode with a simulated inference delay and reports how far the
new chunk is from the old one at the hand-over tick, with and without RTC:
    python scripts/06_deploy_client.py --checkpoint <.../pretrained_model> --repo-id <id> --root <dataset> --episode 105
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

import lerobot_policy_evo1_depth  # noqa: F401  (registers evo1_depth)
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor import NormalizerProcessorStep, TransitionKey, create_transition

from iphumi_vla.geometry import mat_to_pose9, pose9_to_mat, pose10, relative
from iphumi_vla.steps import PerRowActionScaleStep


def letterbox(rgb: np.ndarray, size: int) -> torch.Tensor:
    """(H, W, 3) uint8 RGB -> (3, size, size) float in [0, 1]: pad to a centred square with black, then resize.

    Same layout as the dataset frames (a 4:3 frame fills rows 56..391 of 448). A frame that is already
    size x size passes through unchanged.
    """
    h, w = rgb.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), dtype=np.uint8)
    top, left = (s - h) // 2, (s - w) // 2
    canvas[top : top + h, left : left + w] = rgb
    if s != size:
        canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(canvas).permute(2, 0, 1).float() / 255.0


class PolicyClient:
    def __init__(
        self,
        checkpoint: str,
        task: str,
        device: str = "mps",
        fps: int = 20,
        denoise_steps: int = 10,  # flow-matching steps per chunk (training used 32); fewer = faster
        execution_horizon: int = 16,  # RTC: the old chunk guides the new one up to this index
        rtc: bool = True,
    ):
        cfg = PreTrainedConfig.from_pretrained(checkpoint)
        cfg.device = device
        cfg.num_inference_timesteps = denoise_steps
        self.policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg)
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=checkpoint, preprocessor_overrides={"device_processor": {"device": device}}
        )
        self.rtc = rtc
        if rtc:
            self.policy.config.rtc_config = RTCConfig(execution_horizon=execution_horizon)
            self.policy.init_rtc_processor()
        self.policy.eval()
        # the steps that scale actions into model space, in pipeline order; the RTC leftover goes through the same.
        # Per-row scaling (action_scaling "per_row_q01_q99") is absent from older checkpoints; with it, the
        # normalizer leaves actions unchanged.
        self.per_row_scale = next((s for s in self.pre.steps if isinstance(s, PerRowActionScaleStep)), None)
        self.normalizer = next(s for s in self.pre.steps if isinstance(s, NormalizerProcessorStep))
        self.task, self.device, self.dt = task, device, 1.0 / fps
        self.horizon, self.execution_horizon = cfg.chunk_size, execution_horizon
        self.image_key = next(iter(cfg.image_features))
        self.image_size = cfg.image_resolution[0]
        self.depth_mode = getattr(cfg, "depth_mode", "none")
        if self.depth_mode != "none":
            self.depth_key, self.depth_range = cfg.depth_key, (cfg.depth_min, cfg.depth_max)
            self.depth_hw = tuple(cfg.input_features[cfg.depth_key].shape[-2:])

    def delay_steps(self, inference_seconds: float) -> int:
        """Control ticks that pass during one inference. Feed it your slowest recent inference time."""
        return math.ceil(inference_seconds / self.dt)

    def infer(
        self,
        rgb: np.ndarray,  # (H, W, 3) uint8 RGB wrist frame taken at tick t0
        T_now: np.ndarray,  # (4, 4) TCP pose at tick t0
        T_prev: np.ndarray,  # (4, 4) TCP pose one tick (dt) earlier
        width: float,  # gripper opening at t0, metres
        leftover_poses: np.ndarray | None = None,  # (L, 4, 4) queued targets for ticks t0, t0+1, ...
        leftover_widths: np.ndarray | None = None,  # (L,)
        inference_delay: int = 0,  # d
        depth: np.ndarray | None = None,  # (H_d, W_d) metres, taken with the RGB frame; depth policies only
        depth_intrinsics: np.ndarray | None = None,  # (4,) fx, fy, cx, cy of that depth frame; depth policies only
    ) -> tuple[np.ndarray, np.ndarray]:
        """One chunk: absolute target poses (H, 4, 4) and widths (H,) for ticks t0 .. t0 + H - 1."""
        T_now = np.asarray(T_now, dtype=np.float64)
        state = np.concatenate([mat_to_pose9(relative(T_now, np.asarray(T_prev, dtype=np.float64))), [width]])
        obs = {
            self.image_key: letterbox(rgb, self.image_size)[None],
            "observation.state": torch.from_numpy(state.astype(np.float32))[None],  # previous pose seen from now
            "task": [self.task],
        }
        if self.depth_mode != "none":
            obs[self.depth_key] = self.depth_tensor(depth, depth_intrinsics)

        rtc_args = {}
        if self.rtc and leftover_poses is not None and len(leftover_poses) > 0:
            # Re-anchor: the old chunk was relative to ITS observation pose. Express its unexecuted targets
            # relative to T_now, the anchor of the chunk about to be predicted: A'_i = T_now^-1 T_i.
            rel = pose10(relative(T_now, np.asarray(leftover_poses, dtype=np.float64)), np.asarray(leftover_widths))
            scaled = self.to_model_space(torch.from_numpy(rel)[None])
            rtc_args = {
                "prev_chunk_left_over": scaled.to(self.device),  # (1, L, 10) in model space
                "inference_delay": int(inference_delay),
                "execution_horizon": self.execution_horizon,
            }

        batch = self.pre(obs)
        if self.depth_mode != "none":
            batch["depth_intrinsics"] = torch.as_tensor(np.asarray(depth_intrinsics, dtype=np.float32))[None]
        chunk = self.post(self.policy.predict_action_chunk(batch, **rtc_args))  # (1, H, 10), metres
        chunk = chunk[0].float().cpu().numpy()
        poses = T_now @ pose9_to_mat(chunk[:, :9])  # relative to T_now -> absolute: T_k = T_now A_k
        return poses, chunk[:, 9]


    def to_model_space(self, rel: torch.Tensor) -> torch.Tensor:
        """(1, L, 10) relative leftover, L <= H, in metres -> model space. Leftover row i lines up with row i of
        the new chunk, so per-row scaling uses row i's stats."""
        if self.per_row_scale is not None:
            rel = self.per_row_scale.scale(rel)
        return self.normalizer(create_transition(action=rel))[TransitionKey.ACTION]

    def depth_tensor(self, depth: np.ndarray | None, intrinsics: np.ndarray | None) -> torch.Tensor:
        """(H_d, W_d) metres -> (1, 1, H_d, W_d), with the same clamping the dataset's depth video applies."""
        if depth is None or intrinsics is None:
            raise ValueError(f"depth_mode={self.depth_mode!r}: infer() needs depth and depth_intrinsics every call.")
        depth = np.asarray(depth, dtype=np.float32).squeeze()
        if depth.shape != self.depth_hw:
            raise ValueError(f"depth is {depth.shape}; the policy was trained on {self.depth_hw} (intrinsics must match).")
        if np.asarray(intrinsics).shape != (4,):
            raise ValueError("depth_intrinsics must be (fx, fy, cx, cy).")
        # training saw NaN as 0 and every value clamped to [depth_min, depth_max]; clamped values count as invalid
        depth = np.clip(np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0), *self.depth_range)
        return torch.from_numpy(depth)[None, None]


def replay(client: PolicyClient, repo_id: str, root: str, episode: int, latency_s: float, seed: int = 0) -> dict:
    """Open-loop replay of one recorded episode with back-to-back inference and a simulated delay.

    The recorded frames and poses stand in for the camera and the robot. At every hand-over it measures the
    distance between the old queue's target and the new chunk's target for the same tick.
    """
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root, episodes=[episode], depth_output_unit="m")  # metres, as in training
    frames = [ds[i] for i in range(len(ds))]
    T = pose9_to_mat(np.stack([f["action"][:9].numpy() for f in frames]))  # recorded absolute TCP pose per tick
    W = np.stack([f["action"][9].item() for f in frames])
    image = lambda i: (frames[i][client.image_key].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)  # noqa: E731
    depth = lambda i: {}  # noqa: E731
    if client.depth_mode != "none":
        side = json.loads((Path(root) / "meta" / "iphumi.json").read_text())
        K = side["K_depth_by_demo"][side["demo_by_episode"][episode]]
        K = np.array([K[0][0], K[1][1], K[0][2], K[1][2]], dtype=np.float32)
        depth = lambda i: {"depth": frames[i][client.depth_key][0].numpy(), "depth_intrinsics": K}  # noqa: E731

    torch.manual_seed(seed)
    d = client.delay_steps(latency_s)
    queue_P, queue_W = client.infer(image(0), T[0], T[0], W[0], **depth(0))  # first chunk: nothing to overlap with
    start, seams = 0, []  # start = tick of queue element 0
    t0 = d  # next observation tick
    while t0 + d < len(frames) and t0 - start + d < len(queue_P):
        left_P, left_W = queue_P[t0 - start :], queue_W[t0 - start :]  # everything unexecuted, from tick t0
        new_P, new_W = client.infer(image(t0), T[t0], T[t0 - 1], W[t0], left_P, left_W, d, **depth(t0))
        # the new chunk takes over at tick t0 + d: compare with what the old queue held for that tick
        seams.append(1000 * np.linalg.norm(new_P[d, :3, 3] - left_P[d, :3, 3]))
        queue_P, queue_W, start = new_P[d:], new_W[d:], t0 + d
        t0 += d
    return {"delay_steps": d, "handovers": len(seams), "mean_mm": float(np.mean(seams)), "max_mm": float(np.max(seams))}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--task", default="put the tape in the bowl")
    p.add_argument("--device", default="mps")
    p.add_argument("--latency", type=float, default=0.4, help="simulated inference time in seconds")
    p.add_argument("--denoise-steps", type=int, default=10)
    a = p.parse_args()
    for rtc in (False, True):
        client = PolicyClient(a.checkpoint, a.task, a.device, denoise_steps=a.denoise_steps, rtc=rtc)
        r = replay(client, a.repo_id, a.root, a.episode, a.latency)
        print(f"RTC {'on ' if rtc else 'off'}: delay {r['delay_steps']} ticks, {r['handovers']} hand-overs, "
              f"jump at hand-over mean {r['mean_mm']:.1f} mm, max {r['max_mm']:.1f} mm")