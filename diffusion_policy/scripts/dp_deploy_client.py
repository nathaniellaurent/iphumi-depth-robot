"""The policy side of a real-robot rollout for the Diffusion Policy (dp_iphumi), with the same interface as
scripts/06_deploy_client.py's PolicyClient (Evo-1), so bridge/iphumi_rollout.py runs it unchanged:

    python bridge/iphumi_rollout.py --deploy-client <this file> --checkpoint <.../pretrained_model> ...

infer() takes and returns ABSOLUTE 4x4 TCP poses with the same time convention as Evo-1's client:
    returned poses[k], widths[k]   targets for tick t0 + k, k = 0 .. 30 (31 rows; Evo-1 gives 32)
    leftover_poses[i]              what the queue holds for tick t0 + i (all unexecuted targets, from t0 on)
    inference_delay d              ticks that pass before the new chunk takes over

Two observations. The policy looks at ticks t0 - 1 and t0 (n_obs_steps 2): the wrist image and the state
[pose9(T_k^-1 T_{k-1}), width_k] of each. The rollout gives one frame and the poses at t0 and t0 - 1, so by default
the observation at t0 - 1 is a copy of the one at t0, exactly as LeRobot pads it at an episode's first frame (the
optional rgb_prev, T_prev2 and width_prev give the true one instead). On the held-out episodes the copy moves the
executed rows by 4.0 mm on average, less than a second random seed does (5.2 mm), and the executed error from
2.37 to 2.41 cm (scripts/dp_deploy_check.py).

Real-time chunking, by inpainting: before every DDIM step, row i of the noisy sample (tick t0 + i) is set to
weight_i x (the leftover's target for that tick, re-anchored at T_now, in model space, noised to the step's level)
+ (1 - weight_i) x itself, and so is the result. weight_i is 1 for the d rows played before the new chunk takes over
(they come back as the leftover's own targets), then falls linearly to 0 at row execution_horizon: lerobot RTC's
default schedule, the one Evo-1's client uses. Only the d rows ("hard") is the textbook version, but this model
hardly follows them: its positions take up a few hundredths of the [-1, 1] model range, below the noise until the
last steps, so the free row d still jumps back to the model's own plan. The fading rows carry the hand-over
instead, which makes them close to a cross-fade from the old plan to the new one over rows d .. execution_horizon.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

try:
    import lerobot_policy_dp_iphumi  # noqa: F401
except ImportError:  # not installed: the package sits beside this script, in this repo's src/
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    import lerobot_policy_dp_iphumi  # noqa: F401
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor import NormalizerProcessorStep, TransitionKey, create_transition
from lerobot.utils.constants import OBS_IMAGES
from lerobot_policy_dp_iphumi import DpIphumiConfig, DpIphumiPolicy

from iphumi_vla.geometry import mat_to_pose9, pose9_to_mat, pose10, relative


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


class DpPolicyClient:
    def __init__(
        self,
        checkpoint: str,
        task: str,
        device: str = "mps",
        fps: int = 20,
        denoise_steps: int | None = None,  # DDIM steps per chunk; None = the checkpoint's (16)
        execution_horizon: int = 16,  # the leftover guides the new chunk up to this row (soft inpainting)
        rtc: bool = True,  # False: the leftover is ignored
        seed: int | None = None,  # fixes the sequence of start noises; None = torch's global generator
        inpaint: str = "soft",  # "soft": rows d .. execution_horizon - 1 too, fading out; "hard": rows < d only
    ):
        if inpaint not in ("soft", "hard"):
            raise ValueError(f"inpaint is 'soft' or 'hard', not {inpaint!r}")
        cfg = PreTrainedConfig.from_pretrained(checkpoint)
        if not isinstance(cfg, DpIphumiConfig):
            raise ValueError(f"{checkpoint} is a {cfg.type!r} checkpoint; this client runs dp_iphumi only "
                             "(Evo-1: scripts/06_deploy_client.py)")
        cfg.device = device
        if denoise_steps is not None:
            cfg.num_inference_steps = int(denoise_steps)
        self.policy = DpIphumiPolicy.from_pretrained(checkpoint, config=cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=checkpoint, preprocessor_overrides={"device_processor": {"device": device}}
        )
        self.normalizer = next(s for s in self.pre.steps if isinstance(s, NormalizerProcessorStep))
        self.cfg, self.task, self.device, self.dt = cfg, task, device, 1.0 / fps
        self.rtc, self.execution_horizon, self.inpaint = rtc, execution_horizon, inpaint
        self.n_obs = cfg.n_obs_steps
        self.anchor = cfg.n_obs_steps - 1  # row of the model's window that is tick t0
        self.horizon = cfg.horizon - self.anchor  # rows returned: t0 .. t0 + 30
        self.policy.config.n_action_steps = self.horizon
        self.image_key = next(iter(cfg.image_features))
        self.image_size = cfg.input_features[self.image_key].shape[-1]
        self.action_dim = cfg.output_features["action"].shape[0]
        self.depth_mode = "none"
        self.generator = torch.Generator().manual_seed(seed) if seed is not None else None

    def delay_steps(self, inference_seconds: float) -> int:
        """Control ticks that pass during one inference. Feed it your slowest recent inference time."""
        return math.ceil(inference_seconds / self.dt)

    def observation(self, rgb, T_now, T_prev, width, rgb_prev=None, T_prev2=None, width_prev=None) -> dict:
        """The policy's input for ticks t0 - 1 and t0, laid out as the dataset loader gives it (before pre)."""
        T_now, T_prev = np.asarray(T_now, dtype=np.float64), np.asarray(T_prev, dtype=np.float64)
        s_now = np.concatenate([mat_to_pose9(relative(T_now, T_prev)), [width]])
        if T_prev2 is None:
            s_prev = s_now
        else:
            w = width if width_prev is None else width_prev
            s_prev = np.concatenate([mat_to_pose9(relative(T_prev, np.asarray(T_prev2, dtype=np.float64))), [w]])
        img_now = letterbox(rgb, self.image_size)
        img_prev = img_now if rgb_prev is None else letterbox(rgb_prev, self.image_size)
        return {
            self.image_key: torch.stack([img_prev, img_now])[None],  # (1, 2, 3, 448, 448)
            "observation.state": torch.from_numpy(np.stack([s_prev, s_now]).astype(np.float32))[None],  # (1, 2, 10)
            "task": [self.task],
        }

    def infer(
        self,
        rgb: np.ndarray,  # (H, W, 3) uint8 RGB wrist frame taken at tick t0
        T_now: np.ndarray,  # (4, 4) TCP pose at tick t0
        T_prev: np.ndarray,  # (4, 4) TCP pose one tick (dt) earlier
        width: float,  # gripper opening at t0, metres
        leftover_poses: np.ndarray | None = None,  # (L, 4, 4) queued targets for ticks t0, t0+1, ...
        leftover_widths: np.ndarray | None = None,  # (L,)
        inference_delay: int = 0,  # d
        depth: np.ndarray | None = None,  # not used: an RGB policy
        depth_intrinsics: np.ndarray | None = None,  # not used
        rgb_prev: np.ndarray | None = None,  # frame at t0 - 1 (default: rgb again)
        T_prev2: np.ndarray | None = None,  # TCP pose at t0 - 2 (default: the state at t0 - 1 = the one at t0)
        width_prev: float | None = None,  # gripper opening at t0 - 1
        noise: torch.Tensor | None = None,  # (1, 32, 10) DDIM start sample (default: drawn here)
    ) -> tuple[np.ndarray, np.ndarray]:
        """One chunk: absolute target poses (31, 4, 4) and widths (31,) for ticks t0 .. t0 + 30."""
        T_now = np.asarray(T_now, dtype=np.float64)
        obs = self.observation(rgb, T_now, T_prev, width, rgb_prev, T_prev2, width_prev)
        known = weights = None
        if self.rtc and leftover_poses is not None:
            known, weights = self.leftover_rows(T_now, leftover_poses, leftover_widths, int(inference_delay))
        if noise is None:
            noise = torch.randn((1, self.cfg.horizon, self.action_dim), generator=self.generator)
        chunk = self.post(self.sample(self.pre(obs), noise, known, weights))  # (1, 31, 10), metres, from T_now
        chunk = chunk[0].float().cpu().numpy()
        poses = T_now @ pose9_to_mat(chunk[:, :9])  # T_k = T_now A_k
        return poses, chunk[:, 9]

    def leftover_rows(self, T_now, leftover_poses, leftover_widths, d: int):
        """(known (1, m, 10) in model space, weights (m,)) for the leftover's first m rows, or (None, None).

        weights: 1 for the d rows played before the new chunk takes over; with "soft", then falling linearly to 0 at
        row execution_horizon (lerobot RTC's default schedule, the one Evo-1's client uses)."""
        end = self.execution_horizon if self.inpaint == "soft" else d
        m = min(max(end, d), len(leftover_poses), self.horizon)
        if d <= 0 or m <= 0:
            return None, None
        w = np.zeros(m)
        w[:d] = 1.0
        if m > d:
            w[d:] = np.linspace(1, 0, end - d + 2)[1:-1][: m - d]
        # the old chunk's targets for ticks t0 .. t0 + m - 1, re-anchored at T_now: A'_i = T_now^-1 T_i
        rel = pose10(relative(T_now, np.asarray(leftover_poses[:m], dtype=np.float64)),
                     np.asarray(leftover_widths[:m], dtype=np.float64))
        return self.to_model_space(torch.from_numpy(rel.astype(np.float32))[None]), torch.from_numpy(w)

    @torch.no_grad()
    def sample(self, batch: dict, noise: torch.Tensor, known: torch.Tensor | None = None,
               weights: torch.Tensor | None = None) -> torch.Tensor:
        """DDIM from ``noise`` (B, 32, 10), the same steps as lerobot's DiffusionModel.conditional_sample. With
        ``known`` (B, m, 10) in model space, rows anchor .. anchor + m - 1 are inpainted: before every step each is
        set to weight x the known row noised to that step's level + (1 - weight) x itself, and so is the result
        (weights (m,), default all 1). -> (B, 31, 10) in model space."""
        diffusion = self.policy.diffusion
        batch = dict(batch)
        batch[OBS_IMAGES] = torch.stack([batch[k] for k in self.cfg.image_features], dim=-4)
        global_cond = diffusion._prepare_global_conditioning(batch)
        param = next(diffusion.parameters())
        x = noise.to(device=param.device, dtype=param.dtype).clone()  # written in place below
        sched = diffusion.noise_scheduler
        sched.set_timesteps(diffusion.num_inference_steps)
        rows = None
        if known is not None:
            known = known.to(x)
            rows = slice(self.anchor, self.anchor + known.shape[1])
            w = (torch.ones(known.shape[1]) if weights is None else torch.as_tensor(weights))[:, None].to(x)
            eps = x[:, rows].clone()  # the known rows are noised with their own share of the start noise
        for t in sched.timesteps:
            if rows is not None:
                a = float(sched.alphas_cumprod[int(t)])  # the scheduler's add_noise, without its per-call copies
                x[:, rows] = w * (math.sqrt(a) * known + math.sqrt(1 - a) * eps) + (1 - w) * x[:, rows]
            out = diffusion.unet(x, torch.full(x.shape[:1], t, dtype=torch.long, device=x.device),
                                 global_cond=global_cond)
            x = sched.step(out, t, x).prev_sample
        if rows is not None:
            x[:, rows] = w * known + (1 - w) * x[:, rows]
        return x[:, self.anchor : self.anchor + self.horizon]

    def to_model_space(self, rel: torch.Tensor) -> torch.Tensor:
        """(1, L, 10) relative targets in metres -> the model's normalised action space."""
        return self.normalizer(create_transition(action=rel))[TransitionKey.ACTION]


PolicyClient = DpPolicyClient  # the name bridge/iphumi_rollout.py loads from a --deploy-client file


if __name__ == "__main__":
    # Latency of one chunk, as the rollout calls it: a 1920 x 1440 frame, then 10 chunks each given the previous
    # chunk's leftover with --delay. Median and largest of --calls calls after two warm-up calls.
    import argparse
    import statistics
    import time

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--denoise-steps", type=int, nargs="+", default=[None])
    p.add_argument("--delay", type=int, default=5)
    p.add_argument("--calls", type=int, default=20)
    a = p.parse_args()
    rgb = np.random.default_rng(0).integers(0, 255, (1440, 1920, 3), dtype=np.uint8)
    T = np.eye(4)
    for steps in a.denoise_steps:
        client = DpPolicyClient(a.checkpoint, "put the tape in the bowl", a.device, denoise_steps=steps, seed=0)
        for _ in range(2):
            P, W = client.infer(rgb, T, T, 0.05)
        for leftover in (False, True):
            ms = []
            for _ in range(a.calls):
                t0 = time.perf_counter()
                if leftover:
                    P, W = client.infer(rgb, T, T, 0.05, P[1:], W[1:], a.delay)
                else:
                    client.infer(rgb, T, T, 0.05)
                ms.append(1000 * (time.perf_counter() - t0))  # infer() returns numpy: the device has finished
            print(f"{a.device}, {client.policy.diffusion.num_inference_steps} DDIM steps, "
                  f"{'with a leftover (inpainting)' if leftover else 'no leftover'}: median {statistics.median(ms):.0f} ms, "
                  f"max {max(ms):.0f} ms -> delay_steps {client.delay_steps(statistics.median(ms) / 1000)}")
