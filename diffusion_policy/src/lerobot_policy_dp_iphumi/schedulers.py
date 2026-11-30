"""Noise scheduler for the diffusion policy.

Uses diffusers' scheduler when diffusers is installed (as lerobot does). The "vla" env on the Mac has no
diffusers, so for that case this file has a small DDIM scheduler with the same maths as diffusers'
DDIMScheduler for the settings used here (squaredcos_cap_v2 betas, epsilon prediction, eta = 0,
"leading" timestep spacing, set_alpha_to_one = True).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch

from lerobot.utils.import_utils import _diffusers_available


class SimpleDDIMScheduler:
    def __init__(
        self,
        num_train_timesteps: int = 100,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "squaredcos_cap_v2",
        clip_sample: bool = True,
        clip_sample_range: float = 1.0,
        prediction_type: str = "epsilon",
    ):
        if beta_schedule != "squaredcos_cap_v2" or prediction_type != "epsilon":
            raise NotImplementedError("only squaredcos_cap_v2 betas and epsilon prediction (install diffusers)")
        self.config = SimpleNamespace(
            num_train_timesteps=num_train_timesteps,
            clip_sample=clip_sample,
            clip_sample_range=clip_sample_range,
            prediction_type=prediction_type,
        )
        alpha_bar = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2  # noqa: E731
        n = num_train_timesteps
        betas = [min(1 - alpha_bar((i + 1) / n) / alpha_bar(i / n), 0.999) for i in range(n)]
        self.betas = torch.tensor(betas, dtype=torch.float32)
        self.alphas_cumprod = torch.cumprod(1.0 - self.betas, dim=0)
        self.num_inference_steps = None
        self.timesteps = torch.arange(n - 1, -1, -1)

    def add_noise(self, original: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        ac = self.alphas_cumprod.to(device=original.device, dtype=original.dtype)[timesteps.to(original.device)]
        while ac.ndim < original.ndim:
            ac = ac.unsqueeze(-1)
        return ac.sqrt() * original + (1 - ac).sqrt() * noise

    def set_timesteps(self, num_inference_steps: int, device=None) -> None:
        self.num_inference_steps = num_inference_steps
        ratio = self.config.num_train_timesteps // num_inference_steps
        t = (np.arange(0, num_inference_steps) * ratio).round()[::-1].copy().astype(np.int64)
        self.timesteps = torch.from_numpy(t).to(device) if device is not None else torch.from_numpy(t)

    def step(self, model_output: torch.Tensor, timestep, sample: torch.Tensor, generator=None, **_) -> SimpleNamespace:
        t = int(timestep)
        prev_t = t - self.config.num_train_timesteps // self.num_inference_steps
        a_t = float(self.alphas_cumprod[t])
        a_prev = float(self.alphas_cumprod[prev_t]) if prev_t >= 0 else 1.0
        x0 = (sample - math.sqrt(1 - a_t) * model_output) / math.sqrt(a_t)
        if self.config.clip_sample:
            r = self.config.clip_sample_range
            x0 = x0.clamp(-r, r)
        prev = math.sqrt(a_prev) * x0 + math.sqrt(1 - a_prev) * model_output
        return SimpleNamespace(prev_sample=prev)


def make_noise_scheduler(name: str, **kwargs):
    if _diffusers_available:
        from diffusers.schedulers.scheduling_ddim import DDIMScheduler
        from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

        return {"DDPM": DDPMScheduler, "DDIM": DDIMScheduler}[name](**kwargs)
    if name != "DDIM":
        raise ImportError(f"noise scheduler {name} needs diffusers; without it only DDIM is available")
    return SimpleDDIMScheduler(**kwargs)


def cosine_with_warmup(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    """Same schedule as diffusers' get_cosine_schedule_with_warmup (lerobot's "cosine")."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
