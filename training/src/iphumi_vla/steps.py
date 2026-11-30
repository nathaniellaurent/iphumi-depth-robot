from __future__ import annotations

import functools
import logging
from dataclasses import dataclass

import numpy as np
import torch
from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor import AddBatchDimensionProcessorStep, ProcessorStep, ProcessorStepRegistry
from scipy.spatial.transform import Rotation

from iphumi_vla.geometry import pose9_to_mat, relative_chunk

POS_DIMS = slice(0, 3)  # pose10 = [x y z | 6D rotation (3..8) | width (9)]
ROT_DIMS = slice(3, 9)
WIDTH_DIM = 9
PER_ROW_KEYS = ("per_row_q01", "per_row_q99")  # their names in meta/stats.json["action"] (03_compute_stats.py)


#turns an absolute action chunk into a relative action chunk
@dataclass
@ProcessorStepRegistry.register(name="iphumi_se3_relative_action")   # name saved in checkpoints
class SE3RelativeActionStep(ProcessorStep):
    """Absolute action chunk (B, H, 10) -> relative to its first step: A_k = T_t^-1 T_{t+k}."""

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        action = transition.get(TransitionKey.ACTION)
        if action is None:                                  # inference: nothing to convert
            return transition
        rel = relative_chunk(action.detach().cpu().numpy()) # same function stats.py used
        new = transition.copy()
        new[TransitionKey.ACTION] = torch.from_numpy(rel).to(device=action.device, dtype=action.dtype)
        return new

    def transform_features(self, features):
        return features                                     # (H, 10) in, (H, 10) out

    def get_config(self) -> dict:
        return {}                                           # no settings to save


def per_row_center_half_range(
    q01: np.ndarray, q99: np.ndarray, min_range_position: float, min_range_width: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row q01 / q99 (H, 10) of relative chunks -> centre and half-range (H, 10) of the scaling.

    scaled = (x - centre) / half_range, so q01 -> -1 and q99 -> +1 in every row.
      - row 0 uses row 1's q01 / q99: in training row 0 is the identity (range 0), but the RTC leftover's
        row 0 is not (the arm trails its plan), so it needs a real range;
      - a range (q99 - q01) below the floor is widened to the floor around its middle, so no row divides by a
        tiny number;
      - the 6D rotation dims are not scaled (centre 0, half-range 1).
    """
    q01, q99 = np.array(q01, dtype=np.float64), np.array(q99, dtype=np.float64)
    if q01.shape != q99.shape or q01.ndim != 2 or q01.shape[0] < 2:
        raise ValueError(f"per-row q01 / q99 must both be (H >= 2, D), got {q01.shape} and {q99.shape}")
    q01[0], q99[0] = q01[1], q99[1]
    centre, rng = (q01 + q99) / 2, q99 - q01
    floor = np.zeros(q01.shape[1])
    floor[POS_DIMS], floor[WIDTH_DIM] = min_range_position, min_range_width
    rng = np.maximum(rng, floor)
    centre[:, ROT_DIMS], rng[:, ROT_DIMS] = 0.0, 2.0
    return centre, rng / 2


@dataclass
class _PerRowActionScaling(ProcessorStep):
    """Shared state of the scale / unscale steps: per-row q01 and q99 (H, D) of relative action chunks.

    The raw quantiles are saved with the checkpoint (state file) and the floors in its JSON config; the
    centre and half-range are rebuilt from them. A (..., L, D) action with L <= H uses rows 0 .. L-1.
    """

    q01: torch.Tensor | None = None
    q99: torch.Tensor | None = None
    min_range_position: float = 0.002  # metres: one scaled unit is at least 1 mm
    min_range_width: float = 0.001     # metres: one scaled unit is at least 0.5 mm

    def _centre_half(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.q01 is None or self.q99 is None:
            raise ValueError("per-row action scaling has no stats: run 03_compute_stats.py on the dataset")
        if action.ndim < 3:
            raise ValueError(
                f"per-row action scaling needs whole chunks (B, L, D), got shape {tuple(action.shape)}; "
                "use predict_action_chunk, not select_action"
            )
        H, D = self.q01.shape
        L = action.shape[-2]
        if L > H or action.shape[-1] != D:
            raise ValueError(f"action {tuple(action.shape)} does not fit per-row stats of shape ({H}, {D})")
        centre, half = per_row_center_half_range(
            self.q01.numpy(), self.q99.numpy(), self.min_range_position, self.min_range_width
        )
        to = {"device": action.device, "dtype": action.dtype}
        return torch.as_tensor(centre[:L], **to), torch.as_tensor(half[:L], **to)

    def scale(self, action: torch.Tensor) -> torch.Tensor:
        """Relative chunk in metres (..., L, D) -> model space."""
        centre, half = self._centre_half(action)
        return (action - centre) / half

    def unscale(self, action: torch.Tensor) -> torch.Tensor:
        """Model space (..., L, D) -> relative chunk in metres."""
        centre, half = self._centre_half(action)
        return action * half + centre

    def _apply(self, transition: EnvTransition, fn) -> EnvTransition:
        action = transition.get(TransitionKey.ACTION)
        if action is None:
            return transition
        new = transition.copy()
        new[TransitionKey.ACTION] = fn(action)
        return new

    def transform_features(self, features):
        return features

    def get_config(self) -> dict:
        return {"min_range_position": self.min_range_position, "min_range_width": self.min_range_width}

    def state_dict(self) -> dict[str, torch.Tensor]:
        if self.q01 is None or self.q99 is None:
            return {}
        return {"q01": self.q01.cpu(), "q99": self.q99.cpu()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.q01 = state["q01"].to(device="cpu", dtype=torch.float32)
        self.q99 = state["q99"].to(device="cpu", dtype=torch.float32)

    @classmethod
    def from_stats(cls, q01, q99, **kwargs) -> _PerRowActionScaling:
        return cls(
            q01=torch.as_tensor(np.asarray(q01), dtype=torch.float32),
            q99=torch.as_tensor(np.asarray(q99), dtype=torch.float32),
            **kwargs,
        )


@dataclass
@ProcessorStepRegistry.register(name="iphumi_per_row_action_scale")
class PerRowActionScaleStep(_PerRowActionScaling):
    """Preprocessor, after SE3RelativeActionStep: relative chunk (B, H, 10) in metres -> model space."""

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        return self._apply(transition, self.scale)


@dataclass
@ProcessorStepRegistry.register(name="iphumi_per_row_action_unscale")
class PerRowActionUnscaleStep(_PerRowActionScaling):
    """Postprocessor: model output (B, H, 10) -> relative chunk in metres. Inverse of PerRowActionScaleStep."""

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        return self._apply(transition, self.unscale)


STATE_SCALING_KEYS = ("scaling_q01", "scaling_q99")  # their names in meta/stats.json["observation.state"]


@dataclass
@ProcessorStepRegistry.register(name="iphumi_state_q01_q99_scale")
class StateQuantileScaleStep(ProcessorStep):
    """Preprocessor: observation.state (..., D) -> each dim mapped by its training q01 / q99 to [-1, 1], clipped.

    The one-step motion has a few freak frames far outside its usual range; min / max scaling would squeeze normal
    motion into a small part of [-1, 1]. Every dim is scaled, the 6D rotation too: as an input it needs no
    inverse. A range (q99 - q01) below min_range is widened to min_range around its middle.
    """

    q01: torch.Tensor | None = None
    q99: torch.Tensor | None = None
    min_range: float = 1e-4

    def scale(self, state: torch.Tensor) -> torch.Tensor:
        if self.q01 is None or self.q99 is None:
            raise ValueError("state scaling has no stats: run 03_compute_stats.py on the dataset")
        D = self.q01.shape[-1]
        if state.shape[-1] != D:
            raise ValueError(f"state {tuple(state.shape)} does not fit state scaling stats of {D} dims")
        to = {"device": state.device, "dtype": state.dtype}
        q01, q99 = self.q01.to(**to), self.q99.to(**to)
        centre, half = (q01 + q99) / 2, torch.clamp(q99 - q01, min=self.min_range) / 2
        return torch.clamp((state - centre) / half, -1.0, 1.0)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        obs = transition.get(TransitionKey.OBSERVATION)
        if not obs or "observation.state" not in obs:
            return transition
        new = transition.copy()
        new[TransitionKey.OBSERVATION] = {**obs, "observation.state": self.scale(obs["observation.state"])}
        return new

    def transform_features(self, features):
        return features

    def get_config(self) -> dict:
        return {"min_range": self.min_range}

    def state_dict(self) -> dict[str, torch.Tensor]:
        if self.q01 is None or self.q99 is None:
            return {}
        return {"q01": self.q01.cpu(), "q99": self.q99.cpu()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.q01 = state["q01"].to(device="cpu", dtype=torch.float32)
        self.q99 = state["q99"].to(device="cpu", dtype=torch.float32)

    @classmethod
    def from_stats(cls, q01, q99, **kwargs) -> StateQuantileScaleStep:
        return cls(
            q01=torch.as_tensor(np.asarray(q01), dtype=torch.float32),
            q99=torch.as_tensor(np.asarray(q99), dtype=torch.float32),
            **kwargs,
        )


# ---------------------------------------------------------------- motion noise (training only)

MOTION_DIMS = slice(0, 9)  # observation.state = [one-step motion: position (3) + 6D rotation (6) | width]
IDENTITY_MOTION = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
logger = logging.getLogger(__name__)


@dataclass
@ProcessorStepRegistry.register(name="iphumi_motion_noise")
class MotionNoiseStep(ProcessorStep):
    """Preprocessor, training batches only: hides or rescales the one-step motion in observation.state.

    For each sample: with probability p_zero the motion becomes zero motion (position 0, identity rotation);
    otherwise its position is multiplied by a factor f drawn log-uniformly from [scale_min, scale_max] and its
    rotation turned by f times its angle about the same axis. The gripper width (dim 9) is left alone. This keeps
    the policy from copying the speed it measures into the distance it plans.

    It changes only batches that carry the action chunk while gradients are on, which are lerobot-train's training
    batches. Deployment and the eval scripts never pass an action, and lerobot-train's held-out loss runs without
    gradients, so there it passes everything through unchanged.
    Its random numbers come from torch's global generator, which lerobot-train seeds (--seed) and restores on
    --resume, so a run's noise is reproducible.
    """

    p_zero: float = 0.3
    scale_min: float = 0.3
    scale_max: float = 1.5
    log_every: int = 1000  # log the counts after batches 1, 10, 100 and every log_every batches

    def __post_init__(self):
        if not 0.0 <= self.p_zero <= 1.0:
            raise ValueError(f"motion noise p_zero={self.p_zero} must be in [0, 1]")
        if not 0.0 < self.scale_min <= self.scale_max:
            raise ValueError(f"motion noise scale range [{self.scale_min}, {self.scale_max}] must have 0 < min <= max")
        self.counts = {"batches": 0, "samples": 0, "zeroed": 0, "scaled": 0, "log_factor_sum": 0.0}

    def apply(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """state (..., 10) -> (noisy state, zeroed (n,) bool, factor (n,)), one draw per state vector (n of them)."""
        if state.shape[-1] != 10:
            raise ValueError(f"motion noise expects a 10-D state [motion (9) | width], got shape {tuple(state.shape)}")
        flat = state.reshape(-1, 10)
        n = flat.shape[0]
        zeroed = torch.rand(n) < self.p_zero
        lo, hi = np.log(self.scale_min), np.log(self.scale_max)
        factor = torch.exp(lo + torch.rand(n, dtype=torch.float64) * (hi - lo))

        x = flat.detach().cpu().double().numpy()
        f = factor.numpy()
        out = x.copy()
        R = pose9_to_mat(x[:, MOTION_DIMS])[:, :3, :3]
        R = Rotation.from_rotvec(Rotation.from_matrix(R).as_rotvec() * f[:, None]).as_matrix()
        out[:, 0:3] = x[:, 0:3] * f[:, None]
        out[:, 3:6], out[:, 6:9] = R[:, 0], R[:, 1]
        out[zeroed.numpy(), MOTION_DIMS] = IDENTITY_MOTION
        noisy = torch.from_numpy(out).to(device=state.device, dtype=state.dtype).reshape(state.shape)
        return noisy, zeroed, factor

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        obs = transition.get(TransitionKey.OBSERVATION)
        if transition.get(TransitionKey.ACTION) is None or not torch.is_grad_enabled():
            return transition
        if not obs or "observation.state" not in obs:
            return transition
        noisy, zeroed, factor = self.apply(obs["observation.state"])
        self._count(zeroed, factor)
        new = transition.copy()
        new[TransitionKey.OBSERVATION] = {**obs, "observation.state": noisy}
        return new

    def _count(self, zeroed: torch.Tensor, factor: torch.Tensor) -> None:
        c = self.counts
        c["batches"] += 1
        c["samples"] += len(zeroed)
        c["zeroed"] += int(zeroed.sum())
        c["scaled"] += int((~zeroed).sum())
        c["log_factor_sum"] += float(torch.log(factor[~zeroed]).sum())
        if c["batches"] in (1, 10, 100) or (self.log_every > 0 and c["batches"] % self.log_every == 0):
            gm = np.exp(c["log_factor_sum"] / c["scaled"]) if c["scaled"] else float("nan")
            logger.info(
                f"motion noise: {c['batches']} batches, {c['samples']} samples: {c['zeroed']} zero motion "
                f"({100 * c['zeroed'] / c['samples']:.1f}%), {c['scaled']} scaled (geometric mean factor {gm:.3f})"
            )

    def transform_features(self, features):
        return features

    def get_config(self) -> dict:
        return {"p_zero": self.p_zero, "scale_min": self.scale_min, "scale_max": self.scale_max,
                "log_every": self.log_every}


def motion_noise_step(config) -> MotionNoiseStep | None:
    """The motion noise step a policy config asks for (its motion_noise* fields), or None when it is off."""
    if not getattr(config, "motion_noise", False):
        return None
    return MotionNoiseStep(p_zero=config.motion_noise_p_zero, scale_min=config.motion_noise_scale_min,
                           scale_max=config.motion_noise_scale_max)


def put_motion_noise(pre, config):
    """Make the preprocessor hold exactly the config's motion noise step: any old one removed, the new one (if on)
    right after the batch dimension is added, before the state scaling and LeRobot's normalizer."""
    pre.steps = [s for s in pre.steps if not isinstance(s, MotionNoiseStep)]
    step = motion_noise_step(config)
    if step is not None:
        i = next(i for i, s in enumerate(pre.steps) if isinstance(s, AddBatchDimensionProcessorStep)) + 1
        pre.steps = [*pre.steps[:i], step, *pre.steps[i:]]
    return pre


def with_motion_noise(make_processors):
    """Decorator for a policy's make_<type>_pre_post_processors(_from_pretrained): runs it, then put_motion_noise.

    With motion_noise off (the default) the returned processors are exactly the undecorated function's.
    """

    @functools.wraps(make_processors)
    def wrapper(*args, **kwargs):
        config = kwargs["config"] if "config" in kwargs else args[0]
        pre, post = make_processors(*args, **kwargs)
        return put_motion_noise(pre, config), post

    return wrapper
