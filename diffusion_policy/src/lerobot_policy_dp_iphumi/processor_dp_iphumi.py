from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor import AddBatchDimensionProcessorStep, ProcessorStep, ProcessorStepRegistry
from lerobot.processor.factory import make_default_pre_post_processors

from iphumi_vla.geometry import mat_to_pose9, pose9_to_mat, relative


@dataclass
@ProcessorStepRegistry.register(name="iphumi_dp_se3_relative_to_current")
class SE3RelativeToCurrentStep(ProcessorStep):
    """Absolute action window (B, H, 10) -> poses relative to the pose at the current observation.

    With n_obs_steps = 2 the diffusion policy's action window starts one step BEFORE the current
    observation, so the current pose is row anchor_index = n_obs_steps - 1, not row 0:
        A_k = T_anchor^-1 T_k   (row anchor_index becomes the identity; the width stays absolute)
    """

    anchor_index: int = 1

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        action = transition.get(TransitionKey.ACTION)
        if action is None:  # inference: nothing to convert
            return transition
        a = action.detach().cpu().numpy().astype(np.float64)
        T = pose9_to_mat(a[..., :9])
        k = self.anchor_index
        rel = relative(T[..., k : k + 1, :, :], T)
        out = np.concatenate([mat_to_pose9(rel), a[..., 9:10]], axis=-1).astype(np.float32)
        new = transition.copy()
        new[TransitionKey.ACTION] = torch.from_numpy(out).to(device=action.device, dtype=action.dtype)
        return new

    def transform_features(self, features):
        return features

    def get_config(self) -> dict:
        return {"anchor_index": self.anchor_index}


def make_dp_iphumi_pre_post_processors(config, dataset_stats=None):
    pre, post = make_default_pre_post_processors(config, dataset_stats)
    i = next(i for i, s in enumerate(pre.steps) if isinstance(s, AddBatchDimensionProcessorStep)) + 1
    pre.steps = [*pre.steps[:i], SE3RelativeToCurrentStep(anchor_index=config.n_obs_steps - 1), *pre.steps[i:]]
    return pre, post
