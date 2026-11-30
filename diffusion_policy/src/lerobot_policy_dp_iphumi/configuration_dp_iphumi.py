from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig


@PreTrainedConfig.register_subclass("dp_iphumi")
@dataclass
class DpIphumiConfig(DiffusionConfig):
    """LeRobot's Diffusion Policy on the iPhUMI wrist camera, with chunks relative to the current pose.

    Only the settings that differ from lerobot's diffusion defaults are listed here.
    """

    horizon: int = 32
    n_action_steps: int = 16
    # lerobot's rule for this number: horizon - n_action_steps - n_obs_steps + 1
    drop_n_last_frames: int = 15

    # 448x448 wrist frames -> 224x224 (ResNet-18's ImageNet size), then a random 212x212 crop in training
    # (centre crop at inference)
    resize_shape: tuple[int, int] | None = (224, 224)
    crop_ratio: float = 0.95

    # DDIM with 16 denoising steps at inference. Training is the same as with DDPM.
    noise_scheduler_type: str = "DDIM"
    num_inference_steps: int | None = 16

    depth_key: str = "observation.depth.wrist"

    @property
    def image_features(self):
        """RGB cameras only: the depth video is never an input."""
        return {k: v for k, v in super().image_features.items() if k != self.depth_key}
