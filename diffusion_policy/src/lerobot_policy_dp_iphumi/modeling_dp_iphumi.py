from torch import nn

from lerobot.policies.diffusion.modeling_diffusion import (
    DiffusionConditionalUnet1d,
    DiffusionModel,
    DiffusionPolicy,
    DiffusionRgbEncoder,
)
from lerobot.policies.pretrained import PreTrainedPolicy

from .configuration_dp_iphumi import DpIphumiConfig
from .schedulers import make_noise_scheduler


class DpIphumiModel(DiffusionModel):
    """lerobot's DiffusionModel, built with make_noise_scheduler so it also runs without diffusers."""

    def __init__(self, config: DpIphumiConfig) -> None:
        nn.Module.__init__(self)
        self.config = config
        global_cond_dim = config.robot_state_feature.shape[0]
        num_images = len(config.image_features)
        if config.use_separate_rgb_encoder_per_camera:
            encoders = [DiffusionRgbEncoder(config) for _ in range(num_images)]
            self.rgb_encoder = nn.ModuleList(encoders)
            global_cond_dim += encoders[0].feature_dim * num_images
        else:
            self.rgb_encoder = DiffusionRgbEncoder(config)
            global_cond_dim += self.rgb_encoder.feature_dim * num_images
        self.unet = DiffusionConditionalUnet1d(config, global_cond_dim=global_cond_dim * config.n_obs_steps)
        self.noise_scheduler = make_noise_scheduler(
            config.noise_scheduler_type,
            num_train_timesteps=config.num_train_timesteps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            beta_schedule=config.beta_schedule,
            clip_sample=config.clip_sample,
            clip_sample_range=config.clip_sample_range,
            prediction_type=config.prediction_type,
        )
        self.num_inference_steps = config.num_inference_steps or config.num_train_timesteps


class DpIphumiPolicy(DiffusionPolicy):
    config_class = DpIphumiConfig
    name = "dp_iphumi"

    def __init__(self, config: DpIphumiConfig, **kwargs):
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config
        self._queues = {}
        self.diffusion = DpIphumiModel(config)
        self.reset()
