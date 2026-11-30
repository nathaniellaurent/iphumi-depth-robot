from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig  # provides .register_subclass("evo1_depth")
from lerobot.configs.types import NormalizationMode
from lerobot.policies.evo1.configuration_evo1 import Evo1Config  # the class you subclass

ACTION_SCALINGS = ("pooled_minmax", "per_row_q01_q99")
STATE_SCALINGS = ("min_max", "q01_q99")


@PreTrainedConfig.register_subclass("evo1_depth")
@dataclass
class Evo1DepthConfig(Evo1Config):
    depth_mode: str = "none"                    # "none" (RGB only) | "pointmap"
    depth_key: str = "observation.depth.wrist"
    depth_min: float = 0.05
    depth_max: float = 3.0
    depth_intrinsics: list[float] | None = None          # fx, fy, cx, cy at the depth resolution ("K_depth")
    # fx, fy, cx, cy of each training episode's recording (autofocus moves the focal length by up to ~10%);
    # looked up by the batch's episode_index. At deployment the client passes the live camera's values instead.
    depth_intrinsics_by_episode: list[list[float]] | None = None
    tcp_pose_in_arkit_frame: list[float] | None = None   # 4x4, row by row (16 numbers)
    pointmap_scale: float = 0.5                          # metres per input unit
    # How relative action chunks are scaled into model space:
    #   "pooled_minmax"    one min / max per dimension over all 32 rows (LeRobot's normalizer, MIN_MAX)
    #   "per_row_q01_q99"  each row by its own 1st / 99th percentile (iphumi_vla.steps.PerRowActionScaleStep);
    #                      LeRobot's normalizer then leaves actions alone (ACTION -> IDENTITY)
    action_scaling: str = "pooled_minmax"
    # How observation.state is scaled into model space:
    #   "min_max"  one min / max per dimension (LeRobot's normalizer, MIN_MAX)
    #   "q01_q99"  each dimension by its 1st / 99th percentile, clipped to [-1, 1]
    #              (iphumi_vla.steps.StateQuantileScaleStep); LeRobot's normalizer then leaves the state alone
    state_scaling: str = "min_max"
    # Training only (iphumi_vla.steps.MotionNoiseStep): per sample, the state's one-step motion becomes zero motion
    # with probability motion_noise_p_zero, else it is scaled by a log-uniform factor in [scale_min, scale_max].
    motion_noise: bool = False
    motion_noise_p_zero: float = 0.3
    motion_noise_scale_min: float = 0.3
    motion_noise_scale_max: float = 1.5

    def __post_init__(self):
        super().__post_init__()
        if self.action_scaling not in ACTION_SCALINGS:
            raise ValueError(f"action_scaling={self.action_scaling!r}, expected one of {ACTION_SCALINGS}")
        if self.action_scaling == "per_row_q01_q99":
            self.normalization_mapping = {**self.normalization_mapping, "ACTION": NormalizationMode.IDENTITY}
        if self.state_scaling not in STATE_SCALINGS:
            raise ValueError(f"state_scaling={self.state_scaling!r}, expected one of {STATE_SCALINGS}")
        if self.state_scaling == "q01_q99":
            self.normalization_mapping = {**self.normalization_mapping, "STATE": NormalizationMode.IDENTITY}

    # return the features for all the non depth items
    @property
    def image_features(self):                   # Evo-1 builds its camera list from this
        return {k: v for k, v in super().image_features.items() if k != self.depth_key}
