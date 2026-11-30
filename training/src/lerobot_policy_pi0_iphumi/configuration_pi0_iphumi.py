from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.policies.pi0.configuration_pi0 import PI0Config

DEPTH_MODES = ("none", "pointmap")


@PreTrainedConfig.register_subclass("pi0_iphumi")
@dataclass
class PI0IphumiConfig(PI0Config):
    """LeRobot's pi0 (model, weights, loss unchanged; depth optional, see depth_mode) with the iPhUMI action and
    state handling.

    Actions: each chunk is made relative to its first row (iphumi_vla.steps.SE3RelativeActionStep), then every row
    is scaled by its own 1st / 99th percentile (PerRowActionScaleStep). State: every dim scaled by its 1st / 99th
    percentile, clipped (StateQuantileScaleStep). LeRobot's normalizer therefore leaves state and actions alone.
    The model pads the 10-D state and action to max_state_dim / max_action_dim (32, as the pi0 base was trained).
    """

    chunk_size: int = 32
    n_action_steps: int = 16
    depth_key: str = "observation.depth.wrist"  # used only with depth_mode "pointmap"
    # LeRobot's element-wise relative actions (action - state) do not fit this data: the state is a one-step
    # motion, and 6D rotations cannot be subtracted. Always off; the SE(3) relative step replaces it.
    use_relative_actions: bool = False
    relative_exclude_joints: list[str] = field(default_factory=list)
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        }
    )

    # Depth, the same way and with the same numbers as evo1_depth (modeling_pi0_iphumi.PI0PointMapPytorch):
    #   "none"      RGB only: LeRobot's pi0 exactly
    #   "pointmap"  the depth, back-projected into gripper-frame points, goes through a trainable copy of pi0's
    #               SigLIP + projector (projector starting at zero) and is added onto the wrist image tokens
    depth_mode: str = "none"
    depth_min: float = 0.05
    depth_max: float = 3.0
    depth_intrinsics: list[float] | None = None          # fx, fy, cx, cy at the depth resolution ("K_depth")
    # fx, fy, cx, cy of each training episode's recording (autofocus moves the focal length by up to ~10%);
    # looked up by the batch's episode_index. At deployment the client passes the live camera's values instead.
    depth_intrinsics_by_episode: list[list[float]] | None = None
    tcp_pose_in_arkit_frame: list[float] | None = None   # 4x4, row by row (16 numbers)
    pointmap_scale: float = 0.5                          # metres per input unit

    # Motion noise, training only (iphumi_vla.steps.MotionNoiseStep): per sample, the state's one-step motion becomes
    # zero motion with probability motion_noise_p_zero, else it is scaled by a log-uniform factor in
    # [motion_noise_scale_min, motion_noise_scale_max].
    motion_noise: bool = False
    motion_noise_p_zero: float = 0.3
    motion_noise_scale_min: float = 0.3
    motion_noise_scale_max: float = 1.5

    def __post_init__(self):
        super().__post_init__()
        if self.use_relative_actions:
            raise ValueError("pi0_iphumi makes actions relative with its own SE(3) step: use_relative_actions must stay false")
        for key in ("STATE", "ACTION"):
            if self.normalization_mapping.get(key) != NormalizationMode.IDENTITY:
                raise ValueError(f"pi0_iphumi scales {key} with its own quantile step: its normalization must be IDENTITY")
        if self.depth_mode not in DEPTH_MODES:
            raise ValueError(f"depth_mode={self.depth_mode!r}, expected one of {DEPTH_MODES}")

    @property
    def image_features(self):
        return {k: v for k, v in super().image_features.items() if k != self.depth_key}

    # Our scripts (05, 06, 09) set the number of denoising steps under Evo-1's name.
    @property
    def num_inference_timesteps(self) -> int:
        return self.num_inference_steps

    @num_inference_timesteps.setter
    def num_inference_timesteps(self, steps: int) -> None:
        self.num_inference_steps = steps
