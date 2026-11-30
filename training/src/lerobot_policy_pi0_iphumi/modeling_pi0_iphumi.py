from contextlib import contextmanager

import torch
from lerobot.policies.pi0.modeling_pi0 import PI0Policy, PI0Pytorch
from torch import Tensor
from transformers.utils import cached_file

from iphumi_vla.encoders import SiglipPointMapEncoder
from lerobot_policy_evo1_depth.modeling_evo1_depth import DepthBatchMixin

from .configuration_pi0_iphumi import PI0IphumiConfig

ENCODER_KEYS = "model.pointmap_encoder."  # where the depth encoder's weights sit in the policy's state dict


class PI0PointMapPytorch(PI0Pytorch):
    """pi0's model with the point-map tokens added onto the first camera's (the wrist's) 256 image tokens.

    Nothing is added to the sequence: the prefix keeps its length, positions and attention mask. Training (forward)
    and the cached-prefix inference (sample_actions) both embed the images through _embed_images, so both get the
    depth. The policy hands the depth over in depth_input before each call.
    """

    pointmap_encoder: SiglipPointMapEncoder
    depth_input: tuple[Tensor, Tensor, Tensor | None] | None = None

    def _embed_images(self, images: list[Tensor]) -> list[Tensor]:
        tokens = super()._embed_images(images)
        if self.depth_input is None:
            raise ValueError("depth_mode='pointmap': no depth handed over (the policy's forward and "
                             "predict_action_chunk do it)")
        depth, valid, intrinsics = self.depth_input
        autocast = self.paligemma_with_expert._vision_autocast(depth)  # bfloat16 at GPU inference, like pi0's SigLIP
        depth_tokens = self._apply_checkpoint(self.pointmap_encoder, depth, valid, intrinsics, autocast)
        return [tokens[0] + depth_tokens.to(tokens[0].dtype), *tokens[1:]]


class PI0IphumiPolicy(DepthBatchMixin, PI0Policy):
    """LeRobot's pi0. The iPhUMI differences are in the config and the processors, plus the optional depth
    (depth_mode "pointmap"), for which the model is PI0PointMapPytorch."""

    config_class = PI0IphumiConfig
    name = "pi0_iphumi"

    def __init__(self, config: PI0IphumiConfig, **kwargs):
        super().__init__(config, **kwargs)
        if config.depth_mode == "pointmap":
            self._add_pointmap_encoder()

    def _add_pointmap_encoder(self) -> None:
        cfg = self.config
        if cfg.depth_intrinsics is None or cfg.tcp_pose_in_arkit_frame is None:
            raise ValueError("depth_mode='pointmap' needs depth_intrinsics and tcp_pose_in_arkit_frame (meta/iphumi.json).")
        # pi0's policy builds its own model class. The depth model only adds the encoder and one method, so the model
        # just built becomes it in place rather than building all 3.3B weights a second time.
        self.model.__class__ = PI0PointMapPytorch
        # The copy is of pi0's random start: the weights are loaded after this (see load_state_dict).
        self.model.pointmap_encoder = SiglipPointMapEncoder(
            self.model.paligemma_with_expert.paligemma.model,
            cfg.depth_intrinsics,
            cfg.tcp_pose_in_arkit_frame,
            image_size=cfg.image_resolution[0],
            scale=cfg.pointmap_scale,
        ).to(self._device)
        if cfg.depth_intrinsics_by_episode is not None:
            K = torch.tensor(cfg.depth_intrinsics_by_episode, dtype=torch.float32)
            if K.dim() != 2 or K.shape[1] != 4:
                raise ValueError(f"depth_intrinsics_by_episode must be (episodes, 4), got {tuple(K.shape)}")
            # not saved in the weights: it is rebuilt from the config
            self.register_buffer("intrinsics_by_episode", K.to(self._device), persistent=False)

    @property
    def _device(self) -> torch.device:
        return self.model.action_out_proj.weight.device

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """With depth, always strict, except that weights without the depth encoder (the pi0 base, an RGB pi0_iphumi
        checkpoint) may lack exactly the encoder's keys: the encoder then starts from the SigLIP and projector just
        loaded, its projector at zero.

        pi0's from_pretrained turns any loading error into a printed warning, so the outcome is also kept for
        from_pretrained to check.
        """
        if self.config.depth_mode == "none":
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        has_encoder = any(k.startswith(ENCODER_KEYS) for k in state_dict)
        result = super().load_state_dict(state_dict, strict=False, assign=assign)
        missing = [k for k in result.missing_keys if has_encoder or not k.startswith(ENCODER_KEYS)]
        self._load_problems = (missing, list(result.unexpected_keys))
        if missing or result.unexpected_keys:
            raise RuntimeError(f"pi0_iphumi depth weights: missing keys {missing[:5]} ({len(missing)}), "
                               f"unexpected keys {result.unexpected_keys[:5]} ({len(result.unexpected_keys)})")
        if not has_encoder:
            self.model.pointmap_encoder.start_from(self.model.paligemma_with_expert.paligemma.model)
            print("Depth encoder not in these weights: started from their SigLIP and projector (projector at zero)")
        return type(result)(missing_keys=[], unexpected_keys=[])

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, **kwargs):
        # LeRobot's pi0 returns an untrained model, with only a printed note, when it cannot fetch the weights.
        cached_file(pretrained_name_or_path, "model.safetensors", revision=kwargs.get("revision"),
                    token=kwargs.get("token"), cache_dir=kwargs.get("cache_dir"),
                    local_files_only=kwargs.get("local_files_only", False))
        policy = super().from_pretrained(pretrained_name_or_path, **kwargs)
        if policy.config.depth_mode != "none":
            problems = policy.__dict__.pop("_load_problems", None)
            if problems is None:
                raise RuntimeError(f"pi0_iphumi depth: the weights of {pretrained_name_or_path} were not loaded")
            missing, unexpected = problems
            if missing or unexpected:
                raise RuntimeError(f"pi0_iphumi depth: {pretrained_name_or_path} does not fit the model: "
                                   f"missing keys {missing[:5]} ({len(missing)}), "
                                   f"unexpected keys {unexpected[:5]} ({len(unexpected)})")
        return policy

    @contextmanager
    def _depth_handed_over(self, batch: dict[str, Tensor]):
        if self.config.depth_mode == "none":
            yield
            return
        depth, valid, intrinsics = self._collect_depth_batch(batch)
        self.model.depth_input = (depth.to(self._device), valid.to(self._device), intrinsics)
        try:
            yield
        finally:
            self.model.depth_input = None

    def forward(self, batch: dict[str, Tensor], reduction: str = "mean"):
        with self._depth_handed_over(batch):
            return super().forward(batch, reduction)

    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        with self._depth_handed_over(batch):
            return super().predict_action_chunk(batch, **kwargs)
