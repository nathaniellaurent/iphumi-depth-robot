from contextlib import nullcontext
from pathlib import Path

import torch
from huggingface_hub.constants import SAFETENSORS_SINGLE_FILE
from lerobot.policies.evo1.internvl3_embedder import IMAGENET_MEAN, IMAGENET_STD, _batched_pixel_values
from lerobot.policies.evo1.modeling_evo1 import Evo1Policy
from lerobot.utils.constants import PRETRAINED_MODEL_DIR, PRETRAINED_MODEL_EMA_DIR
from torch import Tensor
from transformers import InternVLModel

from iphumi_vla.encoders import PointMapEncoder

from .configuration_evo1_depth import Evo1DepthConfig

DEPTH_MODES = ("none", "pointmap")


def averaged_weights_dir(path: str | Path) -> str | Path:
    """checkpoints/<step>/pretrained_model -> its sibling pretrained_model_ema, when it exists.

    lerobot-train with --ema.type writes the averaged weights there (pretrained_model keeps the live ones).
    Any other path, including a pretrained_model folder without that sibling, is returned unchanged.
    """
    p = Path(path)
    ema = p.parent / PRETRAINED_MODEL_EMA_DIR
    if p.name == PRETRAINED_MODEL_DIR and (ema / SAFETENSORS_SINGLE_FILE).is_file():
        return ema
    return path


class DepthBatchMixin:
    """Depth, valid-pixel mask and camera numbers from a batch. Shared by evo1_depth and pi0_iphumi.

    Needs config.depth_key / depth_min / depth_max / depth_intrinsics_by_episode, self._device and, with per-episode
    intrinsics, the intrinsics_by_episode buffer.
    """

    def _collect_depth_batch(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor | None]:
        """Depth (B, 1, H, W) in metres as float32, a bool mask of valid pixels, and (B, 4) intrinsics."""
        key = self.config.depth_key
        if key not in batch:
            raise ValueError(f"depth_mode={self.config.depth_mode!r} needs '{key}' in the batch.")
        depth = batch[key]
        if depth.dim() == 3:
            depth = depth.unsqueeze(0)
        elif depth.dim() == 5:
            depth = depth[:, -1]
        elif depth.dim() != 4:
            raise ValueError(f"Unsupported depth shape {tuple(depth.shape)}; expected (B, 1, H, W).")
        depth = depth.float()
        # values outside the dataset's quantization range were clamped onto its edges: exclude them
        valid = (depth > self.config.depth_min + 1e-3) & (depth < self.config.depth_max - 1e-3)
        return depth, valid, self._batch_intrinsics(batch, depth.shape[0])

    def _batch_intrinsics(self, batch: dict[str, Tensor], B: int) -> Tensor | None:
        """(B, 4) fx, fy, cx, cy per sample; None means the single config.depth_intrinsics."""
        if "depth_intrinsics" in batch:  # live camera values, from the deploy client
            K = torch.as_tensor(batch["depth_intrinsics"], dtype=torch.float32, device=self._device).reshape(-1, 4)
        elif self.config.depth_intrinsics_by_episode is not None:
            if "episode_index" not in batch:
                raise ValueError("depth_intrinsics_by_episode is set but the batch has no episode_index.")
            ep = torch.as_tensor(batch["episode_index"], device=self._device).long().reshape(-1)
            if int(ep.max()) >= self.intrinsics_by_episode.shape[0]:
                raise ValueError(f"episode_index {int(ep.max())} has no entry in depth_intrinsics_by_episode.")
            K = self.intrinsics_by_episode[ep]
        else:
            return None
        if K.shape[0] != B:
            raise ValueError(f"{K.shape[0]} sets of intrinsics for a batch of {B} depth images.")
        return K


class Evo1DepthPolicy(DepthBatchMixin, Evo1Policy):
    config_class = Evo1DepthConfig
    name = "evo1_depth"

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, **kwargs):
        """Evaluation and rollout (05, 06) get the averaged weights when the checkpoint has them.

        lerobot-train also loads through here (stage 2's start, a resume), always passing dataset_meta: it must
        keep the live weights, because a resume continues them and restores the average separately.
        """
        if "dataset_meta" not in kwargs:
            ema = averaged_weights_dir(pretrained_name_or_path)
            if ema != pretrained_name_or_path:
                print(f"Loading the averaged (EMA) weights from {ema}")
                pretrained_name_or_path = ema
        return super().from_pretrained(pretrained_name_or_path, **kwargs)

    def __init__(self, config: Evo1DepthConfig, **kwargs):
        if config.depth_mode not in DEPTH_MODES:
            raise NotImplementedError(f"depth_mode={config.depth_mode!r} is not implemented yet")
        super().__init__(config, **kwargs)

        # Evo-1 only offers flash_attention_2 (needs the flash-attn package) or eager.
        # When it fell back to eager, use PyTorch's built-in fused attention (SDPA) instead.
        vlm = self.model.embedder.model
        if vlm.config._attn_implementation == "eager":
            vlm.set_attn_implementation("sdpa")

        if config.depth_mode == "pointmap":
            if config.depth_intrinsics is None or config.tcp_pose_in_arkit_frame is None:
                raise ValueError("depth_mode='pointmap' needs depth_intrinsics and tcp_pose_in_arkit_frame (meta/iphumi.json).")
            # lives on the policy, not inside self.model.embedder, so Evo-1's freezing does not touch it
            self.pointmap_encoder = PointMapEncoder(
                vlm,
                config.depth_intrinsics,
                config.tcp_pose_in_arkit_frame,
                image_size=self.model.embedder.image_size,
                scale=config.pointmap_scale,
            ).to(self._device)
            if config.depth_intrinsics_by_episode is not None:
                K = torch.tensor(config.depth_intrinsics_by_episode, dtype=torch.float32)
                if K.dim() != 2 or K.shape[1] != 4:
                    raise ValueError(f"depth_intrinsics_by_episode must be (episodes, 4), got {tuple(K.shape)}")
                # not saved in the weights: it is rebuilt from the config
                self.register_buffer("intrinsics_by_episode", K.to(self._device), persistent=False)

    def _compute_fused_tokens(self, prompts: list[str], image_batches, image_masks):
        if self.config.depth_mode != "pointmap":
            return super()._compute_fused_tokens(prompts, image_batches, image_masks)

        emb = self.model.embedder
        vlm: InternVLModel = emb.model
        B, V = image_masks.shape

        # RGB -> pixel_values, exactly as Evo-1 does it
        mean = torch.tensor(IMAGENET_MEAN, device=emb.device, dtype=emb.model_dtype)
        std = torch.tensor(IMAGENET_STD, device=emb.device, dtype=emb.model_dtype)
        pixel_values = _batched_pixel_values(image_batches, V, emb.image_size, mean, std, emb.model_dtype, emb.device)

        # prompt -> input_ids + attention_mask (absent views masked out)
        num_tiles = [[1] * V for _ in range(B)]
        text = emb._build_multimodal_prompts(num_tiles, prompts)
        tok = emb.tokenizer(list(text), return_tensors="pt", padding=True, truncation=True,
                            max_length=emb.max_text_length).to(emb.device)
        input_ids = tok["input_ids"]
        attention_mask = emb._mask_absent_image_tokens(input_ids, tok["attention_mask"], image_masks, num_tiles)

        # RGB image tokens (B*V, 256, 896).
        # stage 1: vision encoder frozen, no graph needed. stage 2: it trains, so keep the graph.
        rgb_ctx = nullcontext() if self.config.finetune_vision_model else torch.no_grad()
        with rgb_ctx:
            rgb_tok = vlm.get_image_features(pixel_values=pixel_values).pooler_output

        # point-map tokens (B, 256, 896): trainable, keeps the graph
        pm_tok = self.pointmap_encoder(*self._depth_input)

        # add point-map tokens to the wrist view (view 0) only; views 1-2 are blank padding.
        # a new tensor from cat, not an in-place +=: in stage 2 autograd still needs rgb_tok unchanged.
        n = rgb_tok.shape[1]
        img_tok = rgb_tok.view(B, V, n, -1)
        img_tok = torch.cat([img_tok[:, :1] + pm_tok.unsqueeze(1).to(img_tok.dtype), img_tok[:, 1:]], dim=1)
        img_tok = img_tok.reshape(B * V, n, -1)

        # put image tokens into the prompt embeddings at the image placeholder positions
        embeds = vlm.get_input_embeddings()(input_ids)
        mask = (input_ids == emb.img_context_token_id).unsqueeze(-1)
        embeds = embeds.masked_scatter(mask, img_tok.to(embeds.dtype))

        # language model with autograd ON: weights frozen in stage 1, gradient still flows to pm_tok
        out = vlm(inputs_embeds=embeds, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)

        # same output format as Evo-1, no detach
        fused = out.hidden_states[-1].to(device=self._device, dtype=self._compute_dtype)
        context_mask = attention_mask.to(device=self._device, dtype=torch.bool)
        return fused, context_mask

    def forward(self, batch, reduction="mean"):
        if self.config.depth_mode != "none":
            self._depth_input = self._collect_depth_batch(batch)
        return super().forward(batch, reduction)

    def predict_action_chunk(self, batch, **kwargs):
        if self.config.depth_mode != "none":
            self._depth_input = self._collect_depth_batch(batch)
        return super().predict_action_chunk(batch, **kwargs)