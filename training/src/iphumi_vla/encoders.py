"""Depth encoders: a trainable copy of the model's own RGB vision encoder + projector, fed with a point map.

PointMapEncoder is Evo-1's (InternVL), SiglipPointMapEncoder pi0's (PaliGemma). Both see the same point-map picture.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from iphumi_vla.depth import depth_to_pointmap


def pixel_shuffle(x: Tensor, scale: float) -> Tensor:
    """InternVL's token downsampling: (B, G, G, C) -> (B, G*scale, G*scale, C/scale^2). Same steps as transformers."""
    b, w, h, c = x.shape
    x = x.view(b, w, int(h * scale), int(c / scale))
    x = x.permute(0, 2, 1, 3).contiguous()
    x = x.view(b, int(h * scale), int(w * scale), int(c / (scale * scale)))
    return x.permute(0, 2, 1, 3).contiguous()


class PointMapPicture(nn.Module):
    """The point-map picture: depth -> gripper-frame xyz in units of `scale` metres, letterboxed like the RGB frame.

    Pixels without valid depth and the letterbox padding hold a learned xyz value (mask_token, starts at 0).
    """

    def _init_pointmap(self, intrinsics: list[float], tcp_pose_in_arkit_frame: list[float], image_size: int,
                       scale: float) -> None:
        self.mask_token = nn.Parameter(torch.zeros(3))  # learned xyz value for pixels with no valid depth
        self.image_size = image_size
        self.scale = scale
        T = torch.tensor(tcp_pose_in_arkit_frame, dtype=torch.float32).reshape(4, 4)
        self.register_buffer("intrinsics", torch.tensor(intrinsics, dtype=torch.float32))
        self.register_buffer("tcp_from_arkit", torch.linalg.inv(T))

    def pointmap_image(self, depth: Tensor, valid: Tensor, intrinsics: Tensor | None = None) -> Tensor:
        """(B, 3, S, S) point map, letterboxed exactly like iPhUMI letterboxes the RGB frame.

        intrinsics: (B, 4) fx, fy, cx, cy per image; None uses the single set given at construction.
        """
        K = self.intrinsics if intrinsics is None else intrinsics
        xyz = depth_to_pointmap(depth, K, self.tcp_from_arkit) / self.scale
        mask = self.mask_token.to(xyz.dtype).view(1, 3, 1, 1)
        xyz = torch.where(valid, xyz, mask)
        # pad to a centred square with the mask token, then nearest-neighbour resize (no blending across depth edges)
        B, _, H, W = xyz.shape
        size = max(H, W)
        top, left = (size - H) // 2, (size - W) // 2
        canvas = mask.expand(B, 3, size, size).clone()
        canvas[:, :, top : top + H, left : left + W] = xyz
        return F.interpolate(canvas, size=(self.image_size, self.image_size), mode="nearest")


class PointMapEncoder(PointMapPicture):
    """depth (B, 1, H, W) + valid mask -> (B, 256, 896) tokens on the same 16x16 grid as the RGB image tokens.

    The output layer starts at zero, so at step 0 the policy is exactly the RGB model.
    """

    def __init__(
        self,
        vlm: nn.Module,                       # InternVLModel (policy.model.embedder.model); only copied, not kept
        intrinsics: list[float],              # fx, fy, cx, cy at the depth resolution
        tcp_pose_in_arkit_frame: list[float], # 4x4, row by row (16 numbers)
        image_size: int = 448,
        scale: float = 0.5,                   # metres per input unit: 0.5 m -> 1.0
    ):
        super().__init__()
        # trainable float32 copies of the RGB vision encoder and projector, starting from the pretrained weights
        self.vision_tower = copy.deepcopy(vlm.vision_tower).float()
        self.projector = copy.deepcopy(vlm.multi_modal_projector).float()
        self.requires_grad_(True)
        nn.init.zeros_(self.projector.linear_2.weight)
        nn.init.zeros_(self.projector.linear_2.bias)

        self._init_pointmap(intrinsics, tcp_pose_in_arkit_frame, image_size, scale)
        self.downsample_ratio = float(vlm.config.downsample_ratio)

    def forward(self, depth: Tensor, valid: Tensor, intrinsics: Tensor | None = None) -> Tensor:
        x = self.pointmap_image(depth, valid, intrinsics)
        feats = self.vision_tower(pixel_values=x, return_dict=True).last_hidden_state[:, 1:, :]  # drop CLS
        B, N, C = feats.shape
        G = int(N**0.5)
        feats = pixel_shuffle(feats.reshape(B, G, G, C), self.downsample_ratio)
        return self.projector(feats.reshape(B, -1, feats.shape[-1]))


class SiglipPointMapEncoder(PointMapPicture):
    """pi0's: depth (B, 1, H, W) + valid mask -> (B, 256, 2048) tokens on the 16x16 grid of pi0's image tokens.

    A trainable float32 copy of PaliGemma's SigLIP and of its projector (one linear layer, which starts at zero, so
    at step 0 the policy is exactly the RGB pi0). SigLIP has no summary token and pi0 merges no patches: its 16x16
    patches at 224 are the tokens.
    """

    def __init__(
        self,
        paligemma: nn.Module,                 # PaliGemmaModel (paligemma_with_expert.paligemma.model); only copied
        intrinsics: list[float],              # fx, fy, cx, cy at the depth resolution
        tcp_pose_in_arkit_frame: list[float], # 4x4, row by row (16 numbers)
        image_size: int = 224,
        scale: float = 0.5,                   # metres per input unit: 0.5 m -> 1.0
    ):
        super().__init__()
        self.vision_tower = copy.deepcopy(paligemma.vision_tower).float()
        self.projector = copy.deepcopy(paligemma.multi_modal_projector).float()
        self.requires_grad_(True)
        nn.init.zeros_(self.projector.linear.weight)
        nn.init.zeros_(self.projector.linear.bias)
        self._init_pointmap(intrinsics, tcp_pose_in_arkit_frame, image_size, scale)

    @torch.no_grad()
    def start_from(self, paligemma: nn.Module) -> None:
        """Copy in the (loaded) SigLIP and projector weights, then zero the projector and the no-depth value."""
        self.vision_tower.load_state_dict(paligemma.vision_tower.state_dict())
        self.projector.load_state_dict(paligemma.multi_modal_projector.state_dict())
        nn.init.zeros_(self.projector.linear.weight)
        nn.init.zeros_(self.projector.linear.bias)
        nn.init.zeros_(self.mask_token)

    def forward(self, depth: Tensor, valid: Tensor, intrinsics: Tensor | None = None, autocast: bool = False) -> Tensor:
        """autocast: run in bfloat16 on the GPU, as pi0 runs its own SigLIP at bfloat16 inference."""
        x = self.pointmap_image(depth, valid, intrinsics)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            return self.projector(self.vision_tower(x).last_hidden_state)
