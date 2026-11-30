"""Depth image -> point map in the gripper (TCP) frame. Pure torch; shared by depth conditions A and B."""
from __future__ import annotations

import torch
from torch import Tensor


def depth_to_pointmap(depth: Tensor, intrinsics: Tensor, tcp_from_arkit: Tensor) -> Tensor:
    """Back-project a depth image and express every pixel's 3D point in the TCP frame.

    depth           (B, 1, H, W)  metres along the camera's optical axis (ARKit sceneDepth)
    intrinsics      (4,) or (B, 4)  fx, fy, cx, cy at the depth resolution (meta/iphumi.json "K_depth")
    tcp_from_arkit  (4, 4)  inverse of tcp_pose_in_arkit_frame
    returns         (B, 3, H, W)  x, y, z in metres, TCP frame
    """
    B, _, H, W = depth.shape
    fx, fy, cx, cy = intrinsics.to(depth).reshape(-1, 4, 1, 1).unbind(1)  # each (1 or B, 1, 1)
    u = torch.arange(W, device=depth.device, dtype=depth.dtype).view(1, 1, W)
    v = torch.arange(H, device=depth.device, dtype=depth.dtype).view(1, H, 1)
    z = depth[:, 0]
    # pinhole frame (x right, y down, z forward) ...
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    # ... to the ARKit camera frame (x right, y up, z backward), which tcp_pose_in_arkit_frame is written in
    p_arkit = torch.stack([x, -y, -z], dim=1)  # (B, 3, H, W)
    R, t = tcp_from_arkit[:3, :3].to(depth), tcp_from_arkit[:3, 3].to(depth)
    return torch.einsum("ij,bjhw->bihw", R, p_arkit) + t.view(1, 3, 1, 1)