"""Pose math shared by the converter, stats, processor steps, eval and deployment.

Conventions (keep docs/conventions.md in sync):
- A pose is a 4x4 homogeneous transform T = [[R, p], [0, 1]] that maps TCP-frame points
  into the ARKit world frame (iPhUMI's ``tcp_pose`` / UMI's ``eef`` pose).
- 6D rotation = the first two ROWS of R (UMI / pytorch3d convention):
  [R00, R01, R02, R10, R11, R12].
- pose9  = [p (3), R row 0 (3), R row 1 (3)]
- pose10 = pose9 + [gripper width: iPhUMI's opening from fully closed, see data/convert.py]
All functions are batched over leading dimensions and use numpy.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def pos_rotvec_to_mat(pos: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    """(..., 3) position + (..., 3) axis-angle -> (..., 4, 4) pose."""
    pos = np.asarray(pos, dtype=np.float64)
    rotvec = np.asarray(rotvec, dtype=np.float64)
    batch = pos.shape[:-1]
    T = np.zeros(batch + (4, 4), dtype=np.float64)
    T[..., :3, :3] = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(batch + (3, 3))
    T[..., :3, 3] = pos
    T[..., 3, 3] = 1.0
    return T


def invert(T: np.ndarray) -> np.ndarray:
    """Inverse of an SE(3) pose: [[R^T, -R^T p], [0, 1]]."""
    R = T[..., :3, :3]
    p = T[..., :3, 3]
    Rt = np.swapaxes(R, -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, p)
    out[..., 3, 3] = 1.0
    return out


def relative(T_ref: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Pose T expressed in the frame of T_ref: T_ref^{-1} T."""
    return invert(T_ref) @ T


def mat_to_pose9(T: np.ndarray) -> np.ndarray:
    """(..., 4, 4) -> (..., 9) = [p, R row 0, R row 1]."""
    return np.concatenate([T[..., :3, 3], T[..., 0, :3], T[..., 1, :3]], axis=-1)


def pose9_to_mat(pose9: np.ndarray) -> np.ndarray:
    """(..., 9) -> (..., 4, 4). Re-orthonormalizes the two rows with Gram-Schmidt."""
    pose9 = np.asarray(pose9, dtype=np.float64)
    a, b = pose9[..., 3:6], pose9[..., 6:9]
    r0 = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - np.sum(r0 * b, axis=-1, keepdims=True) * r0
    r1 = b / np.linalg.norm(b, axis=-1, keepdims=True)
    r2 = np.cross(r0, r1)  # rows of a rotation matrix satisfy r0 x r1 = r2
    T = np.zeros(pose9.shape[:-1] + (4, 4), dtype=np.float64)
    T[..., 0, :3], T[..., 1, :3], T[..., 2, :3] = r0, r1, r2
    T[..., :3, 3] = pose9[..., :3]
    T[..., 3, 3] = 1.0
    return T


def pose10(T: np.ndarray, width: np.ndarray) -> np.ndarray:
    """(..., 4, 4) pose + (...,) or (..., 1) width -> (..., 10) float32."""
    width = np.asarray(width, dtype=np.float64).reshape(T.shape[:-2] + (1,))
    return np.concatenate([mat_to_pose9(T), width], axis=-1).astype(np.float32)

def relative_chunk(chunk: np.ndarray) -> np.ndarray:
    """(..., H, 10) chunk of absolute pose10 -> (..., H, 10) relative to the chunk's first step.

    Step k becomes A_k = T_0^{-1} T_k (as pose9); the width stays absolute. A_0 is the identity
    [0,0,0, 1,0,0, 0,1,0]. Used by stats.py, the processor step and the open-loop eval.
    """
    chunk = np.asarray(chunk, dtype=np.float64)
    T = pose9_to_mat(chunk[..., :9])  # (..., H, 4, 4)
    rel = relative(T[..., :1, :, :], T)  # T_0 broadcast over the H steps
    return np.concatenate([mat_to_pose9(rel), chunk[..., 9:10]], axis=-1).astype(np.float32)
