"""Open-loop metrics: a predicted action chunk against the recorded one. Pure numpy, no LeRobot.

Both chunks are (..., H, 10) pose10 = [p (3), R row 0 (3), R row 1 (3), width (1)], relative to the anchor
frame t (step k holds A_k = T_t^{-1} T_{t+k}, width absolute), in metres. That is the output of
geometry.relative_chunk for the recording and of the policy's postprocessor for the prediction.
"""
from __future__ import annotations

import numpy as np

from iphumi_vla.geometry import pose9_to_mat


def chunk_errors(pred: np.ndarray, target: np.ndarray) -> dict[str, np.ndarray]:
    """Per-step errors between two relative chunks of the same shape (..., H, 10).

    pos_cm    (..., H)     ||p_pred - p_true||
    rot_deg   (..., H)     angle of R_pred^T R_true
    width_mm  (..., H)     |w_pred - w_true|
    axis_cm   (..., H, 3)  |p_pred - p_true| along x, y, z of the gripper frame at the anchor
    """
    pred, target = np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
    T_pred, T_true = pose9_to_mat(pred[..., :9]), pose9_to_mat(target[..., :9])  # re-orthonormalizes the rows
    dp = T_pred[..., :3, 3] - T_true[..., :3, 3]
    R_err = np.swapaxes(T_pred[..., :3, :3], -1, -2) @ T_true[..., :3, :3]
    cos = (np.trace(R_err, axis1=-2, axis2=-1) - 1.0) / 2.0  # trace(R) = 1 + 2 cos(angle)
    return {
        "pos_cm": 100.0 * np.linalg.norm(dp, axis=-1),
        "rot_deg": np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))),  # clip: rounding can give 1 + 1e-16
        "width_mm": 1000.0 * np.abs(pred[..., 9] - target[..., 9]),
        "axis_cm": 100.0 * np.abs(dp),
    }


def stay_still(target: np.ndarray) -> np.ndarray:
    """Baseline prediction: the gripper does not move and keeps its current width.

    Every step is the identity pose [0,0,0, 1,0,0, 0,1,0] with the width of step 0. Its error is simply how far
    the hand travels in k steps, so a policy has to be clearly below it.
    """
    target = np.asarray(target, dtype=np.float64)
    out = np.zeros_like(target)
    out[..., 3], out[..., 7] = 1.0, 1.0
    out[..., 9] = target[..., :1, 9]
    return out


def horizon_curve(errors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Mean over anchors: (N, H) -> (H,), and (N, H, 3) -> (H, 3)."""
    return {name: e.mean(axis=0) for name, e in errors.items()}


def summarize(curve: dict[str, np.ndarray], n_action_steps: int) -> dict[str, dict[str, float]]:
    """Three numbers per metric: the executed steps (k < n_action_steps), the whole chunk, the last step."""
    rows = {}
    for name in ("pos_cm", "rot_deg", "width_mm"):
        c = curve[name]
        rows[name] = {"executed": float(c[:n_action_steps].mean()), "all": float(c.mean()), "last": float(c[-1])}
    return rows


def path_metrics(pred_pos: np.ndarray, path_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Timing-free comparison of one predicted chunk with the recorded path.

    pred_pos  (H, 3)  predicted positions, anchor frame, metres
    path_pos  (M, 3)  recorded positions from the anchor frame onward (path_pos[0] is the anchor = 0), same frame;
                      pass more than H points so a prediction that runs ahead of the recording still has a path

    For each predicted point, find the nearest point on the recorded path (a polyline through path_pos):
      deviation_cm  (H,)  distance to that nearest point: how far OFF the recorded path the prediction is,
                          no matter when the recording gets there
      progress_cm   (H,)  arc length along the recorded path up to that nearest point: how FAR ALONG it is

    "Stay still" scores 0 on both by construction, so compare the deviation with the timed pos_cm instead:
    small deviation + large pos_cm = right path at a different pace; large deviation = aimed at the wrong place.
    """
    pred_pos, path_pos = np.asarray(pred_pos, dtype=np.float64), np.asarray(path_pos, dtype=np.float64)
    a, ab = path_pos[:-1], np.diff(path_pos, axis=0)  # segment starts (M-1, 3) and vectors
    seg_len = np.linalg.norm(ab, axis=-1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])  # arc length at each path point
    ap = pred_pos[:, None, :] - a[None]  # (H, M-1, 3)
    t = np.clip(np.einsum("hmi,mi->hm", ap, ab) / np.maximum(seg_len**2, 1e-12), 0.0, 1.0)  # position on each segment
    dist = np.linalg.norm(ap - t[..., None] * ab[None], axis=-1)  # (H, M-1) distance to each segment
    j = dist.argmin(axis=1)
    h = np.arange(len(pred_pos))
    return 100.0 * dist[h, j], 100.0 * (cum[j] + t[h, j] * seg_len[j])
