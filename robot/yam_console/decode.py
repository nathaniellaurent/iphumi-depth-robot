"""UMI action chunks -> YAM joint targets, with the reason any step can't be followed.

A UMI policy (and a handheld demonstration cut into windows) describes motion as gripper poses
*relative to the pose at the observation*: action i is T_rel_i = inv(T_0) @ T_i, all in the grip
frame (yam_console/handheld.py: on the centre plane between the fingers, +x towards the right
finger, +y along the fingers, +z up). Both the handheld and the arm carry that same frame, which is
what lets a demo recorded by hand play back on the arm.

Decoding a chunk on the arm, given the joints q_obs measured at the observation:

    T_grip_0  = FK(q_obs) @ X              X = the grip frame seen from the arm's IK site (constant)
    T_grip_i  = T_grip_0 @ T_rel_i         where the policy wants the grip frame at step i
    q_i       = IK(T_grip_i @ inv(X))      seeded with q_{i-1}, so neighbouring steps stay on one branch

The chunk is cut at the first step that fails: IK can't reach the pose (position or rotation
error left over), or reaches it only by jumping to another arm configuration (one joint moving
more than max_jump in a single step). From there on the arm holds the last good joints, so a
failed chunk never asks for anything the steps before it didn't.

The 10-number UMI action is [x, y, z, r6 (the first two columns of R, column-major), width]:
position in metres in the observation's grip frame, then the gripper's finger gap in metres.
(Check a real checkpoint's rotation layout before trusting it: some codebases take rows.)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from yam_console import kinematics_core as kc
from yam_console.handheld import arm_site_pose

GRIP_SITE = "grip_frame"
POS_TOL_M = 1e-3  # IK must land within 1 mm ...
ROT_TOL_RAD = np.radians(0.5)  # ... and 0.5 degrees of the requested pose
MAX_JUMP_RAD = 0.25  # one joint moving more than this between neighbouring steps = a branch flip
# Finger gap (m) at gripper command 0 and 1 on the YAM with the UMI fingers: linear in between
# (arm_gap_range measures it from the model). The handheld opens to 80 mm, so its widths always fit.
ARM_GAP_RANGE = (-0.001, 0.094)


# ------------------------------------------------------------------ the 10-number action


def rot6d_from_R(R: np.ndarray) -> np.ndarray:
    """[..., 3, 3] -> [..., 6]: the first two columns."""
    R = np.asarray(R, dtype=float)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def R_from_rot6d(r6: np.ndarray) -> np.ndarray:
    """[..., 6] -> [..., 3, 3] by Gram-Schmidt, so a slightly off network output still gives a rotation."""
    r6 = np.asarray(r6, dtype=float)
    a, b = r6[..., :3], r6[..., 3:]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - np.sum(x * b, axis=-1, keepdims=True) * x
    y = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def encode_actions(T_rel: np.ndarray, width: Optional[np.ndarray] = None) -> np.ndarray:
    """Relative poses [H,4,4] (+ finger gaps [H], metres) -> UMI actions [H,10]. No width: NaN."""
    T_rel = np.asarray(T_rel, dtype=float)
    w = np.full(len(T_rel), np.nan) if width is None else np.asarray(width, dtype=float)
    return np.concatenate([T_rel[:, :3, 3], rot6d_from_R(T_rel[:, :3, :3]), w[:, None]], axis=1)


def decode_actions(actions: np.ndarray) -> tuple:
    """UMI actions [H,10] -> (relative poses [H,4,4], widths [H] or None if the chunk has none)."""
    actions = np.asarray(actions, dtype=float)
    T = np.tile(np.eye(4), (len(actions), 1, 1))
    T[:, :3, :3] = R_from_rot6d(actions[:, 3:9])
    T[:, :3, 3] = actions[:, :3]
    w = actions[:, 9]
    return T, (None if np.all(np.isnan(w)) else w)


def relative_to_first(T_world: np.ndarray) -> np.ndarray:
    """inv(T_0) @ T_i for every i: a window of world poses as the motion from its first pose."""
    T_world = np.asarray(T_world, dtype=float)
    return np.einsum("ij,njk->nik", np.linalg.inv(T_world[0]), T_world)


# ------------------------------------------------------------------ decoding


def arm_gap_range(arm: kc.Arm) -> tuple:
    """(gap closed, gap open) in metres for this end effector, from its finger meshes."""
    from yam_console.handheld import arm_tool_points

    tp = arm_tool_points(arm, kc.home_q(arm))
    if tp is None:
        raise ValueError(f"the {arm.end_effector!r} end effector has no UMI fingers")
    return tp.finger_gap_closed, tp.finger_gap_open


def opening_for_width(widths: np.ndarray, gap_range: tuple = ARM_GAP_RANGE) -> np.ndarray:
    """Finger gaps (m) -> gripper command, 0 closed .. 1 open, clipped."""
    closed, opened = gap_range
    return np.clip((np.asarray(widths, dtype=float) - closed) / (opened - closed), 0.0, 1.0)


def grip_in_site(arm: kc.Arm) -> np.ndarray:
    """X = inv(T_site) @ T_grip: the grip frame seen from the arm's IK site. Fixed by the end effector."""
    q = kc.home_q(arm)
    arm.set_q(q)
    T_grip = arm_site_pose(arm, GRIP_SITE)
    if T_grip is None:
        raise ValueError(f"the {arm.end_effector!r} end effector has no {GRIP_SITE} site: load a UMI end effector")
    return np.linalg.inv(kc.fk_mujoco(arm, q)) @ T_grip


@dataclass
class Decoded:
    """One chunk decoded for the arm. Index i is the target for the step i after the observation."""

    joints: np.ndarray  # [H, n+1]: arm joints (rad) then gripper opening (0 closed .. 1 open)
    poses: np.ndarray  # [H,4,4] where the chunk asks the IK site to be (arm base frame)
    achieved: np.ndarray  # [H,4,4] where the joints actually put it
    ik_ok: np.ndarray  # [H] False from the first failure on (those steps hold)
    status: List[str]  # per step: "ok", "unreachable", "jump" (the failure), then "held"
    pos_err: np.ndarray  # [H] metres between requested and achieved
    rot_err: np.ndarray  # [H] radians
    solve_ms: float = 0.0
    first_fail: Optional[int] = None
    widths: Optional[np.ndarray] = None  # [H] finger gaps the chunk asked for, metres
    actions: np.ndarray = field(default_factory=lambda: np.zeros((0, 10)))  # [H,10] the UMI actions


def _rot_angle(R: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


def decode(
    arm: kc.Arm,
    q_obs: np.ndarray,
    T_rel: np.ndarray,
    widths: Optional[np.ndarray] = None,
    X: Optional[np.ndarray] = None,
    gap_range: tuple = ARM_GAP_RANGE,
    pos_tol: float = POS_TOL_M,
    rot_tol: float = ROT_TOL_RAD,
    max_jump: float = MAX_JUMP_RAD,
    max_iters: int = 100,
) -> Decoded:
    """Relative grip-frame poses [H,4,4] -> joint targets, cut and held at the first failing step.

    q_obs: the arm's joints at the observation (n, or n+1 with the gripper opening last).
    widths: finger gaps (m), mapped onto the gripper with gap_range; None holds the gripper.
    X: grip_in_site(arm), passed in to skip recomputing it for every chunk.
    """
    t0 = time.perf_counter()
    n = arm.n
    q_obs = np.asarray(q_obs, dtype=float)
    q_arm = q_obs[:n].copy()
    grip_hold = float(q_obs[n]) if len(q_obs) > n else float(arm.opening)
    X = grip_in_site(arm) if X is None else X
    T_rel = np.asarray(T_rel, dtype=float)
    H = len(T_rel)

    T_site_obs = kc.fk(arm, q_arm)
    # T_site_i = T_site_obs @ X @ T_rel_i @ inv(X)
    poses = np.einsum("ij,njk,kl->nil", T_site_obs @ X, T_rel, np.linalg.inv(X))
    gripper = np.full(H, grip_hold) if widths is None else opening_for_width(widths, gap_range)

    joints = np.zeros((H, n + 1))
    achieved = np.zeros((H, 4, 4))
    ik_ok = np.zeros(H, dtype=bool)
    status: List[str] = []
    pos_err, rot_err = np.zeros(H), np.zeros(H)
    first_fail = None
    q_prev = q_arm
    for i in range(H):
        if first_fail is None:
            trace = kc.solve_ik_trace(arm, poses[i], q_prev, max_iters=max_iters)
            q = trace.q_final
            T = kc.fk(arm, q)
            pe = float(np.linalg.norm(T[:3, 3] - poses[i][:3, 3]))
            re = _rot_angle(T[:3, :3].T @ poses[i][:3, :3])
            if pe > pos_tol or re > rot_tol:
                first_fail, why = i, "unreachable"
            elif np.max(np.abs(q - q_prev)) > max_jump:
                first_fail, why = i, "jump"
            if first_fail is None:
                q_prev = q
                joints[i, :n], joints[i, n] = q, gripper[i]
                achieved[i], ik_ok[i] = T, True
                pos_err[i], rot_err[i] = pe, re
                status.append("ok")
                continue
            status.append(why)
        else:
            status.append("held")
        # Hold: the last good joints and gripper (the observation's if step 0 failed).
        joints[i, :n] = q_prev
        joints[i, n] = joints[i - 1, n] if i > 0 else grip_hold
        achieved[i] = kc.fk(arm, q_prev)
        pos_err[i] = float(np.linalg.norm(achieved[i][:3, 3] - poses[i][:3, 3]))
        rot_err[i] = _rot_angle(achieved[i][:3, :3].T @ poses[i][:3, :3])

    return Decoded(
        joints=joints, poses=poses, achieved=achieved, ik_ok=ik_ok, status=status, pos_err=pos_err,
        rot_err=rot_err, solve_ms=(time.perf_counter() - t0) * 1000, first_fail=first_fail,
        widths=None if widths is None else np.asarray(widths, dtype=float), actions=encode_actions(T_rel, widths),
    )
