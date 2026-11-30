"""What each panel shows, as plain data for the browser. Replaces ``panels.py``'s HTML strings.

Every function here returns JSON-ready values (lists of floats, strings, bools): the numbers in the units the
panel shows them in, matrices as nested lists, labels the frontend typesets. Formatting (decimals, signs,
heat maps, KaTeX) is the frontend's job; choosing which numbers to show stays here, next to the math.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from yam_console import kinematics_core as kc

JOINT_LABELS = ["J1 base", "J2 shoulder", "J3 elbow", "J4 wrist pitch", "J5 wrist yaw", "J6 wrist roll"]


def _m(M: np.ndarray) -> List[List[float]]:
    return np.asarray(M, dtype=float).round(9).tolist()


def _v(v: np.ndarray) -> List[float]:
    return np.asarray(v, dtype=float).round(9).tolist()


def jsonable(o):
    """``json.dumps(default=...)``: numpy scalars and arrays (the bridge's portal sends bools as numpy) as plain JSON."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def pose(T: np.ndarray) -> List[float]:
    """``[x, y, z, qw, qx, qy, qz]`` of a 4×4 transform: how the 3D scene places things."""
    return _v(np.r_[T[:3, 3], kc.R_to_quat(T[:3, :3])])


def arm_meta(arm: kc.Arm) -> dict:
    """The parts of the model the controls need: joint names and limits (degrees)."""
    return {
        "n": arm.n,
        "joints": [
            {"label": JOINT_LABELS[i] if i < len(JOINT_LABELS) else arm.joint_names[i],
             "lower": float(np.degrees(arm.lower[i])), "upper": float(np.degrees(arm.upper[i]))}
            for i in range(arm.n)
        ],
        "site": arm.site_name,
        "end_effector": arm.end_effector,
    }


def grasp_point_note(arm: kc.Arm) -> str:
    """Which physical point FK reports."""
    if arm.site_name != "grasp_site":
        return f"The point tracked is the model's {arm.site_name} site."
    if arm.end_effector == "stock":
        return "The point tracked is the grasp point: midway between the far ends of the two stock fingertips."
    return (
        "The point tracked is the grasp point: midway between the far ends of the two TPU fingers, "
        f"{arm.fingertip_reach * 1e3:.1f} mm further out than on the stock gripper."
    )


def _joint_index(arm: kc.Arm, c: kc.ChainLink) -> Optional[int]:
    return arm.joint_names.index(c.name) if c.name in arm.joint_names else None


def fk(arm: kc.Arm, chain: List[kc.ChainLink], selected: str, mujoco_gap: float) -> dict:
    """The FK tab: grasp pose, its transform, the chain table, and the selected link's matrices."""
    T = chain[-1].T_world
    out = {
        "grasp_note": grasp_point_note(arm),
        "position_mm": _v(T[:3, 3] * 1e3),
        "rpy_deg": _v(np.degrees(kc.R_to_rpy(T[:3, :3]))),
        "T": _m(T),
        "mujoco_gap_m": float(mujoco_gap),
        "links": [c.name for c in chain],
        "selected": selected,
        "chain": [
            {
                "name": c.name,
                "joint": _joint_index(arm, c),
                "angle_deg": None if c.axis is None else float(np.degrees(c.angle)),
                "position_mm": _v(c.T_world[:3, 3] * 1e3),
            }
            for c in chain
        ],
        "link": None,
    }
    link = next((c for c in chain if c.name == selected), None)
    if link is not None:
        out["link"] = {
            "name": link.name,
            "joint": _joint_index(arm, link),
            "axis": None if link.axis is None else _v(link.axis),
            "angle_deg": float(np.degrees(link.angle)),
            "T_fixed": _m(link.T_fixed),
            "T_joint": None if link.axis is None else _m(link.T_joint),
            "T_local": None if link.axis is None else _m(link.T_local),
            "T_world": _m(link.T_world),
        }
    return out


# -------------------------------------------------------------------- IK


def _rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    cos = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def ik(arm: kc.Arm, trace: kc.IKTrace, idx: int, goal: np.ndarray, q: np.ndarray, playing: bool) -> dict:
    """The IK tab: the solve's outcome, the goal, and iteration ``idx`` in full."""
    step = trace.steps[idx]
    last = trace.steps[-1]
    goal_moved = trace.target is None or bool(np.abs(trace.target - goal).max() > 1e-9)
    arm_moved = bool(np.abs(step.q - q).max() > 1e-9)
    e = step.error
    has_step = idx < len(trace.steps) - 1
    return {
        "converged": bool(trace.converged),
        "iterations": trace.iterations,
        "solve_ms": float(trace.solve_ms),
        "gain": float(trace.gain),
        "max_iters": int(trace.max_iters),
        "final_pos_err_mm": float(last.pos_err * 1e3),
        "final_rot_err_deg": float(np.degrees(last.rot_err)),
        "stale": "goal" if goal_moved else ("arm" if arm_moved and not playing else None),
        "goal_position_mm": _v(goal[:3, 3] * 1e3),
        "goal_rpy_deg": _v(np.degrees(kc.R_to_rpy(goal[:3, :3]))),
        "idx": idx,
        "playing": playing,
        "plot": {
            "pos_err_mm": _v([s.pos_err * 1e3 for s in trace.steps]),
            "rot_err_deg": _v([np.degrees(s.rot_err) for s in trace.steps]),
        },
        "step": {
            "error_mm": _v(e[:3] * 1e3),
            "error_deg": _v(np.degrees(e[3:])),
            "pos_err_mm": float(step.pos_err * 1e3),
            "rot_err_deg": float(np.degrees(step.rot_err)),
            "J": _m(step.J),
            "mu": float(step.mu),
            "dq_deg": _v(np.degrees(step.dq)) if has_step else None,
            "dq_free_deg": _v(np.degrees(step.dq_free)) if has_step and step.limits_active else None,
            "limits_active": bool(step.limits_active),
            "at_limit": [JOINT_LABELS[i] for i in range(arm.n) if step.at_limit[i]] if has_step else [],
        },
    }


# -------------------------------------------------------------- Jacobian


def jacobian(s: kc.JacobianSummary) -> dict:
    w = s.weakest_direction
    return {
        "J": _m(s.J),
        "singular_values": _v(s.singular_values),
        "condition": float(s.condition),
        "manipulability": float(s.manipulability),
        "weakest_v": _v(w[:3]),
        "weakest_w": _v(w[3:]),
    }


# -------------------------------------------------------------- Dynamics


def dynamics(arm: kc.Arm, tau_arm: np.ndarray, tau_total: np.ndarray, payload: float, M: np.ndarray) -> dict:
    masses = kc.link_masses(arm)
    return {
        "tau_total": _v(tau_total),
        "tau_payload": _v(tau_total - tau_arm) if payload > 0 else None,
        "payload_kg": float(payload),
        "full_scale": float(max(10.0, np.abs(tau_total).max())),
        "M": _m(M),
        "link_masses": [{"name": n, "kg": float(m)} for n, m in masses],
        "total_kg": float(sum(m for _, m in masses)),
        "added_parts": [{"name": p.name, "g": float(p.mass_kg * 1e3), "source": p.source} for p in arm.added_parts],
    }


# -------------------------------------------------------------- Handheld


def handheld(arm_points, hand_points, urdf_name: str) -> dict:
    """Tool points on the arm against the handheld, in the grip frame. ``None`` points: no phone on the arm."""
    if arm_points is None or hand_points is None:
        return {"available": False}
    cam_gap = float(np.linalg.norm(arm_points.camera - hand_points.camera)) * 1e3
    cam_turn = _rot_err_deg(arm_points.camera_R, hand_points.camera_R)
    tip_diff = (arm_points.fingertip - hand_points.fingertip) * 1e3
    tip_gap = float(np.linalg.norm(tip_diff))
    mm = lambda v: _v(np.asarray(v) * 1e3)  # noqa: E731
    return {
        "available": True,
        "urdf": urdf_name,
        "rows": [
            {"label": "Camera lens", "unit": "mm", "hand": mm(hand_points.camera), "arm": mm(arm_points.camera),
             "off": cam_gap, "tolerance": 0.01, "off_unit": "mm"},
            {"label": "Camera pitched down", "unit": "°", "hand": [hand_points.camera_pitch_down_deg],
             "arm": [arm_points.camera_pitch_down_deg], "off": cam_turn, "tolerance": 0.01, "off_unit": "°"},
            {"label": "Fingertip point", "unit": "mm", "hand": mm(hand_points.fingertip), "arm": mm(arm_points.fingertip),
             "off": tip_gap, "tolerance": 0.05, "off_unit": "mm"},
            {"label": "Finger gap, fully open", "unit": "mm", "hand": [hand_points.finger_gap_open * 1e3],
             "arm": [arm_points.finger_gap_open * 1e3], "off": None},
            {"label": "Finger gap, fully closed", "unit": "mm", "hand": [hand_points.finger_gap_closed * 1e3],
             "arm": [arm_points.finger_gap_closed * 1e3], "off": None},
            {"label": "Finger gap, now", "unit": "mm", "hand": [hand_points.finger_gap * 1e3],
             "arm": [arm_points.finger_gap * 1e3], "off": None},
        ],
        "tip_short_mm": float(abs(tip_diff[1])) if tip_gap > 0.05 else None,
        "tip_is_short": bool(tip_diff[1] < 0),
    }


# ------------------------------------------------------------------ Code


def _vec(v, fmt: str) -> str:
    return "[" + ", ".join(fmt.format(x) for x in v) + "]"


def code_live(arm: kc.Arm, q: np.ndarray, goal: np.ndarray, trace: kc.IKTrace) -> str:
    """The equivalent i2rt calls, with the current numbers filled in."""
    T = kc.fk(arm, q)
    q_final = trace.q_final if trace.q_final is not None else q
    return (
        "from i2rt.robots.kinematics import Kinematics\n"
        f'kin = Kinematics(xml_path, "{arm.site_name}")\n\n'
        f"q = np.array({_vec(q, '{:.3f}')})\n"
        "T = kin.fk(q)\n"
        f"# T[:3, 3] -> {_vec(T[:3, 3], '{:.3f}')}  (metres)\n\n"
        f"goal[:3, 3] = {_vec(goal[:3, 3], '{:.3f}')}\n"
        f'ok, q_sol = kin.ik(goal, "{arm.site_name}", init_q=q)\n'
        f"# last solve: ok={trace.converged}, {trace.iterations} iterations\n"
        f"# q_sol -> {_vec(q_final, '{:.3f}')}"
    )


# ------------------------------------------------------------------- Arm

# What i2rt runs a YAM v1 with (i2rt/robots/config/yam_v1.yml), used until a bridge reports its own.
YAM_V1_GAINS = {
    "kp": [80.0, 80.0, 80.0, 10.0, 10.0, 10.0],
    "kd": [5.0, 5.0, 5.0, 1.5, 1.5, 1.5],
    "gravity_comp_factor": [1.0, 1.1, 1.1, 1.2, 1.0, 1.0],
}
ERROR_WARN_DEG = 2.0  # a joint further than this from its aim shows amber
ERROR_WARN_GRIP = 0.05  # gripper, as a fraction of its range


def arm(s, ghost: np.ndarray, plan, n_arm: int) -> dict:
    """The Arm panel. ``s`` is an ``arm_link.LinkState``; ``ghost`` the edited pose in bridge units (radians, then
    the gripper 0..1); ``plan`` is ``ArmLink.plan(...)`` or None. Angles go out in degrees, the gripper in %."""
    measured = s.joint_pos if (s.connected and s.joint_pos is not None) else None
    n = len(ghost)

    def value(i: int, v: float) -> float:
        return float(v * 100) if i >= n_arm else float(np.degrees(v))

    joints = []
    for i in range(n):
        grip = i >= n_arm
        m = None if measured is None or i >= len(measured) else float(measured[i])
        err = None if m is None else float(ghost[i] - m)
        move = None
        if plan is not None and i < len(plan[2]):
            move = value(i, plan[2][i]) if abs(plan[2][i]) > 1e-4 else 0.0
        joints.append({
            "label": "Gripper" if grip else JOINT_LABELS[i],
            "gripper": grip,
            "aim": value(i, ghost[i]),
            "arm": None if m is None else value(i, m),
            "error": None if err is None else value(i, err),
            "error_big": err is not None and abs(err) > (ERROR_WARN_GRIP if grip else np.radians(ERROR_WARN_DEG)),
            "move": move,
        })

    if s.connected and not s.robot_ok:
        message = {"text": f"Robot stopped: {s.fault or 'the motor loop is not running'}. Fix the cause (power, the "
                           "motor's cable), then restart the bridge (Bridge tab).", "level": "fault"}
    else:
        text = s.error if (s.error and not s.message) else s.message
        level = "fault" if (s.error and text == s.error) else s.message_level
        if not s.connected and not s.error:
            text, level = "Not connected. Sliders and IK move the model only.", "dim"
        message = {"text": text, "level": level} if text else None

    planned = None
    if plan is not None:
        moving = bool(np.abs(plan[2]).max() > 1e-4)
        planned = {
            "duration_s": float(plan[1]) if moving else 0.0,
            "largest_deg": float(np.degrees(np.abs(plan[2][:n_arm]).max())) if moving else 0.0,
            "at_ghost": not moving,
        }
    return {
        "connected": bool(s.connected),
        "sim": s.sim if s.connected else None,
        "channel": (s.info or {}).get("channel") if s.connected else None,
        "armed": bool(s.armed),
        "moving": bool(s.moving),
        "robot_ok": bool(s.robot_ok),
        "foreign_plan": bool(s.foreign_plan),
        "step": int(s.step),
        "rtt_ms": float(s.rtt_ms),
        "error": s.error,
        "host": s.host,
        "message": message,
        "joints": joints,
        "plan": planned,
    }


def control(kp, kd, inertia, needed, applied, applied_live: bool, gains_live: bool, track,
            i2rt_model: Optional[dict] = None) -> dict:
    """How each joint closes its error: gains, damping, the gravity torque left to the PD, and the error it causes.

    Six arm joints. ``needed``: gravity torque our model says this end effector needs. ``applied``: what i2rt
    feeds forward. ``track``: live target − measured in rad, or None offline. ``i2rt_model``: the bridge's gravity
    model (variant + payload) when it replaced i2rt's, else None.
    """
    kp, kd, inertia = np.asarray(kp, float), np.asarray(kd, float), np.asarray(inertia, float)
    short = np.asarray(needed, float) - np.asarray(applied, float)
    pred = short / kp  # rad: the error a PD with no integral term settles at
    zeta = kd / (2.0 * np.sqrt(kp * np.maximum(inertia, 1e-9)))
    model_text = None
    if i2rt_model:
        p = i2rt_model.get("payload") or {}
        phone = f"phone on, {float(p.get('phone_kg', 0)) * 1e3:.0f} g" if p.get("phone_on") else "phone off"
        obj = f", object {float(p.get('object_kg', 0)) * 1e3:.0f} g" if float(p.get("object_kg", 0) or 0) > 0 else ""
        model_text = f"{i2rt_model.get('variant', '?')}, {phone}{obj}"
    return {
        "joints": [
            {
                "kp": float(kp[i]), "kd": float(kd[i]), "zeta": float(zeta[i]), "zeta_low": bool(zeta[i] < 0.6),
                "needs": float(needed[i]), "i2rt": float(applied[i]),
                "pred_deg": float(np.degrees(pred[i])), "pred_big": bool(abs(np.degrees(pred[i])) > 1.0),
                "track_deg": None if track is None else float(np.degrees(track[i])),
                "track_big": track is not None and bool(abs(np.degrees(track[i])) > ERROR_WARN_DEG),
            }
            for i in range(len(kp))
        ],
        "gains_live": gains_live,
        "applied_live": applied_live,
        "i2rt_model": model_text,
    }
