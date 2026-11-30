"""The handheld FastUMI gripper, posed from ``fastumi/*.urdf``, and how its tool points compare with the arm's.

The point of comparing: demonstrations are recorded with the handheld and replayed on the arm.
A policy learns "camera sees this, fingers go there", so the camera must sit in the same place
relative to the fingers on both.  Everything here is expressed in the *grip frame*, which both
URDFs define the same way: on the centre plane between the fingers, at the face where the TPU
fingers leave their holders, +x towards the right finger, +y along the fingers, +z up.

No UI code lives here.
"""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

from yam_console import kinematics_core as kc
from yam_console.umi_model import REPO, _urdf_origin

sys.path.insert(0, os.path.join(REPO, "tools"))
import umi_frames  # noqa: E402  (the FastUMI gripper's exact linkage kinematics)

URDF_DIR = os.path.join(REPO, "fastumi")

# Which handheld matches each arm end effector: the same phone mount style on both.
HANDHELD_FOR: Dict[str, str] = {
    "umi_phone_plate_20deg": "fastumi_iphone_fixed_20deg.urdf",
    "umi_phone_clamp_20deg": "fastumi_iphone_fixed_20deg.urdf",
    "umi_phone_plate": "fastumi_iphone.urdf",
    "umi_phone_clamp": "fastumi_iphone.urdf",
}

MAX_CLOSING = umi_frames.TRAVEL * 1e-3  # metres each finger holder travels, open to closed


@dataclass
class Part:
    name: str
    link: str
    vertices: np.ndarray  # in the mesh's own frame
    faces: np.ndarray
    T_link_mesh: np.ndarray
    rgb: Tuple[int, int, int]


@dataclass
class Handheld:
    urdf_name: str
    parts: List[Part]
    joints: List[dict]  # parent, child, origin, type, axis, mimic (joint, multiplier, offset), name

    def link_poses(self, closing: float) -> Dict[str, np.ndarray]:
        """Every link's pose in base_link for a finger closing travel in metres (0 = open).

        One number drives the whole mechanism.  The gears and the right finger follow it in
        proportion (the URDF's mimic ratios); the linkages and the trigger are a slider-crank,
        so their exact values come from ``tools/umi_frames.kinematics``.
        """
        closing = float(np.clip(closing, 0.0, MAX_CLOSING))
        exact = umi_frames.kinematics(closing * 1e3)
        value = {"finger_left_joint": closing}
        for j in self.joints:
            if j["mimic"] is not None:
                source, multiplier, offset = j["mimic"]
                value[j["name"]] = multiplier * value[source] + offset
        value["linkage_left_joint"] = exact["linkage_rel"]
        value["linkage_right_joint"] = -exact["linkage_rel"]
        value["trigger_joint"] = exact["handle"] * 1e-3

        poses = {"base_link": np.eye(4)}
        pending = list(self.joints)
        while pending:
            for j in pending:
                if j["parent"] in poses:
                    motion = np.eye(4)
                    v = value.get(j["name"], 0.0)
                    if j["type"] == "prismatic":
                        motion[:3, 3] = j["axis"] * v
                    elif j["type"] == "revolute":
                        motion[:3, :3] = kc.axis_angle_R(j["axis"], v)
                    poses[j["child"]] = poses[j["parent"]] @ j["origin"] @ motion
                    pending.remove(j)
                    break
            else:
                raise ValueError(f"URDF links not connected to base_link: {[j['child'] for j in pending]}")
        return poses


@lru_cache(maxsize=None)
def load(urdf_name: str) -> Handheld:
    root = ET.parse(os.path.join(URDF_DIR, urdf_name)).getroot()
    parts = []
    for link in root.findall("link"):
        for v in link.findall("visual"):
            filename = v.find("geometry/mesh").get("filename")
            mesh = trimesh.load(os.path.join(URDF_DIR, filename), force="mesh")
            color = v.find("material/color")
            rgba = [float(c) for c in color.get("rgba").split()] if color is not None else [0.7, 0.7, 0.7, 1.0]
            scale = v.find("geometry/mesh").get("scale")
            vertices = np.asarray(mesh.vertices, dtype=float)
            if scale:
                vertices = vertices * np.array([float(s) for s in scale.split()])
            parts.append(
                Part(
                    name=v.get("name") or os.path.splitext(os.path.basename(filename))[0],
                    link=link.get("name"),
                    vertices=vertices,
                    faces=np.asarray(mesh.faces),
                    T_link_mesh=_urdf_origin(v.find("origin")),
                    rgb=tuple(int(c * 255) for c in rgba[:3]),
                )
            )
    joints = []
    for j in root.findall("joint"):
        mimic = j.find("mimic")
        axis = j.find("axis")
        joints.append(
            {
                "name": j.get("name"),
                "type": j.get("type"),
                "parent": j.find("parent").get("link"),
                "child": j.find("child").get("link"),
                "origin": _urdf_origin(j.find("origin")),
                "axis": np.array([float(a) for a in axis.get("xyz").split()]) if axis is not None else np.zeros(3),
                "mimic": None
                if mimic is None
                else (mimic.get("joint"), float(mimic.get("multiplier", 1.0)), float(mimic.get("offset", 0.0))),
            }
        )
    return Handheld(urdf_name=urdf_name, parts=parts, joints=joints)


# ------------------------------------------------------------------ tool points


@dataclass
class ToolPoints:
    """Where things sit relative to the fingers, in the grip frame.  Metres and degrees."""

    camera: np.ndarray  # main lens centre
    camera_pitch_down_deg: float  # how far the optical axis points below the finger direction
    camera_R: np.ndarray  # camera optical frame axes in the grip frame
    fingertip: np.ndarray  # midway between the far ends of the two TPU fingers
    finger_gap: float  # clear distance between the two finger faces
    finger_gap_open: float
    finger_gap_closed: float


def _in_frame(T_frame: np.ndarray, points: np.ndarray) -> np.ndarray:
    """World points -> coordinates in a frame.  (einsum: Accelerate's matmul warns spuriously on macOS.)"""
    return np.einsum("ij,kj->ki", T_frame[:3, :3].T, np.asarray(points, dtype=float) - T_frame[:3, 3])


def _fingertip_and_gap(left: np.ndarray, right: np.ndarray) -> Tuple[np.ndarray, float]:
    """From the two fingers' vertices in the grip frame (+x right, +y along the fingers)."""
    ends = [v[v[:, 1] > v[:, 1].max() - 1e-3].mean(axis=0) for v in (left, right)]  # last millimetre of each
    tip = (ends[0] + ends[1]) / 2
    tip[1] = max(left[:, 1].max(), right[:, 1].max())
    return tip, float(right[:, 0].min() - left[:, 0].max())


def _camera(T_grip_cam: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    axis = T_grip_cam[:3, 2]  # optical axis = camera +z
    return T_grip_cam[:3, 3], float(np.degrees(np.arctan2(-axis[2], axis[1]))), T_grip_cam[:3, :3]


def handheld_grip_frame(handheld: Handheld, closing: float) -> np.ndarray:
    return handheld.link_poses(closing)["grip_frame"]


def handheld_tool_points(handheld: Handheld, closing: float) -> ToolPoints:
    def measure(c: float) -> Tuple[np.ndarray, float, dict]:
        poses = handheld.link_poses(c)
        fingers = {}
        for part in handheld.parts:
            if part.link in ("tpu_finger_left", "tpu_finger_right"):
                T = poses[part.link] @ part.T_link_mesh
                world = np.einsum("ij,kj->ki", T[:3, :3], part.vertices) + T[:3, 3]
                fingers[part.link] = _in_frame(poses["grip_frame"], world)
        tip, gap = _fingertip_and_gap(fingers["tpu_finger_left"], fingers["tpu_finger_right"])
        return tip, gap, poses

    tip, gap, poses = measure(closing)
    camera, pitch, R = _camera(np.linalg.inv(poses["grip_frame"]) @ poses["iphone_main_camera"])
    return ToolPoints(camera, pitch, R, tip, gap, measure(0.0)[1], measure(MAX_CLOSING)[1])


def arm_site_pose(arm: kc.Arm, name: str) -> Optional[np.ndarray]:
    """World pose of a named site at the arm's current configuration, or None if the model lacks it."""
    import mujoco

    site = mujoco.mj_name2id(arm.model, mujoco.mjtObj.mjOBJ_SITE, name)
    if site == -1:
        return None
    return kc.make_T(arm.data.site_xmat[site].reshape(3, 3), arm.data.site_xpos[site])


def _arm_finger_vertices(arm: kc.Arm, T_grip: np.ndarray) -> List[np.ndarray]:
    import mujoco

    out = []
    for name in ("umi_tpu_finger_left", "umi_tpu_finger_right"):
        g = mujoco.mj_name2id(arm.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        mesh = arm.model.geom_dataid[g]
        verts = arm.model.mesh_vert[arm.model.mesh_vertadr[mesh] : arm.model.mesh_vertadr[mesh] + arm.model.mesh_vertnum[mesh]]
        world = np.einsum("ij,kj->ki", arm.data.geom_xmat[g].reshape(3, 3), verts.astype(float)) + arm.data.geom_xpos[g]
        out.append(_in_frame(T_grip, world))
    # The grip frame's +x points at the handheld's right finger; order the arm's two the same way.
    return sorted(out, key=lambda v: v[:, 0].mean())


def arm_tool_points(arm: kc.Arm, q: np.ndarray) -> Optional[ToolPoints]:
    """The same measurements on the arm's end effector.  None unless it carries a grip frame and a camera."""
    arm.set_q(q)
    T_grip = arm_site_pose(arm, "grip_frame")
    T_cam = arm_site_pose(arm, "iphone_main_camera")
    if T_grip is None or T_cam is None:
        return None

    def gap_at(opening: float) -> float:
        saved = arm.opening
        arm.set_opening(opening)
        arm.set_q(q)
        gap = _fingertip_and_gap(*_arm_finger_vertices(arm, arm_site_pose(arm, "grip_frame")))[1]
        arm.set_opening(saved)
        arm.set_q(q)
        return gap

    tip, gap = _fingertip_and_gap(*_arm_finger_vertices(arm, T_grip))
    camera, pitch, R = _camera(np.linalg.inv(T_grip) @ T_cam)
    return ToolPoints(camera, pitch, R, tip, gap, gap_at(1.0), gap_at(0.0))


@lru_cache(maxsize=None)
def _open_gap(urdf_name: str) -> float:
    return handheld_tool_points(load(urdf_name), 0.0).finger_gap_open


def closing_for_gap(handheld: Handheld, gap: float) -> float:
    """Handheld finger travel that gives a finger gap, clamped to what the handheld can do."""
    return float(np.clip((_open_gap(handheld.urdf_name) - gap) / 2.0, 0.0, MAX_CLOSING))


def part_poses(handheld: Handheld, closing: float, T_world_grip: np.ndarray) -> List[np.ndarray]:
    """World pose of every part's mesh when the handheld's grip frame is placed at ``T_world_grip``."""
    poses = handheld.link_poses(closing)
    T_world_base = T_world_grip @ np.linalg.inv(poses["grip_frame"])
    return [T_world_base @ poses[part.link] @ part.T_link_mesh for part in handheld.parts]
