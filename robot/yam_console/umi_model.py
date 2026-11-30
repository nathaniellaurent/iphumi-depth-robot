"""Build a MuJoCo model of the YAM arm carrying the UMI fingers (and optionally the phone).

The arm itself is i2rt's own MJCF, untouched, so joints, limits and link masses are exactly
what i2rt controls the real arm with.  Only the end of the arm changes, using the parts and
placements in ``yam_umi/*.urdf``:

  tip_left / tip_right   stock fingertip mesh -> I2RT rack slider + printed adapter + TPU finger.
  gripper                gains whatever the URDF bolts onto it: wrist ring, phone mount, holder,
                         iPhone.
  mass                   placement comes from the URDFs, mass does not: the URDFs treat printed
                         parts as solid plastic or leave them massless.  Here each printed part
                         weighs what the slicer laid down for it (see SLICED_MASS_KG).
  grasp_site             moved from the stock fingertips out to the TPU fingertips.
  grip_frame, iphone_main_camera
                         added as sites when the URDF defines them.
"""

from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
import trimesh

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF_DIR = os.path.join(REPO, "yam_umi")

# key -> (label shown in the UI, URDF file).  "stock" is i2rt's linear_4310 gripper as shipped.
VARIANTS: Dict[str, Tuple[str, Optional[str]]] = {
    "stock": ("Stock gripper (linear_4310)", None),
    "umi": ("UMI fingers", "yam_umi.urdf"),
    "umi_phone_plate_20deg": ("UMI fingers + phone, plate mount 20°", "yam_umi_phone_plate_mount_fixed_20deg.urdf"),
    "umi_phone_clamp_20deg": ("UMI fingers + phone, clamp mount 20°", "yam_umi_phone_clamp_mount_fixed_20deg.urdf"),
    "umi_phone_plate": ("UMI fingers + phone, hinged plate mount", "yam_umi_phone_plate_mount.urdf"),
    "umi_phone_clamp": ("UMI fingers + phone, hinged clamp mount", "yam_umi_phone_clamp_mount.urdf"),
    "stock_phone_plate_20deg": ("Stock fingers + phone, plate mount 20°", "yam_umi_phone_plate_mount_fixed_20deg.urdf"),
    "stock_phone_clamp_20deg": ("Stock fingers + phone, clamp mount 20°", "yam_umi_phone_clamp_mount_fixed_20deg.urdf"),
}

# Variants that keep i2rt's linear_4310 fingertips: only what the URDF fixes to the gripper link (the phone mount,
# the phone, the grip_frame and camera sites) is added; the fingertips and grasp_site stay stock.
STOCK_FINGERS = {"stock_phone_plate_20deg", "stock_phone_clamp_20deg"}

# ---- Mass of the parts on the end of the arm ---------------------------------------------------
#
# TODO (low priority): weigh the real parts and put the numbers in MEASURED_MASS_KG.  Everything
# below is read or estimated from slicer files, none of it from a scale, and screws, nuts and the
# phone's case are not counted at all.  It only moves the Dynamics tab (holding torque); the loads
# are small next to what the motors can hold, and FK and IK do not use mass.
#
# In order of trust, a printed part's mass is:
#   1. MEASURED_MASS_KG   weighed on a scale.  Empty until someone does it.
#   2. SLICED_MASS_KG     what the slicer laid down for that part at its infill and wall settings,
#                         with supports, brim and purge line left out.  Read from the toolpaths in
#                         the .bgcode files by tools/bgcode_part_masses.py.
#   3. an estimate        for parts with no sliced file: solid mass times a fill fraction fitted
#                         to the sliced phone mounts (see _printed_fraction).
# Keys are mesh file names without ".stl".
MEASURED_MASS_KG: Dict[str, float] = {}

_PLATE_20DEG = "CAD_Files/Fixed_phone_mounts_20deg/YAM_phone_plate_mount_20deg_MK3.9S.bgcode"
_CLAMP_20DEG = "CAD_Files/Fixed_phone_mounts_20deg/YAM_phone_clamp_mount_20deg_MK3.9S.bgcode"
_ADAPTERS = "CAD_Files/PLA_FastUMI_full_plate_with_YAM_adapters_XL5T_IS_0.4n_0.3mm_PLA_XLIS_13h55m.bgcode"
_FINGERS = "CAD_Files/TPU_grippers2.bgcode"
# mesh name -> (kg, print settings, sliced file, object name in that file)
SLICED_MASS_KG: Dict[str, Tuple[float, str, str, str]] = {
    "phone_plate_mount_20deg": (0.05807, "PLA, 40% infill", _PLATE_20DEG, "YAM_phone_plate_mount_20deg"),
    "phone_clamp_rear_20deg": (0.07900, "PLA, 40% infill", _CLAMP_20DEG, "YAM_phone_clamp_rear_20deg"),
    "phone_clamp_front": (0.01523, "PLA, 40% infill", _CLAMP_20DEG, "YAM_phone_clamp_front"),
    "umi_adapter_left": (0.02822, "PLA, 20% infill", _ADAPTERS, "yam_umi_adapter_left"),
    "umi_adapter_right": (0.02812, "PLA, 20% infill", _ADAPTERS, "yam_umi_adapter_right"),
    "umi_tpu_finger_left": (0.04317, "TPU, 15% infill", _FINGERS, "Soft Gripper Finger.stl"),
    "umi_tpu_finger_right": (0.04317, "TPU, 15% infill", _FINGERS, "Soft Gripper Finger.stl #2"),
}

PLA_DENSITY = 1240.0  # kg/m^3, the density in the slicer's filament profile
PRINTED_PREFIXES = ("phone_plate_mount", "phone_clamp_", "iphone_holder", "umi_adapter", "umi_tpu_finger")
# Fill fraction (printed mass / solid mass) of a PLA part at the mounts' print settings (40% grid
# infill, 4 perimeters, 0.15 mm layers), as a function of how thin the part is:
#     fraction = FILL_BASE + FILL_SKIN_M * surface area / volume,   capped at 1.
# A thin part is all walls and prints nearly solid; a chunky one is mostly infill.  The two
# numbers are a least-squares fit to the three sliced mount parts above, which it reproduces to 3%.
FILL_BASE = 0.0101
FILL_SKIN_M = 1.672e-3

# I2RT's rack slider is the stock fingertip with its pad cut off, so it keeps the stock
# fingertip's density: I2RT's mass over that mesh's volume (as in tools/make_yam_umi_urdf.py).
I2RT_TIP_DENSITY = 0.069657 / 51.3266e-6  # kg/m^3

PHONE_MASS_KG = 0.204  # iPhone 13 Pro, the phone the holder CAD was made for, without a case
PHONE_MESHES = ("iphone_body", "iphone_camera_bump")
# wrist_ring is deliberately massless: it is part of the real gripper, which I2RT's gripper
# inertial already covers.


@dataclass
class PartMass:
    name: str  # mesh name
    body: str  # model body it rides on
    mass_kg: float
    source: str  # where the number came from


@dataclass
class UmiModel:
    xml_path: str
    parts: List[PartMass] = field(default_factory=list)
    fingertip_reach_m: float = 0.0  # how much further out grasp_site sits than on the stock gripper


# ------------------------------------------------------------------ small helpers


def _floats(text: Optional[str], default: str) -> np.ndarray:
    return np.array([float(v) for v in (text or default).split()])


def _quat_R(wxyz: np.ndarray) -> np.ndarray:
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, np.asarray(wxyz, dtype=float))
    return R.reshape(3, 3)


def _R_quat(R: np.ndarray) -> np.ndarray:
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).flatten())
    return q


def _T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _urdf_origin(el: Optional[ET.Element]) -> np.ndarray:
    """A URDF <origin xyz rpy> as a 4x4 transform (rpy = fixed-axis roll, pitch, yaw)."""
    if el is None:
        return np.eye(4)
    r, p, y = _floats(el.get("rpy"), "0 0 0")
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return _T(Rz @ Ry @ Rx, _floats(el.get("xyz"), "0 0 0"))


def _mjcf_pose(el: ET.Element) -> np.ndarray:
    return _T(_quat_R(_floats(el.get("quat"), "1 0 0 0")), _floats(el.get("pos"), "0 0 0"))


def _fmt(v: np.ndarray) -> str:
    return " ".join(f"{x:.9g}" for x in np.asarray(v).flatten())


def _set_pose(el: ET.Element, T: np.ndarray) -> None:
    el.set("pos", _fmt(T[:3, 3]))
    el.set("quat", _fmt(_R_quat(T[:3, :3])))


@dataclass
class _Visual:
    name: str  # mesh file name without extension
    path: str  # absolute path to the STL
    T: np.ndarray  # mesh frame in its link frame
    rgba: str


def _visuals(link: ET.Element) -> List[_Visual]:
    out = []
    for v in link.findall("visual"):
        filename = v.find("geometry/mesh").get("filename")
        color = v.find("material/color")
        out.append(
            _Visual(
                name=os.path.splitext(os.path.basename(filename))[0],
                path=os.path.join(URDF_DIR, filename),
                T=_urdf_origin(v.find("origin")),
                rgba=color.get("rgba") if color is not None else "0.7 0.7 0.7 1",
            )
        )
    return out


def _mesh_in(frame_T: np.ndarray, path: str) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh")
    mesh.apply_transform(frame_T)
    return mesh


def _printed_fraction(volume: float, area: float) -> float:
    """Printed mass over solid mass for a part with no sliced file (see FILL_BASE)."""
    return float(min(1.0, FILL_BASE + FILL_SKIN_M * area / volume))


def _mass_of(visual: _Visual, phone_volume: float) -> Tuple[float, str]:
    """Mass of one part, and where the number comes from.  0 = leave it massless."""
    if visual.name in MEASURED_MASS_KG:
        return MEASURED_MASS_KG[visual.name], "weighed"
    if visual.name in SLICED_MASS_KG:
        mass, settings = SLICED_MASS_KG[visual.name][:2]
        return mass, f"sliced file, {settings}"
    mesh = trimesh.load(visual.path, force="mesh")
    if visual.name in PHONE_MESHES:
        return PHONE_MASS_KG * mesh.volume / phone_volume, f"share of {PHONE_MASS_KG * 1e3:.0f} g iPhone 13 Pro"
    if visual.name.startswith("i2rt_rack_slider"):
        return I2RT_TIP_DENSITY * mesh.volume, "I2RT fingertip density"
    if visual.name.startswith(PRINTED_PREFIXES):
        fraction = _printed_fraction(mesh.volume, mesh.area)
        return (
            PLA_DENSITY * mesh.volume * fraction,
            f"estimate, {fraction * 100:.0f}% of solid PLA",
        )
    return 0.0, "massless"


def _combined_inertial(meshes: List[Tuple[trimesh.Trimesh, float]]) -> Tuple[float, np.ndarray, np.ndarray]:
    """Total mass, centre of mass and inertia about it for (mesh, mass) pairs sharing one frame."""
    total = sum(m for _, m in meshes)
    com = sum(m * mesh.center_mass for mesh, m in meshes) / total
    inertia = np.zeros((3, 3))
    for mesh, m in meshes:
        mesh.density = m / mesh.volume
        d = mesh.center_mass - com  # parallel-axis shift to the combined centre of mass
        inertia += mesh.moment_inertia + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return total, com, inertia


def _inertial_el(mass: float, com: np.ndarray, inertia: np.ndarray) -> ET.Element:
    full = [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]
    return ET.Element("inertial", {"pos": _fmt(com), "mass": f"{mass:.9g}", "fullinertia": _fmt(np.array(full))})


# ------------------------------------------------------------------ the build


@lru_cache(maxsize=None)
def build(base_xml_path: str, variant: str) -> UmiModel:
    """Write the MJCF for ``variant`` to a temp file and return its path and part masses.

    ``base_xml_path`` is i2rt's combined arm + linear_4310 MJCF.
    """
    label, urdf_name = VARIANTS[variant]
    if urdf_name is None:
        return UmiModel(xml_path=base_xml_path)

    urdf = ET.parse(os.path.join(URDF_DIR, urdf_name)).getroot()
    links = {link.get("name"): link for link in urdf.findall("link")}
    tree = ET.parse(base_xml_path)
    root = tree.getroot()
    asset = root.find("asset")
    bodies = {b.get("name"): b for b in root.iter("body")}
    gripper = bodies["gripper"]
    # i2rt wraps the gripper's own contents (sites, fingertips) in a <frame>; the body frame
    # outside it is the URDF's `gripper` link frame.
    inner = gripper.find("frame") if gripper.find("frame") is not None else gripper
    result = UmiModel(xml_path="")

    def add_mesh(visual: _Visual) -> str:
        mesh_name = f"umi_{visual.name}"
        if not any(m.get("name") == mesh_name for m in asset.findall("mesh")):
            ET.SubElement(asset, "mesh", {"name": mesh_name, "file": visual.path})
        return mesh_name

    # ---- fingertips: same body, same mesh frame, new meshes and inertial -------------------
    for tip_name in () if variant in STOCK_FINGERS else ("tip_left", "tip_right"):
        tip = bodies[tip_name]
        stock_geom = tip.find("geom")
        T_tip_mesh = _mjcf_pose(stock_geom)  # where the fingertip mesh frame sits in the tip body
        tip.remove(stock_geom)

        visuals = _visuals(links[tip_name])
        # The UMI meshes were all built in I2RT's fingertip mesh frame, so they share one origin
        # in the URDF and take the stock geom's placement here unchanged.
        T_link_mesh = visuals[0].T
        assert all(np.allclose(v.T, T_link_mesh) for v in visuals), f"{tip_name}: visuals do not share a frame"
        for v in visuals:
            geom = ET.SubElement(tip, "geom", {"name": v.name, "type": "mesh", "mesh": add_mesh(v), "rgba": v.rgba})
            _set_pose(geom, T_tip_mesh)

        # Inertial: each part's mass spread evenly through its mesh, combined about the common
        # centre of mass.  (The URDF's own inertial assumes solid plastic, so it is not used.)
        weighed = [(v, *_mass_of(v, 0.0)) for v in visuals]
        tip.remove(tip.find("inertial"))
        tip.insert(0, _inertial_el(*_combined_inertial([(_mesh_in(T_tip_mesh, v.path), m) for v, m, _ in weighed])))
        result.parts += [PartMass(v.name, tip_name, m, source) for v, m, source in weighed]

    # ---- everything the URDF fixes to the gripper link ------------------------------------
    fixed_children: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    for joint in urdf.findall("joint"):
        if joint.get("type") == "fixed":
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            fixed_children.setdefault(parent, []).append((child, _urdf_origin(joint.find("origin"))))

    phone_volume = sum(
        trimesh.load(os.path.join(URDF_DIR, "meshes", f"{n}.stl"), force="mesh").volume for n in PHONE_MESHES
    )
    stack = [(child, T) for child, T in fixed_children.get("gripper", [])]
    while stack:
        link_name, T_grip_link = stack.pop()
        stack += [(child, T_grip_link @ T) for child, T in fixed_children.get(link_name, [])]
        visuals = _visuals(links[link_name])
        if not visuals:
            # A bare frame (grip_frame, iphone_main_camera): keep it as a site.
            site = ET.SubElement(gripper, "site", {"name": link_name, "size": "0.004", "rgba": "1 0.8 0 1"})
            _set_pose(site, T_grip_link)
            continue

        weighed = [(v, *_mass_of(v, phone_volume)) for v in visuals]
        heavy = [(v, m) for v, m, _ in weighed if m > 0]
        # Parts with mass get their own body welded to the gripper so they carry their own
        # inertial; massless ones are just drawn on the gripper body.
        host = gripper
        T_host_link = T_grip_link
        if heavy:
            host = ET.SubElement(gripper, "body", {"name": link_name})
            _set_pose(host, T_grip_link)
            T_host_link = np.eye(4)
            host.append(_inertial_el(*_combined_inertial([(_mesh_in(v.T, v.path), m) for v, m in heavy])))
        for v, m, source in weighed:
            geom = ET.SubElement(
                host,
                "geom",
                {"name": v.name, "type": "mesh", "mesh": add_mesh(v), "rgba": v.rgba, "contype": "0", "conaffinity": "0"},
            )
            _set_pose(geom, T_host_link @ v.T)
            if m > 0:
                result.parts.append(PartMass(v.name, link_name, m, source))

    # ---- grasp_site: out to the TPU fingertips ----------------------------------------------
    # i2rt defines it as the midpoint of the two fingertips' far ends.  Same definition, new fingers.
    if variant in STOCK_FINGERS:  # stock fingertips: i2rt's grasp_site is already right
        return _write(root, tree, variant, result)
    site = next(s for s in inner.findall("site") if s.get("name") == "grasp_site")
    stock_pos = _floats(site.get("pos"), "0 0 0")
    approach = np.round(stock_pos / np.linalg.norm(stock_pos))  # the frame axis that runs out along the fingers
    ends, reach = [], -np.inf
    for tip_name in ("tip_left", "tip_right"):
        tip = bodies[tip_name]
        finger = next(g for g in tip.findall("geom") if "tpu_finger" in g.get("name"))
        path = next(m.get("file") for m in asset.findall("mesh") if m.get("name") == finger.get("mesh"))
        verts = _mesh_in(_mjcf_pose(tip) @ _mjcf_pose(finger), path).vertices
        along = (verts * approach).sum(axis=1)  # not `@`: Accelerate's matmul warns spuriously on macOS
        ends.append(verts[along > along.max() - 1e-3].mean(axis=0))  # centre of the last millimetre
        reach = max(reach, float(along.max()))  # the very end of the longer finger
    mid = (ends[0] + ends[1]) / 2
    new_pos = mid - (mid @ approach) * approach + reach * approach
    site.set("pos", _fmt(new_pos))
    result.fingertip_reach_m = float(reach - stock_pos @ approach)
    return _write(root, tree, variant, result)


def _write(root: ET.Element, tree: ET.ElementTree, variant: str, result: UmiModel) -> UmiModel:
    """Write the built MJCF to a temp file and point ``result`` at it."""
    root.set("model", f"yam_{variant}")
    fd, path = tempfile.mkstemp(prefix=f"yam_console_{variant}_", suffix=".xml")
    with os.fdopen(fd, "wb") as f:
        tree.write(f, encoding="utf-8", xml_declaration=True)
    result.xml_path = path
    return result
