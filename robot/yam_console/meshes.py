"""The arm's meshes for the browser: one GLB per end effector, posed live from the session.

Each MuJoCo mesh geom becomes one node named ``geom_<g>`` holding its vertices in the geom's own frame (the
frame ``data.geom_xpos`` / ``data.geom_xmat`` place in the world). The browser loads the GLB once per end
effector and moves each node from the ``scene`` state the server streams, so no mesh crosses the socket after
the first load. Materials are the browser's business: the GLB carries geometry only.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

import mujoco
import numpy as np
import trimesh

from yam_console import kinematics_core as kc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bridge"))
import gravity_model as gm  # noqa: E402  (PHONE_BODY)

# Changes whenever this file does. The browser puts it in the mesh URL, so a new split or export is never hidden
# behind a cached GLB from an older server.
MESH_REV = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:10]


# The real YAM is black anodized except for the white shells on its two long links (upper arm and forearm).
# Those shells and the black joint housings at their ends are one mesh each in i2rt's model, so the GLB splits them:
# faces whose centroid lies between these two coordinates along the mesh's long axis are shell, the rest housing.
# Found from the cross-section profile: the housings are the rounded ends beyond them (on link3, the wide elbow plate).
SHELL_SPANS = {"link2": (2, -0.110, 0.090), "link3": (2, -0.118, 0.052)}


def finish(mesh_name: str) -> str:
    """What a part is made of, for its material in the browser: the arm's real colourway, not a palette."""
    if "iphone" in mesh_name:
        return "phone"
    if "tpu_finger" in mesh_name:
        return "tpu"
    if mesh_name.startswith("umi_") and "rack_slider" not in mesh_name:
        return "printed"  # wrist ring, finger adapters, phone mount
    return "anodized"  # every i2rt part, including the rack sliders


@dataclass
class GeomInfo:
    """What the browser needs to know about one mesh geom besides its shape."""

    geom: int  # MuJoCo geom id; the GLB node is "geom_<geom>" (and "geom_<geom>_shell" for a split link)
    body: str
    depth: int  # links from the world body
    phone: bool  # part of the phone, hidden while the phone is off the mount
    finish: str = "anodized"  # see ``finish``
    shell: bool = False  # the GLB also has a "geom_<geom>_shell" node: the light-grey part of a long link


def mesh_geoms(arm: kc.Arm) -> List[GeomInfo]:
    m = arm.model
    depth = np.zeros(m.nbody, dtype=int)
    for b in range(1, m.nbody):
        depth[b] = depth[m.body_parentid[b]] + 1
    out = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        body = m.body(m.geom_bodyid[g]).name
        name = m.mesh(m.geom_dataid[g]).name
        out.append(
            GeomInfo(g, body, int(depth[m.geom_bodyid[g]]), body == gm.PHONE_BODY, finish(name), name in SHELL_SPANS)
        )
    return out


def arm_glb(arm: kc.Arm) -> bytes:
    """Every mesh geom of ``arm`` as one binary glTF, nodes named ``geom_<g>``, vertices in geom frames."""
    m = arm.model
    scene = trimesh.Scene()
    for info in mesh_geoms(arm):
        mesh = m.geom_dataid[info.geom]
        v0, nv = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        f0, nf = m.mesh_faceadr[mesh], m.mesh_facenum[mesh]
        verts, faces = m.mesh_vert[v0 : v0 + nv].copy(), m.mesh_face[f0 : f0 + nf].copy()
        name = f"geom_{info.geom}"
        span = SHELL_SPANS.get(m.mesh(mesh).name)
        if span is None:
            scene.add_geometry(trimesh.Trimesh(verts, faces, process=False), node_name=name, geom_name=name)
            continue
        axis, lo, hi = span
        centroid = verts[faces].mean(axis=1)[:, axis]
        is_shell = (centroid > lo) & (centroid < hi)
        for part, keep in ((name, ~is_shell), (f"{name}_shell", is_shell)):
            scene.add_geometry(trimesh.Trimesh(verts, faces[keep], process=False), node_name=part, geom_name=part)
    return scene.export(file_type="glb")


def geom_poses(arm: kc.Arm, geoms: List[GeomInfo]) -> List[List[float]]:
    """``[x, y, z, qw, qx, qy, qz]`` per geom, from the arm's current ``data`` (call after ``set_q``)."""
    d = arm.data
    return [
        [*map(float, d.geom_xpos[i.geom]), *map(float, kc.R_to_quat(d.geom_xmat[i.geom].reshape(3, 3)))]
        for i in geoms
    ]


def handheld_glb(model) -> bytes:
    """A handheld UMI (``handheld.load(...)``) as GLB: node ``part_<i>`` per part, vertices in the part's mesh frame.

    ``handheld.part_poses`` gives each part's world pose in the same order.
    """
    scene = trimesh.Scene()
    for i, part in enumerate(model.parts):
        tm = trimesh.Trimesh(np.asarray(part.vertices, dtype=float), np.asarray(part.faces), process=False)
        scene.add_geometry(tm, node_name=f"part_{i}", geom_name=f"part_{i}")
    return scene.export(file_type="glb")
