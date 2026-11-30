"""The GLB the browser loads holds every mesh geom, in its geom frame, under the name the session uses."""

import io

import numpy as np
import trimesh
from fastapi.testclient import TestClient

from yam_console import kinematics_core as kc
from yam_console import meshes
from yam_console.server import create_app
from yam_console.session import Session


def test_glb_round_trip():
    arm = kc.load_arm("yam", "linear_4310", "grasp_site", "umi_phone_plate_20deg")
    scene = trimesh.load(io.BytesIO(meshes.arm_glb(arm)), file_type="glb")
    geoms = meshes.mesh_geoms(arm)
    expected = [f"geom_{i.geom}" for i in geoms] + [f"geom_{i.geom}_shell" for i in geoms if i.shell]
    assert sorted(scene.graph.nodes_geometry) == sorted(expected)
    m = arm.model
    g = geoms[0].geom
    mesh = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
    np.testing.assert_allclose(scene.geometry[f"geom_{g}"].vertices, v, atol=1e-6)


def test_server_serves_mesh_and_view():
    with TestClient(create_app(Session())) as client:
        r = client.get("/api/mesh/stock.glb")
        assert r.status_code == 200 and r.content[:4] == b"glTF"
        assert client.get("/api/mesh/nope.glb").status_code == 404
        r = client.get("/api/handheld/fastumi_iphone_fixed_20deg.urdf.glb")
        assert r.status_code == 200 and r.content[:4] == b"glTF"
        assert client.get("/api/handheld/../secrets.glb").status_code == 404
        with client.websocket_connect("/ws") as ws:
            first = ws.receive_json()
            assert first["type"] == "view" and "fk" in first["view"]
            ws.send_json({"type": "set_joint", "i": 2, "deg": 30.0})
            patch = ws.receive_json()
            assert patch["type"] == "patch" and patch["patch"]["pose"]["deg"][2] == 30.0


def test_long_links_split_into_white_shell_and_black_housings():
    """The real colourway: link2 and link3 are white shells with black housings at both ends; nothing is lost."""
    arm = kc.load_arm("yam", "linear_4310", "grasp_site", "stock")
    scene = trimesh.load(io.BytesIO(meshes.arm_glb(arm)), file_type="glb")
    m = arm.model
    split = [i for i in meshes.mesh_geoms(arm) if i.shell]
    assert {m.mesh(m.geom_dataid[i.geom]).name for i in split} == {"link2", "link3"}
    for i in split:
        total = m.mesh_facenum[m.geom_dataid[i.geom]]
        housing = len(scene.geometry[f"geom_{i.geom}"].faces)
        shell = len(scene.geometry[f"geom_{i.geom}_shell"].faces)
        assert housing + shell == total and housing > 0 and shell > housing
    finishes = {i.finish for i in meshes.mesh_geoms(kc.load_arm("yam", "linear_4310", "grasp_site", "umi_phone_plate_20deg"))}
    assert finishes == {"anodized", "printed", "tpu", "phone"}
