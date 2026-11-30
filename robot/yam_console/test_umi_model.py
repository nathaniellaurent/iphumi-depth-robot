"""Checks that the UMI end effectors sit on the arm exactly where yam_umi/*.urdf puts them.

Run:  .venv-i2rt/bin/python -m pytest yam_console -q
"""

import os
import sys

import mujoco
import numpy as np
import pytest
import trimesh

from i2rt.robots.kinematics import Kinematics
from yam_console import kinematics_core as kc
from yam_console import umi_model

sys.path.insert(0, os.path.join(umi_model.REPO, "tools"))
import bgcode_part_masses  # noqa: E402  (reads per-part filament use out of the sliced files)

UMI_VARIANTS = [k for k in umi_model.VARIANTS if k != "stock" and k not in umi_model.STOCK_FINGERS]
TIP_PARTS = ("i2rt_rack_slider", "umi_adapter", "umi_tpu_finger")
SOLID_DENSITY = {"umi_adapter": 1240.0, "umi_tpu_finger": 1210.0, "phone_": 1240.0, "iphone_holder": 1240.0}  # kg/m^3


@pytest.fixture(scope="module")
def stock() -> kc.Arm:
    return kc.load_arm()


@pytest.fixture(scope="module", params=UMI_VARIANTS)
def umi(request: pytest.FixtureRequest) -> kc.Arm:
    return kc.load_arm(end_effector=request.param)


def load_urdf(name: str, meshdir: str = os.path.join(umi_model.URDF_DIR, "meshes")) -> tuple:
    """The URDF as MuJoCo imports it on its own: an independent reference for part placement."""
    text = open(os.path.join(umi_model.URDF_DIR, name)).read()
    i = text.index(">", text.index("<robot")) + 1
    compiler = (
        f'<mujoco><compiler meshdir="{meshdir}" strippath="true" '
        'discardvisual="false" fusestatic="false" balanceinertia="true"/></mujoco>'
    )
    model = mujoco.MjModel.from_xml_string(text[:i] + compiler + text[i:])
    return model, mujoco.MjData(model)


def rotate(verts: np.ndarray, R: np.ndarray) -> np.ndarray:
    """verts @ R.T, spelled out because Accelerate's matmul raises spurious warnings on macOS."""
    return np.einsum("ij,kj->ki", R, np.asarray(verts, dtype=float))


def world_vertices(model: mujoco.MjModel, data: mujoco.MjData, geom: "str | int") -> np.ndarray:
    g = geom if isinstance(geom, (int, np.integer)) else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
    assert g != -1, geom
    mesh = model.geom_dataid[g]
    verts = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    return data.geom_xpos[g] + rotate(verts, data.geom_xmat[g].reshape(3, 3))


def gripper_vertices(model: mujoco.MjModel, data: mujoco.MjData, geom: "str | int") -> np.ndarray:
    """A geom's vertices in the gripper body's frame, which is the URDF's `gripper` link frame."""
    body = data.body("gripper")
    return rotate(world_vertices(model, data, geom) - body.xpos, body.xmat.reshape(3, 3).T)


def world_mesh(model: mujoco.MjModel, data: mujoco.MjData, geom_name: str) -> trimesh.Trimesh:
    g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    mesh = model.geom_dataid[g]
    faces = model.mesh_face[model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
    return trimesh.Trimesh(world_vertices(model, data, geom_name), faces, process=False)


def geoms_on(model: mujoco.MjModel, body_names: set) -> list:
    return [
        model.geom(g).name
        for g in range(model.ngeom)
        if model.body(model.geom_bodyid[g]).name in body_names and model.geom(g).name
    ]


def test_arm_is_unchanged(stock: kc.Arm, umi: kc.Arm) -> None:
    """Same joints, same limits, and the gripper body lands in the same place for the same angles."""
    assert umi.joint_names == stock.joint_names
    np.testing.assert_array_equal(umi.lower, stock.lower)
    np.testing.assert_array_equal(umi.upper, stock.upper)
    rng = np.random.default_rng(0)
    for _ in range(10):
        q = kc.random_q(stock, rng)
        stock.set_q(q)
        umi.set_q(q)
        for body in ("link3", "link5", "gripper"):
            np.testing.assert_allclose(umi.data.body(body).xpos, stock.data.body(body).xpos, atol=1e-12)
            np.testing.assert_allclose(umi.data.body(body).xmat, stock.data.body(body).xmat, atol=1e-12)


def test_gripper_attachments_match_the_urdf(umi: kc.Arm) -> None:
    """Wrist ring, phone mount, holder and phone: every vertex where the URDF puts it."""
    ref_model, ref_data = load_urdf(umi_model.VARIANTS[umi.end_effector][1])
    fixed = {"wrist_ring", "phone_mount", "iphone_holder", "iphone"}
    names = geoms_on(ref_model, fixed)
    assert "wrist_ring" in names
    rng = np.random.default_rng(1)
    for _ in range(5):
        q = kc.random_q(umi, rng)
        umi.set_q(q)
        ref_data.qpos[:6] = q
        mujoco.mj_kinematics(ref_model, ref_data)
        for name in names:
            np.testing.assert_allclose(
                gripper_vertices(umi.model, umi.data, name), gripper_vertices(ref_model, ref_data, name), atol=1e-6
            )


def test_fingers_sit_on_the_stock_fingertips_as_in_the_urdf(stock: kc.Arm, umi: kc.Arm) -> None:
    """Slider, adapter and TPU finger keep the URDF's placement relative to the stock fingertip.

    i2rt's MJCF (what this model is built on, and what i2rt's IK uses) and i2rt's URDF (what
    yam_umi/*.urdf was made from) do not put the stock fingertip in quite the same place on the
    gripper: closed, they differ by about 2 mm along the fingers and 0.5 mm along the slide.
    So the UMI parts must differ from the yam_umi URDF by exactly that same offset, no more.
    """
    i2rt_urdf = os.path.join(umi_model.REPO, "..", "third_party", "i2rt", "i2rt", "robot_models", "arm", "yam", "v1")
    stock_ref, stock_ref_data = load_urdf(os.path.join(i2rt_urdf, "yam.urdf"), os.path.join(i2rt_urdf, "assets"))
    ref_model, ref_data = load_urdf(umi_model.VARIANTS[umi.end_effector][1])
    q = kc.home_q(umi)
    for arm in (stock, umi):
        arm.set_opening(0.0)  # closed: the slide's zero in both the MJCF and the URDF
        arm.set_q(q)
    for model, data in ((stock_ref, stock_ref_data), (ref_model, ref_data)):
        data.qpos[:6] = q
        mujoco.mj_kinematics(model, data)

    def bounds_centre(verts: np.ndarray) -> np.ndarray:
        return (verts.min(axis=0) + verts.max(axis=0)) / 2

    for side in ("left", "right"):
        # Where i2rt's two models disagree about the stock fingertip (meshes differ in face
        # count, not shape, so compare their bounding boxes).
        tip = f"tip_{side}"
        g_mjcf = next(g for g in range(stock.model.ngeom) if stock.model.body(stock.model.geom_bodyid[g]).name == tip)
        g_urdf = next(g for g in range(stock_ref.ngeom) if stock_ref.body(stock_ref.geom_bodyid[g]).name == tip)
        i2rt_offset = bounds_centre(gripper_vertices(stock_ref, stock_ref_data, g_urdf)) - bounds_centre(
            gripper_vertices(stock.model, stock.data, g_mjcf)
        )
        assert np.linalg.norm(i2rt_offset) < 3e-3
        for part in TIP_PARTS:
            name = f"{part}_{side}"
            off = gripper_vertices(ref_model, ref_data, name) - gripper_vertices(umi.model, umi.data, name)
            assert np.ptp(off, axis=0).max() < 1e-6  # a pure shift: same orientation, same shape
            np.testing.assert_allclose(off[0], i2rt_offset, atol=2e-6)
    for arm in (stock, umi):
        arm.set_opening(1.0)


def test_fingertip_inertial_matches_the_meshes(umi: kc.Arm) -> None:
    """Mass and centre of mass of each fingertip body equal slider + adapter + TPU finger."""
    umi.set_q(kc.home_q(umi))
    part_mass = {p.name: p.mass_kg for p in umi.added_parts}
    for side in ("left", "right"):
        names = [f"{part}_{side}" for part in TIP_PARTS]
        mass = sum(part_mass[n] for n in names)
        # Each part's mass at its own mesh's centre of volume, found here from the placed meshes.
        com = sum(part_mass[n] * world_mesh(umi.model, umi.data, n).center_mass for n in names) / mass
        body = umi.data.body(f"tip_{side}")
        assert umi.model.body(f"tip_{side}").mass[0] == pytest.approx(mass, rel=1e-6)
        np.testing.assert_allclose(body.xipos, com, atol=1e-5)
        assert 0.09 < mass < 0.12  # about 103 g: 32 g slider + 28 g adapter + 43 g TPU finger


@pytest.mark.parametrize("path", sorted({entry[2] for entry in umi_model.SLICED_MASS_KG.values()}))
def test_sliced_masses_are_what_the_sliced_files_say(path: str) -> None:
    """Every number in SLICED_MASS_KG is that object's filament in its .bgcode, supports and brim left out."""
    grams, _, totals = bgcode_part_masses.part_masses(os.path.join(umi_model.REPO, path))
    # The reader accounts for all the filament the slicer says the print uses.
    everything = sum(g for features in grams.values() for g in features.values())
    assert everything == pytest.approx(float(totals["filament used [g]"].split(",")[0]), abs=0.02)
    for name, (mass_kg, _, source, object_name) in umi_model.SLICED_MASS_KG.items():
        if source == path:
            part = sum(g for feature, g in grams[object_name].items() if feature not in bgcode_part_masses.WASTE)
            assert mass_kg * 1e3 == pytest.approx(part, abs=0.01), name


def test_fill_estimate_reproduces_the_sliced_mounts() -> None:
    """The rule used for parts with no sliced file lands within 4% on the parts that have one."""
    for name in ("phone_plate_mount_20deg", "phone_clamp_rear_20deg", "phone_clamp_front"):
        mesh = trimesh.load(os.path.join(umi_model.URDF_DIR, "meshes", f"{name}.stl"), force="mesh")
        estimate = umi_model.PLA_DENSITY * mesh.volume * umi_model._printed_fraction(mesh.volume, mesh.area)
        assert estimate == pytest.approx(umi_model.SLICED_MASS_KG[name][0], rel=0.04)


def test_printed_parts_weigh_no_more_than_solid_plastic(umi: kc.Arm) -> None:
    for part in umi.added_parts:
        density = next((d for prefix, d in SOLID_DENSITY.items() if part.name.startswith(prefix)), None)
        if density is None:
            continue  # the I2RT slider and the phone are not printed
        mesh = trimesh.load(os.path.join(umi_model.URDF_DIR, "meshes", f"{part.name}.stl"), force="mesh")
        assert 0.4 * density * mesh.volume < part.mass_kg <= density * mesh.volume * (1 + 1e-9), part.name


def test_a_weighed_part_overrides_everything_else(monkeypatch: pytest.MonkeyPatch, stock: kc.Arm) -> None:
    monkeypatch.setitem(umi_model.MEASURED_MASS_KG, "umi_tpu_finger_left", 0.050)
    umi_model.build.cache_clear()
    try:
        parts = {p.name: p for p in umi_model.build(stock.xml_path, "umi").parts}
        assert parts["umi_tpu_finger_left"].mass_kg == 0.050
        assert parts["umi_tpu_finger_left"].source == "weighed"
        assert parts["umi_tpu_finger_right"].mass_kg == umi_model.SLICED_MASS_KG["umi_tpu_finger_right"][0]
    finally:
        umi_model.build.cache_clear()


def test_grasp_site_is_between_the_tpu_fingertips(stock: kc.Arm, umi: kc.Arm) -> None:
    q = kc.home_q(umi)
    T = kc.fk(umi, q)
    T_stock = kc.fk(stock, q)
    np.testing.assert_allclose(T[:3, :3], T_stock[:3, :3], atol=1e-9)  # same orientation
    approach = T[:3, 2]  # the site's z axis points out along the fingers
    assert (T[:3, 3] - T_stock[:3, 3]) @ approach == pytest.approx(umi.fingertip_reach, abs=1e-6)
    assert 0.05 < umi.fingertip_reach < 0.09

    umi.set_q(q)
    left = world_vertices(umi.model, umi.data, "umi_tpu_finger_left")
    right = world_vertices(umi.model, umi.data, "umi_tpu_finger_right")
    # No part of either finger reaches past the site, and both fingers reach it.
    for verts in (left, right):
        furthest = ((verts - T[:3, 3]) * approach).sum(axis=1).max()
        assert -2e-4 < furthest < 1e-6
    # It is midway between the two fingers.
    across = right.mean(axis=0) - left.mean(axis=0)
    across /= np.linalg.norm(across)
    assert (left.mean(axis=0) - T[:3, 3]) @ across == pytest.approx(-(right.mean(axis=0) - T[:3, 3]) @ across, abs=1e-3)


def test_added_mass_is_accounted_for(stock: kc.Arm, umi: kc.Arm) -> None:
    """Total model mass = stock arm - stock fingertips + every part the build reports."""
    total = lambda arm: sum(m for _, m in kc.link_masses(arm))  # noqa: E731
    stock_tips = sum(m for name, m in kc.link_masses(stock) if name.startswith("tip_"))
    added = sum(p.mass_kg for p in umi.added_parts)
    assert total(umi) == pytest.approx(total(stock) - stock_tips + added, abs=1e-6)
    if "phone" in umi.end_effector:
        phone = sum(p.mass_kg for p in umi.added_parts if p.name in umi_model.PHONE_MESHES)
        assert phone == pytest.approx(umi_model.PHONE_MASS_KG)


def test_readable_math_still_matches_mujoco_and_i2rt(umi: kc.Arm) -> None:
    rng = np.random.default_rng(2)
    kin = Kinematics(umi.xml_path, umi.site_name)
    q0 = kc.home_q(umi)
    for _ in range(5):
        q = kc.random_q(umi, rng)
        np.testing.assert_allclose(kc.fk(umi, q), kc.fk_mujoco(umi, q), atol=1e-9)
        np.testing.assert_allclose(kc.jacobian(umi, q), kc.jacobian_by_hand(umi, q), atol=1e-9)
        np.testing.assert_allclose(kc.gravity_torques(umi, q), kc.gravity_torques_by_hand(umi, q), atol=1e-9)
        target = kc.fk(umi, q)
        trace = kc.solve_ik_trace(umi, target, q0)
        ok, q_ref = kin.ik(target, umi.site_name, init_q=umi.full_q(q0))
        assert trace.converged == ok
        np.testing.assert_allclose(trace.q_final, q_ref[umi.qpos_adr], atol=1e-9)


def test_heavier_end_effector_needs_more_holding_torque(stock: kc.Arm, umi: kc.Arm) -> None:
    q = np.array([0.0, 1.5708, 1.5708, 0.0, 0.0, 0.0])  # forearm level, gripper out in front
    assert abs(kc.gravity_torques(umi, q)[2]) > abs(kc.gravity_torques(stock, q)[2])


@pytest.mark.parametrize("key", sorted(umi_model.STOCK_FINGERS))
def test_stock_fingers_with_a_phone_mount(key):
    """Stock fingertips and grasp point, plus the phone mount, phone and grip / camera frames the URDF fixes on."""
    stock, arm = kc.load_arm(end_effector="stock"), kc.load_arm(end_effector=key)
    q = kc.home_q(stock)
    np.testing.assert_allclose(kc.fk(arm, q), kc.fk(stock, q), atol=1e-9)  # grasp_site unchanged
    bodies = {arm.model.body(i).name for i in range(arm.model.nbody)}
    sites = {arm.model.site(i).name for i in range(arm.model.nsite)}
    assert "phone_mount" in bodies and {"grip_frame", "iphone_main_camera"} <= sites
    assert arm.fingertip_reach == 0.0
