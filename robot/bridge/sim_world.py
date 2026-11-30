"""The tape-in-bowl cell in MuJoCo, for running bridge/iphumi_rollout.py without the robot (bridge/sim_rollout.py).

What is simulated, and where each part comes from:

  arm          the console's model of the YAM with the UMI fingers, the 20 deg plate mount and the phone
               (yam_console.kinematics_core.load_arm(end_effector="umi_phone_plate_20deg"), built from i2rt's MJCF and
               the CAD in yam_umi/), with the phone at the weighed 0.402 kg the bridge runs with.
  motors       what i2rt sends the DM motors: a PD on (target, velocity) with i2rt's kp and kd for the YAM, plus the
               bridge's gravity feed-forward (bridge/mjcf model with the phone at --phone-kg, times --gravity-factor).
               The PD runs inside the motor, so here it is a MuJoCo actuator (its damping integrated implicitly).
               Rotor inertia, friction, a gravity mismatch and the delays of the CAN loop are fitted to the real
               rollout logs by bridge/sim_fit_tracking.py (sim_params.json); without that file they are guesses.
  gripper      the two finger slides driven like the gripper motor (stiff position control, force capped at the
               50 N i2rt's force limiter allows). The TPU fin-ray fingers bend around what they hold; each finger's
               TPU part sits on a sprung slide of its own, so the fingers can close past the tape's 15.5 mm wall to
               the ~10 mm gap the real gripper reads while holding it.
  scene        table, tape roll and bowl measured from the real runs' frames and depth maps
               (bridge/sim_scene/scene.json), with textures cut from the real frames.
  camera       the phone's main camera at the model's iphone_main_camera site with the dataset's intrinsics at
               960 x 720 (what the iPhUMI app streams), JPEG-compressed like the stream, a fixed age; and ARKit-like
               depth at 256 x 192 with the matching intrinsics.

The bridge itself is not re-implemented: bridge/sim_rollout.py runs yam_bridge_server.ChunkExecutor unchanged on
top of SimRobot below, on a virtual clock (VirtualClock).
"""

from __future__ import annotations

import json
import math
import sys
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(HERE), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gravity_model as gm  # noqa: E402
from yam_console import kinematics_core as kc  # noqa: E402

SCENE_DIR = HERE / "sim_scene"  # scene.json and textures_info.json; textures/ is made from real frames, not in git
SIM_OUT = REPO.parent / "training" / "outputs" / "sim"  # what the simulator and its checks write
PARAMS_FILE = HERE / "sim_params.json"
END_EFFECTOR = "umi_phone_plate_20deg"
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
FINGER_JOINTS = ["joint7", "joint8"]
FINGER_TRAVEL = 0.0475  # m of each finger slide from closed to open (the model's joint range)
CAMERA_SITE = "iphone_main_camera"

# Real-robot imperfections that --ideal can remove (sim_rollout.py); inference-latency is handled there.
IDEAL_SWITCHES = ("gravity", "friction", "tracking", "delays", "camera-latency", "inference-latency", "image", "all")

NEAR_M, FAR_M = 0.005, 10.0  # cameras' clipping planes, metres

# --ideal tracking: joint stiffness (N.m/rad) of the stiff drive. Damping is set critical from the arm's inertia.
IDEAL_KP = (8000.0, 8000.0, 8000.0, 1000.0, 1000.0, 1000.0)

# Motor torque limits (N.m): DM4340 on joints 1-3, DM4310 on 4-6 (peak torques from the motor data sheets).
TORQUE_LIMIT = np.array([27.0, 27.0, 27.0, 7.0, 7.0, 7.0])


@dataclass
class Params:
    """Everything about the arm, gripper and camera that is fitted or measured rather than read from a model."""

    kp: list = field(default_factory=lambda: [80.0, 80.0, 80.0, 10.0, 10.0, 10.0])  # i2rt yam_v1.yml
    kd: list = field(default_factory=lambda: [5.0, 5.0, 5.0, 1.5, 1.5, 1.5])
    armature: list = field(default_factory=lambda: [0.02, 0.02, 0.02, 0.003, 0.003, 0.003])
    frictionloss: list = field(default_factory=lambda: [0.3, 0.3, 0.3, 0.06, 0.06, 0.06])
    damping: list = field(default_factory=lambda: [0.0] * 6)
    grav_scale: list = field(default_factory=lambda: [0.0] * 6)  # extra torque = grav_scale * g(q) + grav_offset
    grav_offset: list = field(default_factory=lambda: [0.0] * 6)
    cmd_delay: float = 0.004  # s from the bridge's command to the motor acting on it
    meas_delay: float = 0.004  # s age of the joint reading the bridge gets
    phone_kg: float = 0.402  # the bridge's --phone-kg on the real runs
    gravity_factor: list = field(default_factory=lambda: [1.0, 1.1, 1.1, 1.03, 1.0, 1.0])  # their --gravity-factor
    gripper_kp: float = 20000.0  # N/m on each finger slide
    gripper_kv: float = 60.0  # N.s/m
    gripper_force: float = 50.0  # N, i2rt's gripper force limit
    gripper_friction: float = 2.0  # N, slide friction
    finger_k: float = 6000.0  # N/m, each TPU finger's bending stiffness at the tip
    finger_c: float = 8.0  # N.s/m
    finger_travel: float = 0.008  # m each TPU finger may bend
    physics_dt: float = 0.001
    ff_every: int = 2  # physics steps between gravity feed-forward updates (i2rt's motor loop, ~500 Hz)
    camera_age: float = 0.08  # s from a frame being taken to the rollout reading it
    depth_age: float = 0.10  # s, the depth map one step older than the frame (scene.json table_latency_scan)
    jpeg_quality: int = 85
    blur_px: float = 0.0  # Gaussian blur (sigma, px at 960 x 720) on the camera picture: focus and motion blur
    colour_gain: list = field(default_factory=lambda: [1.0, 1.0, 1.0])  # RGB, applied to the render, then the bias
    colour_bias: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # (0..255), fitted to real frames
    finger_sprites: bool = False  # paste real-photo fingers (sim_finger_sprites.py) over the rendered ones; off: worse on held-out frames
    ideal_gravity: bool = False  # --ideal gravity: the feed-forward is the arm's true gravity, so no sag
    ideal_tracking: bool = False  # --ideal tracking: a very stiff, torque-limited drive (under 1 mm in free air)
    ideal: list = field(default_factory=list)  # which --ideal switches made this set of numbers
    fit: dict = field(default_factory=dict)  # how the numbers above were fitted (sim_fit_tracking.py)

    def idealized(self, names) -> "Params":
        """A copy with real-robot imperfections removed (docs/simulator_properties.md lists them): gravity, friction,
        tracking, delays, camera-latency, image (blur and colour grading), or all."""
        p = Params(**{k: (list(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v))
                      for k, v in asdict(self).items()})
        names = set(names)
        if "all" in names:
            names = set(IDEAL_SWITCHES) - {"all"}
        unknown = names - set(IDEAL_SWITCHES)
        if unknown:
            raise ValueError(f"unknown --ideal switch(es) {sorted(unknown)}; known: {', '.join(IDEAL_SWITCHES)}")
        if "gravity" in names:
            p.ideal_gravity = True
            p.grav_scale, p.grav_offset = [0.0] * 6, [0.0] * 6
        if "friction" in names:
            p.frictionloss, p.damping = [0.0] * 6, [0.0] * 6
        if "tracking" in names:  # a very stiff drive (Plant sets its damping): exact in free air, still only the
            p.ideal_tracking = True  # motors' torque against anything it runs into
            p.kp = list(IDEAL_KP)
        if "delays" in names:
            p.cmd_delay = p.meas_delay = 0.0
        if "camera-latency" in names:
            p.camera_age = p.depth_age = 0.0
        if "image" in names:
            p.blur_px, p.colour_gain, p.colour_bias = 0.0, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]
        p.ideal = sorted(names)
        return p

    @classmethod
    def load(cls, path: Optional[Path] = PARAMS_FILE) -> "Params":
        p = cls()
        if path is not None and Path(path).is_file():
            for k, v in json.loads(Path(path).read_text()).items():
                if hasattr(p, k):
                    setattr(p, k, v)
        return p

    def save(self, path: Path = PARAMS_FILE) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1))


# ------------------------------------------------------------------ the scene, measured


@dataclass
class Scene:
    """Sizes in metres, poses in the arm's base frame. Defaults: scene.json (see the module docstring)."""

    table_plane: tuple = (0.0289, 0.0170, -0.0278)  # z = a x + b y + c
    table_far_x: float = 0.708
    seam_x: float = 0.38
    table_right_y: float = -0.32
    tape_outer_d: float = 0.107
    tape_core_outer_d: float = 0.0825
    tape_inner_d: float = 0.0759
    tape_height: float = 0.036  # 1.41 in roll; the fits give 37.7 (35.5-40.5) mm from images, 34.8 mm from depth
    tape_mass: float = 0.135
    bowl_rim_d: float = 0.157
    bowl_height: float = 0.0607
    bowl_foot_d: float = 0.078
    bowl_p: float = 1.83
    bowl_wall: float = 0.004
    bowl_floor: float = 0.010
    bowl_mass: float = 0.40
    light: tuple = (0.50, 0.37, 0.42, 0.25)  # headlight ambient, headlight diffuse, key light, fill light
    table_gain: float = 1.0
    key_light: tuple = (-0.35, 0.15, 1.3)  # centre of the four shadow-casting lamps, aimed at (0.45, 0, 0)
    tape_gain: float = 0.8  # the tape's albedo relative to its photographed colour (tuned on real/sim pairs)  # the table texture's brightness (tuned so the rendered table matches the real frames)
    colours: dict = field(default_factory=lambda: {
        "tape": (0.367, 0.467, 0.688), "core": (0.571, 0.547, 0.508), "bowl": (0.91, 0.886, 0.82),
        "table": (0.759, 0.463, 0.165)})

    @classmethod
    def load(cls) -> "Scene":
        s = cls()
        import os

        if os.environ.get("SIM_KEY_LIGHT"):  # for lighting experiments (sim_visual_probe.py) without editing code
            s.key_light = tuple(float(v) for v in os.environ["SIM_KEY_LIGHT"].split(","))
        if os.environ.get("SIM_TAPE_HEIGHT"):
            s.tape_height = float(os.environ["SIM_TAPE_HEIGHT"])
        f = SCENE_DIR / "scene.json"
        if f.is_file():
            d = json.loads(f.read_text())
            s.table_plane = tuple(d["table"]["plane_z_eq_ax_by_c"])
            s.table_far_x = d["table"].get("far_edge_x", s.table_far_x)
            t, b = d["tape"], d["bowl"]
            s.tape_outer_d, s.tape_core_outer_d, s.tape_inner_d = t["outer_d"], t["core_outer_d"], t["inner_d"]
            s.bowl_rim_d, s.bowl_height, s.bowl_foot_d = b["rim_outer_d"], b["height"], b["foot_d"]
            s.bowl_p = b.get("profile_exponent", s.bowl_p)
        return s

    def table_z(self, x, y):
        a, b, c = self.table_plane
        return a * np.asarray(x) + b * np.asarray(y) + c

    def table_normal(self) -> np.ndarray:
        a, b, _ = self.table_plane
        n = np.array([-a, -b, 1.0])
        return n / np.linalg.norm(n)

    def table_R(self) -> np.ndarray:
        """Rotation taking world z to the table's normal (smallest turn)."""
        n = self.table_normal()
        v = np.cross([0, 0, 1.0], n)
        s, c = np.linalg.norm(v), n[2]
        if s < 1e-12:
            return np.eye(3)
        k = v / s
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + s * K + (1 - c) * K @ K

    def bowl_r(self, h):
        """Outer radius of the bowl at height h above its foot."""
        H, R0, R1, p = self.bowl_height, self.bowl_foot_d / 2, self.bowl_rim_d / 2, self.bowl_p
        h = np.clip(np.asarray(h, dtype=float), 0.0, H)
        return R0 + (R1 - R0) * (1 - (1 - h / H) ** p) ** (1 / p)


def _quat_of(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(9))
    return q


def _ring_mesh(r_in, r_out, z0, z1, n=64, faces=("out", "in", "top", "bottom")):
    """Vertices and triangles of a hollow cylinder's surfaces (any subset), outward normals."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    verts, tris = [], []

    def quad_strip(p0, p1, flip):
        base = len(verts)
        verts.extend(p0)
        verts.extend(p1)
        for i in range(n):
            j = (i + 1) % n
            t1, t2 = (base + i, base + j, base + n + j), (base + i, base + n + j, base + n + i)
            tris.extend([t1, t2] if not flip else [t1[::-1], t2[::-1]])

    for f in faces:
        if f == "out":
            quad_strip(np.c_[r_out * c, r_out * s, np.full(n, z0)], np.c_[r_out * c, r_out * s, np.full(n, z1)], False)
        elif f == "in":
            quad_strip(np.c_[r_in * c, r_in * s, np.full(n, z0)], np.c_[r_in * c, r_in * s, np.full(n, z1)], True)
        elif f == "top":
            quad_strip(np.c_[r_out * c, r_out * s, np.full(n, z1)], np.c_[r_in * c, r_in * s, np.full(n, z1)], False)
        elif f == "bottom":
            quad_strip(np.c_[r_out * c, r_out * s, np.full(n, z0)], np.c_[r_in * c, r_in * s, np.full(n, z0)], True)
    return np.array(verts, dtype=float), np.array(tris, dtype=int)


def _lathe_mesh(profile, n=72):
    """A surface of revolution through (r, z) points, in order, outward normals for a profile going up the outside."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    verts, tris = [], []
    for r, z in profile:
        for ang in a:
            verts.append((r * math.cos(ang), r * math.sin(ang), z))
    for k in range(len(profile) - 1):
        for i in range(n):
            j = (i + 1) % n
            p, q = k * n, (k + 1) * n
            tris.append((p + i, p + j, q + j))
            tris.append((p + i, q + j, q + i))
    return np.array(verts, dtype=float), np.array(tris, dtype=int)


def _add_mesh(spec, name, verts, tris):
    m = spec.add_mesh()
    m.name = name
    m.uservert = verts.reshape(-1).tolist()
    m.userface = tris.reshape(-1).tolist()
    return m


def _quad_mesh(spec, name, corners, uv):
    """A textured quad: 4 corners (counter-clockwise seen from the front) with their texture coordinates."""
    m = spec.add_mesh()
    m.name = name
    m.uservert = np.asarray(corners, dtype=float).reshape(-1).tolist()
    m.userface = [0, 1, 2, 0, 2, 3]
    m.usertexcoord = np.asarray(uv, dtype=float).reshape(-1).tolist()
    return m


ARM_COLLIDE = (2, 0)  # contype, conaffinity: the arm and gripper hit the world, never themselves
WORLD_COLLIDE = (1, 3)  # the table, tape and bowl hit each other and the arm


def build_spec(params: Params, scene: Optional[Scene] = None, background: bool = True) -> mujoco.MjSpec:
    """The console's UMI arm model plus motors, sprung TPU fingers and (with ``scene``) the cell around it."""
    arm = kc.load_arm(end_effector=END_EFFECTOR)
    spec = mujoco.MjSpec.from_file(arm.xml_path)
    spec.option.timestep = params.physics_dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 5.0
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1440
    spec.visual.quality.shadowsize = 4096

    phone = spec.body(gm.PHONE_BODY)
    if phone is not None and phone.mass > 0:
        phone.inertia = (np.asarray(phone.inertia) * params.phone_kg / phone.mass).tolist()
        phone.mass = params.phone_kg

    for i, name in enumerate(ARM_JOINTS):
        j = spec.joint(name)
        j.armature = params.armature[i]
        j.frictionloss = params.frictionloss[i]
        j.damping = [params.damping[i], 0.0, 0.0]
        a = spec.add_actuator()
        a.name = f"motor{i + 1}"
        a.target = name
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = params.kp[i]
        a.biasprm[0:3] = [0.0, -params.kp[i], -params.kd[i]]
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.forcerange = [-TORQUE_LIMIT[i], TORQUE_LIMIT[i]]

    # Fingers: the slides are the gripper motor; the TPU part of each finger rides a sprung slide of its own.
    _material(spec, "tpu", rgba=(0.10, 0.10, 0.11, 1), specular=0.6, shininess=0.6)  # black printed TPU, ribs catch light
    for side, jname in (("left", "joint7"), ("right", "joint8")):
        j = spec.joint(jname)
        j.frictionloss = params.gripper_friction
        a = spec.add_actuator()
        a.name = f"finger_{side}"
        a.target = jname
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = params.gripper_kp
        a.biasprm[0:3] = [0.0, -params.gripper_kp, -params.gripper_kv]
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.forcerange = [-params.gripper_force, params.gripper_force]
        tip = spec.body(f"tip_{side}")
        g_old = spec.geom(f"umi_tpu_finger_{side}")
        pad = tip.add_body()
        pad.name = f"tpu_pad_{side}"
        pad.mass = 0.043  # the TPU finger's sliced mass (umi_model.SLICED_MASS_KG)
        pad.inertia = [2e-5, 2e-5, 2e-5]
        pad.explicitinertial = True
        if tip.explicitinertial and tip.mass > 0.06:
            tip.mass = tip.mass - 0.043
        pj = pad.add_joint()
        pj.name = f"tpu_bend_{side}"
        pj.type = mujoco.mjtJoint.mjJNT_SLIDE
        pj.axis = j.axis
        pj.range = [0.0, params.finger_travel]
        pj.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        pj.stiffness = [params.finger_k, 0.0, 0.0]
        pj.damping = [params.finger_c, 0.0, 0.0]
        pj.armature = 0.01
        g = pad.add_geom()
        g.name = f"tpu_finger_{side}"
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = g_old.meshname
        g.pos, g.quat = g_old.pos, g_old.quat
        g.material = "tpu"
        g.friction = [1.3, 0.02, 0.002]
        g.condim = 4
        g.solref = [0.004, 1.0]
        g.contype, g.conaffinity = ARM_COLLIDE
        g.mass = 0.0
        spec.delete(g_old)

    for g in spec.geoms:
        if g.name.startswith("tpu_finger_"):
            continue
        g.contype, g.conaffinity = ARM_COLLIDE
        g.solref = [0.004, 1.0]
        if "iphone" in g.name:
            g.rgba = [0.12, 0.12, 0.13, 1]
        elif g.name.startswith("umi_adapter") or g.name.startswith("phone_plate") or g.name == "wrist_ring":
            g.rgba = [0.15, 0.15, 0.16, 1]
        elif g.name.startswith("i2rt_rack") or g.type == mujoco.mjtGeom.mjGEOM_MESH:
            g.rgba = [0.10, 0.10, 0.11, 1]

    # The phone's main camera: OpenCV axes at the site -> MuJoCo's camera looks down its -z with y up.
    m0 = spec.compile()
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    sid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, CAMERA_SITE)
    bid = m0.site_bodyid[sid]
    R_site_in_body = d0.xmat[bid].reshape(3, 3).T @ d0.site_xmat[sid].reshape(3, 3)
    p_site_in_body = d0.xmat[bid].reshape(3, 3).T @ (d0.site_xpos[sid] - d0.xpos[bid])
    for name, (w, h) in (("phone_main", (960, 720)), ("phone_depth", (256, 192))):
        cam = spec.body(m0.body(bid).name).add_camera()
        cam.name = name
        cam.pos = p_site_in_body.tolist()
        cam.quat = _quat_of(R_site_in_body @ np.diag([1.0, -1.0, -1.0])).tolist()
        K = camera_K(w, h)
        cam.resolution = [w, h]
        cam.focal_pixel = [float(K[0]), float(K[1])]
        cam.principal_pixel = [float(K[2] - (w - 1) / 2), float(-(K[3] - (h - 1) / 2))]
        cam.sensor_size = [float(w), float(h)]

    if scene is not None:
        _add_scene(spec, scene, background)
    return spec


def camera_K(w: int, h: int) -> np.ndarray:
    """fx, fy, cx, cy of the phone's main camera at w x h (dataset K_main at 1920 x 1440, pixel centres at integers)."""
    fx, cx, cy = 1426.5668, 965.01587, 719.81415
    sx, sy = w / 1920.0, h / 1440.0
    return np.array([fx * sx, fx * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5])


def _texture(spec, name, path=None, rgb=None, w=64, h=64):
    t = spec.add_texture()
    t.name = name
    t.type = mujoco.mjtTexture.mjTEXTURE_2D
    if path is not None:
        t.file = str(path)
    else:
        t.builtin = mujoco.mjtBuiltin.mjBUILTIN_FLAT
        t.rgb1 = list(rgb)
        t.rgb2 = list(rgb)
        t.width, t.height = w, h
    return t


def _material(spec, name, rgba=(1, 1, 1, 1), texture=None, specular=0.1, shininess=0.1, reflectance=0.0,
              texrepeat=None, texuniform=False):
    m = spec.add_material()
    m.name = name
    m.rgba = list(rgba)
    m.specular, m.shininess, m.reflectance = specular, shininess, reflectance
    if texture is not None:
        roles = [""] * int(mujoco.mjtTextureRole.mjNTEXROLE)
        roles[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = texture
        m.textures = roles
    if texrepeat is not None:
        m.texrepeat = list(texrepeat)
    m.texuniform = texuniform
    return m


def _add_scene(spec: mujoco.MjSpec, s: Scene, background: bool) -> None:
    wb = spec.worldbody
    tex = SCENE_DIR / "textures"
    # ---- light: warm indoor light, mostly diffuse from overhead and a little from the front left (lighting.json)
    spec.visual.headlight.ambient = [s.light[0]] * 3
    spec.visual.headlight.diffuse = [s.light[1]] * 3
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    # the key light is above and behind the arm, so the gripper's soft shadow falls ahead of it on the table, as in
    # the real frames taken close to the tape
    # (four shadow-casting lights spread over 0.7 m: their four hard shadows average into a soft one)
    kx, ky, kz = s.key_light
    keys = [((kx + dx, ky + dy, kz), (0.45 - kx - dx, -ky - dy, -kz), s.light[2] / 4, True)
            for dx in (-0.35, 0.35) for dy in (-0.35, 0.35)]
    for pos, dirn, diff, shadow in keys + [((0.9, -0.6, 1.4), (-0.3, 0.4, -1.0), s.light[3], False)]:
        lt = wb.add_light()
        lt.pos = list(pos)
        lt.dir = list(dirn)
        lt.diffuse = [diff, diff * 0.97, diff * 0.9]
        lt.specular = [0.15, 0.15, 0.15]
        lt.castshadow = shadow
        lt.bulbradius = 0.25
        lt.cutoff = 70
        lt.attenuation = [1, 0, 0]
    # ---- table: one slab whose top is the measured plane
    wood_png = next((tex / n for n in ("table_wood_flat.png", "table_wood.png") if (tex / n).is_file()), None)
    wood = _texture(spec, "wood", path=wood_png) if wood_png is not None else None
    _material(spec, "table", rgba=(s.table_gain,) * 3 + (1,) if wood is not None else (*s.colours["table"], 1),
              texture="wood" if wood is not None else None, specular=0.25, shininess=0.3, reflectance=0.02)
    R = s.table_R()
    x0, x1, y0, y1 = -0.35, s.table_far_x, s.table_right_y, 0.70  # the edge on the arm's side is never seen
    tw, th = 0.348, 0.284  # the wood crop (0.174 x 0.142 m, mirrored 2 x 2 so it tiles seamlessly; columns = +x, rows = -y)
    corners_local = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]])
    c0 = np.array([0.0, 0.0, s.table_z(0.0, 0.0)])
    corners = c0 + corners_local @ R.T
    uv = np.c_[corners_local[:, 0] / tw, -corners_local[:, 1] / th]
    _quad_mesh(spec, "table_top", corners, uv)
    g = wb.add_geom()
    g.name = "table_top_visual"
    g.type = mujoco.mjtGeom.mjGEOM_MESH
    g.meshname = "table_top"
    g.material = "table"
    g.contype = g.conaffinity = 0
    g.group = 1
    # the joint between the two tables, a thin dark line along y at x = 0.38 (scene.json seam_x)
    seam = wb.add_geom()
    seam.name = "table_seam"
    seam.type = mujoco.mjtGeom.mjGEOM_BOX
    seam.size = [0.0008, (y1 - y0) / 2, 0.0003]
    seam.pos = (c0 + R @ np.array([s.seam_x, (y0 + y1) / 2, 0.0])).tolist()
    seam.quat = _quat_of(R).tolist()
    seam.rgba = [0.25, 0.13, 0.05, 1]
    seam.contype = seam.conaffinity = 0
    seam.group = 1
    t = wb.add_geom()
    t.name = "table"
    t.type = mujoco.mjtGeom.mjGEOM_BOX
    t.size = [(x1 - x0) / 2, (y1 - y0) / 2, 0.02]
    centre_local = np.array([(x0 + x1) / 2, (y0 + y1) / 2, -0.02])
    t.pos = (c0 + R @ centre_local).tolist()
    t.quat = _quat_of(R).tolist()
    t.rgba = [0, 0, 0, 0]
    t.contype, t.conaffinity = WORLD_COLLIDE
    t.friction = [0.45, 0.005, 0.0001]
    t.solref = [0.004, 1.0]
    t.group = 3
    # ---- the room behind the table: the real start frame of run 234652 on a card 1.5 m out along its view
    info_f = SCENE_DIR / "textures_info.json"
    if background and (tex / "background_full_frame.png").is_file() and info_f.is_file():
        bg = json.loads(info_f.read_text())["background"]
        T = np.array(bg["camera_pose_base"], dtype=float)
        K = np.array(bg["K_960x720"], dtype=float)
        D = 1.5
        px = np.array([[-0.5, 719.5], [959.5, 719.5], [959.5, -0.5], [-0.5, -0.5]])  # image corners, CCW from front
        rays = np.c_[(px[:, 0] - K[0, 2]) / K[0, 0], (px[:, 1] - K[1, 2]) / K[1, 1], np.ones(4)] * D
        corners = (T[:3, :3] @ rays.T).T + T[:3, 3]
        uvb = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=float)
        _texture(spec, "room", path=tex / "background_full_frame.png")
        _material(spec, "room", texture="room", specular=0.0, shininess=0.0)
        _quad_mesh(spec, "room_card", corners, uvb)
        g = wb.add_geom()
        g.name = "room"
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = "room_card"
        g.material = "room"
        g.contype = g.conaffinity = 0
        g.group = 1
        g.rgba = [1, 1, 1, 1]
    # behind and below the card: the room's wall and carpet, so no view shows empty black
    for name, size, pos, rgba in (("wall", [0.02, 3.0, 1.5], [2.6, 0.0, 0.5], [0.80, 0.78, 0.74, 1]),
                                  ("floor", [3.0, 3.0, 0.01], [1.0, 0.0, -0.54], [0.22, 0.21, 0.19, 1])):
        g = wb.add_geom()
        g.name = f"room_{name}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size, g.pos, g.rgba = size, pos, rgba
        g.contype, g.conaffinity = WORLD_COLLIDE if name == "floor" else (0, 0)  # what falls off the table lands
        g.group = 1
    # ---- tape roll: blue tape wound on a beige core, lying flat
    _material(spec, "tape_blue", rgba=tuple(np.asarray(s.colours["tape"]) * s.tape_gain) + (1,), specular=0.1,
              shininess=0.1)
    _material(spec, "tape_core", rgba=(*s.colours["core"], 1), specular=0.05, shininess=0.05)
    r_in, r_core, r_out, h = s.tape_inner_d / 2, s.tape_core_outer_d / 2, s.tape_outer_d / 2, s.tape_height
    tape = wb.add_body()
    tape.name = "tape"
    tape.add_freejoint().name = "tape_free"
    for nm, (verts, tris), mat in (
            ("tape_side", _ring_mesh(r_in, r_out, 0, h, faces=("out",)), "tape_blue"),
            ("tape_faces", _ring_mesh(r_core, r_out, 0, h, faces=("top", "bottom")), "tape_blue"),
            ("core_faces", _ring_mesh(r_in, r_core, 0, h, faces=("top", "bottom")), "tape_core"),
            ("core_inside", _ring_mesh(r_in, r_out, 0, h, faces=("in",)), "tape_core")):
        _add_mesh(spec, nm, verts, tris)
        g = tape.add_geom()
        g.name = nm
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = nm
        g.material = mat
        g.contype = g.conaffinity = 0
        g.group = 1
        g.mass = 0
    n_seg = 24
    seg_len = 2 * r_out * math.tan(math.pi / n_seg)
    for i in range(n_seg):
        a = 2 * math.pi * i / n_seg
        g = tape.add_geom()
        g.name = f"tape_wall_{i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [(r_out - r_in) / 2, seg_len / 2, h / 2]
        rc = (r_out + r_in) / 2
        g.pos = [rc * math.cos(a), rc * math.sin(a), h / 2]
        g.quat = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
        g.contype, g.conaffinity = WORLD_COLLIDE
        g.friction = [0.8, 0.005, 0.0001]
        g.solref = [0.004, 1.0]
        g.group = 3
        g.rgba = [0, 0, 1, 0.3]
        g.mass = s.tape_mass / n_seg
    # ---- bowl: white glazed ceramic, profile measured from its silhouette, inside assumed (5 mm wall, 10 mm floor)
    _material(spec, "bowl", rgba=(*s.colours["bowl"], 1), specular=0.6, shininess=0.7, reflectance=0.05)
    H, wall, floor = s.bowl_height, s.bowl_wall, s.bowl_floor
    hs = np.linspace(0, H, 14)
    outer = [(0.0, 0.0)] + [(float(s.bowl_r(z)), float(z)) for z in hs]
    inner_h = np.linspace(H, floor, 12)
    inner = [(float(s.bowl_r(z) - wall), float(z)) for z in inner_h] + [(0.0, floor)]
    _add_mesh(spec, "bowl_mesh", *_lathe_mesh(outer + inner))
    bowl = wb.add_body()
    bowl.name = "bowl"
    bowl.add_freejoint().name = "bowl_free"
    g = bowl.add_geom()
    g.name = "bowl_visual"
    g.type = mujoco.mjtGeom.mjGEOM_MESH
    g.meshname = "bowl_mesh"
    g.material = "bowl"
    g.contype = g.conaffinity = 0
    g.group = 1
    g.mass = 0
    n_seg, n_lay = 28, 4
    parts = [("bowl_floor", mujoco.mjtGeom.mjGEOM_CYLINDER, [s.bowl_foot_d / 2 + 0.006, floor / 2, 0], [0, 0, floor / 2],
              [1, 0, 0, 0], 0.4)]
    for k in range(n_lay):
        za, zb = floor + (H - floor) * k / n_lay, floor + (H - floor) * (k + 1) / n_lay
        ra, rb = float(s.bowl_r(za)) - wall / 2, float(s.bowl_r(zb)) - wall / 2
        slope = math.atan2(rb - ra, zb - za)
        seg_l = 2 * max(ra, rb) * math.tan(math.pi / n_seg) * 1.05
        length = math.hypot(rb - ra, zb - za)
        for i in range(n_seg):
            a = 2 * math.pi * i / n_seg
            Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            Ry = np.array([[math.cos(slope), 0, math.sin(slope)], [0, 1, 0], [-math.sin(slope), 0, math.cos(slope)]])
            rc = (ra + rb) / 2
            parts.append((f"bowl_wall_{k}_{i}", mujoco.mjtGeom.mjGEOM_BOX, [wall / 2, seg_l / 2, length / 2],
                          [rc * math.cos(a), rc * math.sin(a), (za + zb) / 2], _quat_of(Rz @ Ry).tolist(), 0.6 / (n_lay * n_seg)))
    lower = float(s.bowl_r(floor / 2))
    parts.append(("bowl_foot", mujoco.mjtGeom.mjGEOM_CYLINDER, [min(lower, s.bowl_foot_d / 2 + 0.01), floor / 2, 0],
                  [0, 0, floor / 2], [1, 0, 0, 0], 0.0))
    for name, typ, size, pos, quat, share in parts:
        g = bowl.add_geom()
        g.name = name
        g.type = typ
        g.size = size
        g.pos = pos
        g.quat = quat
        g.contype, g.conaffinity = WORLD_COLLIDE
        g.friction = [0.35, 0.005, 0.0001]
        g.solref = [0.004, 1.0]
        g.group = 3
        g.rgba = [1, 0, 0, 0.3]
        g.mass = s.bowl_mass * share


# ------------------------------------------------------------------ the plant: physics, motors, delays


class Plant:
    """The arm in MuJoCo under i2rt's motor commands. ``command`` takes what ChunkExecutor sends; ``advance`` runs
    physics; ``measured`` is what the bridge reads back (its age is ``meas_delay``)."""

    def __init__(self, params: Params, scene: Optional[Scene] = None, background: bool = True, q0=None):
        self.p = params
        self.scene = scene
        self.spec = build_spec(params, scene, background)
        self.model = self.spec.compile()
        # MuJoCo's clipping planes are fractions of the model's size (9 m here, the room's wall and floor): the
        # default near plane was 92 mm, so a camera closer than that to the tape saw through it. 5 mm and 10 m
        # instead; the depth buffer still resolves well under 0.1 mm at the table's 0.2-1.5 m.
        ext = float(self.model.stat.extent)
        self.model.vis.map.znear = NEAR_M / ext
        self.model.vis.map.zfar = FAR_M / ext
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.jadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in ARM_JOINTS])
        self.dadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in ARM_JOINTS])
        self.fadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in FINGER_JOINTS])
        self.fdadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in FINGER_JOINTS])
        self.act_arm = np.arange(6)
        self.act_fing = np.array([6, 7])
        # the bridge's gravity feed-forward: its own exported model with the phone at --phone-kg, times the factor
        self.kdl = mujoco.MjModel.from_xml_path(str(gm.model_path(END_EFFECTOR)))
        payload = gm.Payload(self.kdl)
        payload.set(phone_on=True, phone_kg=params.phone_kg)
        self.kdl_data = mujoco.MjData(self.kdl)
        self.gf = np.asarray(params.gravity_factor, dtype=float)
        # the true gravity of this plant, for the fitted mismatch term
        self.g_data = mujoco.MjData(self.model)
        self.t = 0.0
        self.cmd_queue = []  # (time it reaches the motor, pos[7], vel[7])
        self.cmd = None
        self.hist_t, self.hist_q = [], []  # measured history for meas_delay
        q0 = np.zeros(7) if q0 is None else np.asarray(q0, dtype=float)
        if params.ideal_tracking:
            self._stiff_damping()
        self.reset(q0)

    def _stiff_damping(self) -> None:
        """--ideal tracking: critical damping for the stiff drive, from the arm's inertia at its home pose."""
        m = self.model
        d = mujoco.MjData(m)
        d.qpos[self.jadr] = [0.0, 0.445, 0.14, 0.096, 0.0, 0.0]
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        inertia = np.diag(M)[self.dadr]
        self.p.kd = [float(2.0 * math.sqrt(k * i)) for k, i in zip(self.p.kp, inertia)]
        for i in range(6):
            m.actuator_gainprm[i, 0] = self.p.kp[i]
            m.actuator_biasprm[i, :3] = [0.0, -self.p.kp[i], -self.p.kd[i]]

    def set_params(self, params: Params) -> None:
        """Change the fitted numbers in the compiled model (no rebuild)."""
        self.p = params
        m = self.model
        m.dof_armature[self.dadr] = params.armature
        m.dof_frictionloss[self.dadr] = params.frictionloss
        m.dof_damping[self.dadr] = params.damping
        for i in range(6):
            m.actuator_gainprm[i, 0] = params.kp[i]
            m.actuator_biasprm[i, :3] = [0.0, -params.kp[i], -params.kd[i]]
        for i in self.act_fing:
            m.actuator_gainprm[i, 0] = params.gripper_kp
            m.actuator_biasprm[i, :3] = [0.0, -params.gripper_kp, -params.gripper_kv]
            m.actuator_forcerange[i] = [-params.gripper_force, params.gripper_force]
        m.dof_frictionloss[self.fdadr] = params.gripper_friction
        self.gf = np.asarray(params.gravity_factor, dtype=float)

    # ---- state
    def reset(self, q7, objects: Optional[dict] = None) -> None:
        d, m = self.data, self.model
        mujoco.mj_resetData(m, d)
        d.qpos[self.jadr] = q7[:6]
        d.qpos[self.fadr] = np.clip(q7[6], 0, 1) * FINGER_TRAVEL
        if objects:
            for name, (pos, yaw) in objects.items():
                jid = m.joint(f"{name}_free").id
                a = m.jnt_qposadr[jid]
                d.qpos[a:a + 3] = pos
                d.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        mujoco.mj_forward(m, d)
        self.cmd = (np.asarray(q7, dtype=float).copy(), np.zeros(7))
        self.cmd_queue = []
        self.hist_t, self.hist_q = [self.t], [self.q7()]
        self._apply_cmd()

    def q7(self) -> np.ndarray:
        d = self.data
        g = float(np.mean(d.qpos[self.fadr])) / FINGER_TRAVEL
        return np.r_[d.qpos[self.jadr], g]

    def measured(self) -> np.ndarray:
        """The joints as the bridge reads them: the state ``meas_delay`` ago."""
        t = self.t - self.p.meas_delay
        ts = self.hist_t
        if t >= ts[-1] or len(ts) == 1:
            return self.hist_q[-1].copy()
        i = int(np.searchsorted(ts, t))
        if i == 0:
            return self.hist_q[0].copy()
        w = (t - ts[i - 1]) / max(ts[i] - ts[i - 1], 1e-12)
        return (1 - w) * self.hist_q[i - 1] + w * self.hist_q[i]

    # ---- motors
    def command(self, pos, vel) -> None:
        self.cmd_queue.append((self.t + self.p.cmd_delay, np.asarray(pos, dtype=float).copy(),
                               np.asarray(vel, dtype=float).copy()))

    def _apply_cmd(self) -> None:
        pos, vel = self.cmd
        kp, kd = np.asarray(self.p.kp), np.asarray(self.p.kd)
        d = self.data
        # kp (q* - q) + kd (v* - v) = kp (q* + kd/kp v* - q) - kd v : the actuator does the last two terms
        d.ctrl[self.act_arm] = pos[:6] + kd / kp * vel[:6]
        d.ctrl[self.act_fing] = np.clip(pos[6], 0.0, 1.0) * FINGER_TRAVEL

    def _feedforward(self) -> None:
        d = self.data
        q = d.qpos[self.jadr]
        g_model = gm.gravity(self.kdl, q, self.kdl_data)  # the arm's gravity torque (same masses as this plant)
        d.qfrc_applied[:] = 0.0
        if self.p.ideal_gravity:  # perfect compensation: exactly the arm's own gravity, no factor, no mismatch
            d.qfrc_applied[self.dadr] = g_model
            return
        # the bridge's feed-forward (its model times --gravity-factor), minus the fitted mismatch between that
        # model and the real arm (masses, cable drag, motor offsets): what makes the real arm sag
        gs, go = np.asarray(self.p.grav_scale), np.asarray(self.p.grav_offset)
        d.qfrc_applied[self.dadr] = g_model * self.gf - gs * g_model - go

    def advance(self, dt: float, on_step=None) -> None:
        """Run physics for dt seconds (whole physics steps), applying commands when they reach the motors."""
        n = max(1, int(round(dt / self.p.physics_dt)))
        k = 0
        while k < n:
            while self.cmd_queue and self.cmd_queue[0][0] <= self.t + 1e-9:
                _, pos, vel = self.cmd_queue.pop(0)
                self.cmd = (pos, vel)
                self._apply_cmd()
            self._feedforward()
            steps = min(self.p.ff_every, n - k)
            if self.cmd_queue:
                steps = max(1, min(steps, int(math.ceil((self.cmd_queue[0][0] - self.t) / self.p.physics_dt - 1e-9))))
            mujoco.mj_step(self.model, self.data, nstep=steps)
            self.t += steps * self.p.physics_dt
            k += steps
            self.hist_t.append(self.t)
            self.hist_q.append(self.q7())
            if on_step is not None:
                on_step(self)
        if len(self.hist_t) > 400:
            del self.hist_t[:-200]
            del self.hist_q[:-200]


class SimRobot:
    """i2rt's Robot protocol on the Plant, as yam_bridge_server.ChunkExecutor uses it. Joint limits, gripper index and
    gains are what get_yam_robot(sim=True) reports, i.e. what the bridge's --sim mode would use."""

    def __init__(self, plant: Plant):
        self.plant = plant
        from i2rt.robots.get_robot import get_yam_robot
        from i2rt.robots.utils import ArmType, GripperType

        ref = get_yam_robot(channel="sim", arm_type=ArmType.from_string_name("yam"),
                            gripper_type=GripperType.from_string_name("linear_4310"), sim=True)
        self._info = dict(ref.get_robot_info())
        ref.close()
        self._info.update({"kp": np.r_[plant.p.kp, 20.0], "kd": np.r_[plant.p.kd, 0.5],
                           "gravity_comp_factor": np.r_[plant.p.gravity_factor, 1.0], "sim": True})
        self.sent = []  # (time, pos, vel) of every command, for checks

    def num_dofs(self) -> int:
        return 7

    def get_robot_info(self) -> dict:
        return dict(self._info)

    def get_joint_pos(self) -> np.ndarray:
        return self.plant.measured()

    def command_joint_state(self, joint_state: dict) -> None:
        self.plant.command(joint_state["pos"], joint_state.get("vel", np.zeros(7)))

    def get_observations(self) -> dict:
        q = self.plant.measured()
        return {"joint_pos": q[:6], "joint_vel": self.plant.data.qvel[self.plant.dadr].copy(),
                "joint_eff": self.plant.data.actuator_force[:6].copy(), "gripper_pos": q[6:7]}

    def get_motor_torques(self):
        return None

    def close(self) -> None:
        pass


# ------------------------------------------------------------------ the virtual clock


class VirtualClock:
    """time.monotonic / time.time / time.sleep for a whole run, with the bridge's servo loop in lockstep.

    Only sleeping moves time. The bridge's control thread (ChunkExecutor._loop, unchanged) sleeps until its next servo
    tick: here that hands control back and waits until the clock has reached that tick. Any other thread that sleeps
    (the rollout's loop, the policy's latency) moves the clock forward, and on the way physics runs and the bridge
    gets every servo tick it is due, in order. ``pace`` > 0 keeps the clock from running more than that many times
    faster than the wall clock (for --step-mode, where the loop polls while you think)."""

    def __init__(self, plant: Plant, servo_dt: float, start: float = 1000.0, on_tick=None, pace: float = 0.0):
        import time as _time

        self._real = (_time.monotonic, _time.sleep, _time.time)
        self.plant = plant
        self.now = float(start)
        self.servo_dt = servo_dt
        self.exec_thread = None
        self._go = threading.Semaphore(0)
        self._idle = threading.Semaphore(0)
        self.t0 = None  # the executor's t0, once it exists
        self.on_tick = on_tick
        self.pace = pace
        self._wall0 = self._real[0]()
        self._v0 = self.now
        self.lock = threading.RLock()
        self.base = self.now - plant.t  # clock time at which the plant's time is 0

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return 1.7e9 + self.now

    def sleep(self, s: float) -> None:
        if threading.current_thread() is self.exec_thread:
            self._idle.release()  # the servo loop is waiting for its next tick: hand control back
            self._go.acquire()
            return
        self.advance(max(float(s), 0.0))

    def attach(self, executor) -> None:
        """Run executor's control thread in lockstep: call before executor.start()."""
        self.t0 = executor.t0
        self.exec_thread = executor.thread

    def started(self) -> None:
        """After executor.start(): wait for its first idle (it ran tick 0 or found it is not yet due)."""
        self._idle.acquire()

    def _sync(self) -> None:
        """Physics up to the clock (whole physics steps)."""
        dt = self.plant.p.physics_dt
        n = int(math.floor((self.now - self.base - self.plant.t) / dt + 0.5))
        if n > 0:
            self.plant.advance(n * dt)

    def advance(self, s: float) -> None:
        with self.lock:
            end = self.now + s
            while True:
                if self.t0 is None:
                    nxt = end + 1.0
                else:
                    m = math.floor((self.now - self.t0) / self.servo_dt + 1e-6) + 1
                    nxt = self.t0 + m * self.servo_dt
                if nxt > end + 1e-9:
                    self.now = end
                    self._sync()
                    break
                self.now = max(self.now, nxt + 1e-9)  # just past the tick, so the servo loop counts it
                self._sync()
                if self.exec_thread is not None:
                    self._go.release()
                    self._idle.acquire()
                if self.on_tick is not None:
                    self.on_tick(self.now)
            if self.pace > 0:
                ahead = (self.now - self._v0) / self.pace - (self._real[0]() - self._wall0)
                if ahead > 0.002:
                    self._real[1](ahead)


# ------------------------------------------------------------------ cameras


class Renderer:
    """Renders the phone's main camera (960 x 720) and depth (256 x 192) from a snapshot of the plant's state."""

    def __init__(self, plant: Plant):
        self.plant = plant
        m = plant.model
        self.data = mujoco.MjData(m)
        self.rgb = mujoco.Renderer(m, height=720, width=960)
        self.depth = mujoco.Renderer(m, height=192, width=256)
        self.depth.enable_depth_rendering()
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.opt.sitegroup[:] = 0
        self.cam_main = m.camera("phone_main").id
        self.cam_depth = m.camera("phone_depth").id
        self.snaps = []  # (t, qpos) history for frames taken in the past

    def snapshot(self, t: float) -> None:
        self.snaps.append((t, self.plant.data.qpos.copy()))
        if len(self.snaps) > 300:
            del self.snaps[:-150]

    def _pose_at(self, t: float) -> None:
        if not self.snaps:
            self.data.qpos[:] = self.plant.data.qpos
        else:
            ts = [s[0] for s in self.snaps]
            i = int(np.searchsorted(ts, t, side="right")) - 1
            self.data.qpos[:] = self.snaps[max(i, 0)][1]
        mujoco.mj_forward(self.plant.model, self.data)

    def main(self, t: float) -> np.ndarray:
        """RGB uint8 (720, 960, 3) as the camera saw it at time t."""
        self._pose_at(t)
        self.rgb.update_scene(self.data, camera=self.cam_main, scene_option=self.opt)
        return self.post(self.rgb.render())

    _sprites = None

    def post(self, rgb: np.ndarray) -> np.ndarray:
        """The phone camera's look: blur and the colour grading fitted to real frames, then the real fingers on top
        (sim_finger_sprites.py: the median of real frames at the nearest opening, each finger shifted to where the
        model puts it at the exact opening). Only the fingers come from photos; nothing can sit in front of them."""
        import cv2

        p = self.plant.p
        img = rgb.astype(np.float32)
        if p.blur_px > 0:
            img = cv2.GaussianBlur(img, (0, 0), p.blur_px)
        if p.colour_gain != [1.0, 1.0, 1.0] or p.colour_bias != [0.0, 0.0, 0.0]:
            img = img * np.asarray(p.colour_gain, np.float32) + np.asarray(p.colour_bias, np.float32)
        if p.finger_sprites:
            if Renderer._sprites is None:
                f = SCENE_DIR / "textures" / "finger_sprites.npz"
                Renderer._sprites = dict(np.load(f)) if f.is_file() else {}
            sp = Renderer._sprites
            if sp and "alpha_l" in sp:
                opening = float(np.clip(np.mean(self.data.qpos[self.plant.fadr]) / FINGER_TRAVEL, 0, 1))
                b = int(np.argmin(np.abs(sp["bands"] - opening)))
                top = int(sp["top"])
                src = sp["bgr"][b][..., ::-1].astype(np.float32)
                for side in ("l", "r"):
                    g = sp["grid"]
                    want = np.array([np.interp(opening, g, sp[f"grid_c_{side}"][:, k]) for k in (0, 1)])
                    dx, dy = want - sp[f"c_{side}"][b]
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    h, w = src.shape[:2]
                    a = cv2.warpAffine(sp[f"alpha_{side}"][b].astype(np.float32) / 255.0, M, (w, h))[..., None]
                    s_img = cv2.warpAffine(src, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
                    img[top:] = a * s_img + (1 - a) * img[top:]
        return np.clip(img, 0, 255).astype(np.uint8)

    def depth_map(self, t: float) -> np.ndarray:
        self._pose_at(t)
        self.depth.update_scene(self.data, camera=self.cam_depth, scene_option=self.opt)
        return self.depth.render().astype(np.float32)

    def close(self) -> None:
        self.rgb.close()
        self.depth.close()
