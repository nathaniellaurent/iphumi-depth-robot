"""YAM console: FK, IK, Jacobian and dynamics of the arm in the browser, and a link to the real arm.

Run from the repo root:

    .venv-i2rt/bin/python -m yam_console.explorer                       # model only
    .venv-i2rt/bin/python -m yam_console.explorer --bridge <bridge-host> # and connect to the arm's bridge

then open http://localhost:8094. (This is the old viser console, kept until the new one has the Policy tab;
the new console is ``python -m yam_console.server`` on 8090.)

Without a bridge the sliders and IK move the model. Connected to ``bridge/yam_bridge_server.py`` (in the VM on
can0, or ``--sim`` on the Mac), the solid arm mirrors the real one, the sliders and IK move a ghost, and Send
moves the real arm to the ghost through the bridge's safety limits (see ``arm_link.py``). The console never
opens CAN itself.

The Policy tab (beside Arm) shows what a running policy sends with ``bridge/telemetry_client.py``: camera
frames, each action chunk with its frozen / weighted / new regions, and per action the pose T_i and the
joints q_i = IK(T_i). Record writes it all to ``runs/<date-time>.mcap`` (see ``telemetry.py``).

All the numbers come from ``kinematics_core.py``; this file only draws them. The look is ``theme.py``.
"""

from __future__ import annotations

import argparse
import inspect
import io
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

import mujoco
import numpy as np
import viser

from yam_console import kinematics_core as kc
from yam_console import handheld as hh
from yam_console import panels, tex, theme, umi_model
from yam_console import telemetry as tm
from yam_console.arm_link import ArmLink
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bridge"))
import gravity_model as gm  # noqa: E402

TICK_HZ = 30
PLAYBACK_SECONDS = 3.0  # a full replay takes about this long, whatever the iteration count
MIN_PLAY_RATE = 1.0 / 15.0  # iterations per tick: short traces still show each step for half a second
MIN_STEP_SIZE = 0.05  # smallest IK step size (gain) the slider offers
I2RT_MAX_ITERS = 200  # i2rt's iteration budget at step size 1
HANDHELD_MODES = ["Hidden", "Overlaid on the gripper", "Beside the gripper"]
HANDHELD_BESIDE_M = 0.28  # sideways offset of the "beside" view, along the grip frame's x
MAX_ITERS_CAP = 1000  # enough for the smallest step size; keeps an unreachable goal from stalling the UI
PANEL_WIDTH_PX = 440
ARM_PANEL_WIDTH_PX = 380
DEFAULT_BRIDGE = "127.0.0.1:11400"
SPEED_DEFAULT, SPEED_MIN, SPEED_MAX = 0.25, 0.05, 0.6  # rad/s, peak joint speed of a Send
THEMES = ["System", "Dark", "Light"]  # System follows the macOS appearance of the Mac running the console
SYSTEM_THEME_POLL_S = 2.0
CAMERA_HZ = 15  # most often the Policy tab redraws a camera frame
FRUSTUM_HZ = 4  # most often the 3D frustum's picture changes (it is re-sent whole each time)
FRUSTUM_WIDTH_PX = 192  # the frame painted on the cone, when that is on
FRUSTUM_DEPTH_M = 0.04  # how far the drawn cone reaches out from the camera
FRUSTUM_LINE_PX = 1.5  # cone outline, in screen pixels at any zoom
IPHONE_HFOV_DEG = 69.0  # iPhone 13 Pro main camera, horizontal
CAMERA_SITE = "iphone_main_camera"  # +Z optical axis, +Y down (OpenCV), on the phone end effectors


def system_dark() -> Optional[bool]:
    """macOS appearance of this Mac: True dark, False light, None off macOS. Follows Auto as it switches."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["defaults", "read", "-g", "AppleInterfaceStyle"], capture_output=True, text=True, timeout=2)
    except Exception:
        return None
    return out.stdout.strip() == "Dark"  # the key is absent in light mode


class Explorer:
    def __init__(
        self,
        arm: str = "yam",
        gripper: str = "linear_4310",
        site: str = "grasp_site",
        end_effector: str = "stock",
        port: int = 8094,
        theme_mode: str = "System",
        bridge: str = DEFAULT_BRIDGE,
        dark: Optional[bool] = None,  # older callers: True / False pin Dark / Light
        connect: bool = False,
        telemetry_port: int = tm.DEFAULT_PORT,
    ) -> None:
        if dark is not None:
            theme_mode = "Dark" if dark else "Light"
        self._system_dark = system_dark()
        self._theme_mode = theme_mode
        self._dark = self._want_dark(theme_mode)
        if theme_mode == "System" and self._system_dark is not None:
            threading.Thread(target=self._watch_system_theme, name="SystemTheme", daemon=True).start()
        self.hub = tm.TelemetryHub(telemetry_port)
        self._pol_fk: Optional[np.ndarray] = None  # [H, 4, 4] FK(q_i) of the newest chunk
        self._pol_fk_key: tuple = ()  # (hub chunk_seq, end effector) _pol_fk was computed for
        self._pol_frame_seq = -1
        self._pol_cam_t = 0.0
        self._pol_frustum_t = 0.0
        self._pol_state_step = -1
        self._pol_path = None  # scene handles, made on the first chunk / frame
        self._pol_path_key: tuple = ()
        self._pol_sel = None
        self._pol_frustum = None
        self._pol_frustum_key: tuple = ()  # (aspect, feed shown) the cone was built for
        host, _, bport = bridge.partition(":")
        self.link = ArmLink(host or "127.0.0.1", int(bport or 11400))
        self._link_drawn = None  # (connected, armed, ...) the Arm panel was last drawn for
        self._measured_drawn: Optional[np.ndarray] = None
        # One model per end effector, loaded the first time it is picked.
        self._arms: dict = {}
        self._payloads: dict = {}  # id(model) -> gm.Payload, so the phone switch reaches every loaded model
        self._phone = {"phone_on": True, "phone_kg": 0.0}  # what our own models carry (0 kg: nominal)
        self._bridge_phone_seen = None  # last phone_on the bridge reported, to follow changes made elsewhere
        arm_name = arm
        self._load_arm = lambda key: kc.load_arm(arm_name, gripper, site, key)
        # The UMI parts are built for the yam arm with the linear_4310 gripper only.
        keys = list(umi_model.VARIANTS) if (arm_name, gripper) == ("yam", "linear_4310") else ["stock"]
        self._ee_labels = {umi_model.VARIANTS[k][0]: k for k in keys}
        self._ee_key = end_effector
        self.arm = arm = self._get_arm(end_effector)
        self.rng = np.random.default_rng()
        self.events: "queue.Queue[str]" = queue.Queue()

        self.q = kc.home_q(arm)
        # Start with a goal a short reach away so "Solve" has something to do.
        self.goal = kc.fk(arm, self.q)
        self.goal[:3, 3] += np.array([0.08, 0.12, -0.15])
        self.goal[:3, :3] = kc.axis_angle_R(np.array([0.0, 0.0, 1.0]), np.radians(30.0)) @ self.goal[:3, :3]
        self.trace: kc.IKTrace = kc.solve_ik_trace(arm, self.goal, self.q)
        self.play_idx = 0
        self.playing = False
        self._play_pos = 0.0  # playback position in iterations; fractional so long traces can skip frames
        self._dirty = True
        self._last_html: dict = {}
        self._handheld_nodes: list = []  # scene handles of the handheld UMI's parts
        self._handheld_key: tuple = ()  # (urdf, opacity) they were built for

        self.server = viser.ViserServer(port=port)
        self._apply_theme()
        self.server.gui.main_panel.dock_right()
        self.server.gui.main_panel.set_width(PANEL_WIDTH_PX)
        self.server.initial_camera.position = (0.95, -0.85, 0.75)
        self.server.initial_camera.look_at = (0.15, 0.0, 0.25)
        self._build_scene()
        self._build_gui()
        self._build_arm_panel()
        if connect:
            self.events.put("connect")

    # ------------------------------------------------------------------ scene

    def _get_arm(self, key: str) -> kc.Arm:
        if key not in self._arms:
            self._arms[key] = self._load_arm(key)
            self._apply_phone(self._arms[key])
        return self._arms[key]

    def _apply_phone(self, arm: Optional[kc.Arm] = None) -> None:
        """Phone on/off (and its mass) in our models: the Control section's "needs" and the Dynamics tab."""
        for a in [arm] if arm is not None else list(self._arms.values()):
            pl = self._payloads.setdefault(id(a.model), gm.Payload(a.model))
            if pl.has_phone:
                pl.set(phone_on=self._phone["phone_on"], phone_kg=self._phone["phone_kg"])

    def _add_robot_meshes(self) -> None:
        """(Re)create the scene meshes: the solid arm and its ghost.  Called again on end effector or theme change.

        Solid: the model, or the real arm's measured pose while connected. One graphite material, alternate
        links a shade apart so the chain still reads. Ghost: the pose the sliders and IK aim at, in the accent,
        shown only while connected (otherwise it is the solid arm).
        """
        s, m = self.server.scene, self.arm.model
        for _, handle in getattr(self, "_geoms", []) + getattr(self, "_ghost", []):
            handle.remove()
        self._geoms: List[tuple] = []
        self._ghost: List[tuple] = []
        # The phone's meshes (iphone_body, iphone_camera_bump): hidden on both arms while "Phone on mount" is off.
        self._phone_geoms = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == gm.PHONE_BODY}
        mode = "dark" if self._dark else "light"
        tones = (theme.ROBOT_RGB[mode], theme.ROBOT_ACCENT_RGB[mode])
        depth = np.zeros(m.nbody, dtype=int)
        for b in range(1, m.nbody):
            depth[b] = depth[m.body_parentid[b]] + 1
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = m.geom_dataid[g]
            verts = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]].copy()
            faces = m.mesh_face[m.mesh_faceadr[mesh] : m.mesh_faceadr[mesh] + m.mesh_facenum[mesh]].copy()
            color = tones[depth[m.geom_bodyid[g]] % 2]
            self._geoms.append(
                (g, s.add_mesh_simple(f"/robot/geom_{g}", verts, faces, color=color, visible=self._geom_shown(g)))
            )
            ghost = s.add_mesh_simple(
                f"/ghost/geom_{g}",
                verts,
                faces,
                color=theme.GHOST_RGB,
                opacity=theme.GHOST_OPACITY,
                cast_shadow=False,
                receive_shadow=False,
                visible=False,
            )
            self._ghost.append((g, ghost))
        self._measured_drawn = None

    def _geom_shown(self, g: int) -> bool:
        """False for the phone's meshes while the phone is off the mount."""
        return self._phone["phone_on"] or g not in self._phone_geoms

    def _show_phone(self) -> None:
        """Apply "Phone on mount" to the solid arm now; the ghost follows on the next _draw_scene."""
        for g, handle in self._geoms:
            handle.visible = self._geom_shown(g)
        connected = self._measured() is not None
        for g, handle in self._ghost:
            handle.visible = connected and self._geom_shown(g)

    def _apply_theme(self) -> None:
        """Graphite, light or dark: UI, canvas and grid."""
        theme.apply(self.server, self._dark)
        self.server.scene.set_background_image(theme.canvas_image(self._dark))
        cell, section = theme.GRID["dark" if self._dark else "light"]
        self.server.scene.add_grid(
            "/grid",
            width=1.6,
            height=1.6,
            cell_size=0.1,
            section_size=0.5,
            plane="xy",
            cell_color=cell,
            section_color=section,
        )

    def _build_scene(self) -> None:
        s = self.server.scene
        self._add_robot_meshes()

        self._ee_frame = s.add_frame("/gripper_frame", axes_length=0.07, axes_radius=0.004)
        n_links = len(kc.fk_chain(self.arm, self.q))
        self._link_frames = s.add_batched_axes(
            "/link_frames",
            batched_wxyzs=np.tile([1.0, 0.0, 0.0, 0.0], (n_links, 1)),
            batched_positions=np.zeros((n_links, 3)),
            axes_length=0.04,
            axes_radius=0.002,
        )
        self._joint_labels = [
            s.add_label(f"/joint_labels/{i}", f"J{i + 1}", font_screen_scale=0.8) for i in range(self.arm.n)
        ]
        self._goal = s.add_transform_controls(
            "/goal",
            scale=0.13,
            position=self.goal[:3, 3],
            wxyz=kc.R_to_quat(self.goal[:3, :3]),
        )
        self._goal_synced = (self.goal[:3, 3].copy(), kc.R_to_quat(self.goal[:3, :3]))

    def _measured(self) -> Optional[np.ndarray]:
        """The real arm's joint positions (bridge units) while connected, else None."""
        st = self.link.snapshot()
        if not st.connected or st.joint_pos is None or len(st.joint_pos) < self.arm.n:
            return None
        return st.joint_pos

    def _pose_meshes(self, handles: list, q: np.ndarray, opening: float) -> None:
        arm = self.arm
        arm.set_opening(opening)
        arm.set_q(q)
        d = arm.data
        for g, handle in handles:
            handle.position = d.geom_xpos[g].copy()
            handle.wxyz = kc.R_to_quat(d.geom_xmat[g])

    def _draw_mirror(self) -> None:
        """Pose the solid arm on the measured joints (connected) and show or hide the ghost."""
        measured = self._measured()
        slider_opening = self._opening_synced / 100.0
        if measured is None:
            for _, handle in self._ghost:
                handle.visible = False
            self._measured_drawn = None
            return
        n = self.arm.n
        # Bridge gripper value 0..1 shown as the opening; whether 1 = open on linear_4310 is unchecked (see README).
        opening = float(np.clip(measured[n], 0.0, 1.0)) if len(measured) > n else slider_opening
        self._pose_meshes(self._geoms, measured[:n], opening)
        self._measured_drawn = measured.copy()
        self.arm.set_opening(slider_opening)
        self.arm.set_q(self.q)

    def _draw_scene(self) -> None:
        arm, s = self.arm, self.server.scene
        connected = self._measured() is not None
        # The pose being edited: the solid arm offline, the ghost while connected.
        self._pose_meshes(self._ghost if connected else self._geoms, self.q, self._opening_synced / 100.0)
        for g, handle in self._ghost:
            handle.visible = connected and self._geom_shown(g)
        self._draw_mirror()
        arm.set_q(self.q)
        d = arm.data

        chain = kc.fk_chain(arm, self.q)
        T = chain[-1].T_world
        self._ee_frame.position = T[:3, 3]
        self._ee_frame.wxyz = kc.R_to_quat(T[:3, :3])

        show_frames = self.g_show_frames.value
        self._link_frames.visible = show_frames
        self._link_frames.batched_positions = np.array([c.T_world[:3, 3] for c in chain])
        self._link_frames.batched_wxyzs = np.array([kc.R_to_quat(c.T_world[:3, :3]) for c in chain])

        # Joint axes: a short coloured line along each motor's axis of rotation.
        show_axes = self.g_show_axes.value
        anchors = np.array([d.xanchor[j] for j in arm.joint_ids])
        axes = np.array([d.xaxis[j] for j in arm.joint_ids])
        colors = np.array(theme.JOINT_RGB, dtype=np.uint8)
        segs = np.stack([anchors - 0.06 * axes, anchors + 0.06 * axes], axis=1)
        s.add_line_segments(
            "/joint_axes", segs, np.repeat(colors[:, None, :], 2, axis=1), thickness=0.004, visible=show_axes
        )
        for i, label in enumerate(self._joint_labels):
            label.position = anchors[i] + 0.07 * axes[i]
            label.visible = show_axes

        # Jacobian columns: where the grasp point goes if one joint turns.
        J = kc.jacobian(arm, self.q)
        tips = T[:3, 3][None, :] + 0.25 * J[:3].T
        arrows = np.stack([np.repeat(T[:3, 3][None, :], arm.n, axis=0), tips], axis=1)
        s.add_arrows(
            "/jacobian_arrows",
            arrows,
            colors,
            shaft_radius=0.003,
            head_radius=0.007,
            head_length=0.018,
            visible=self.g_show_jac.value,
        )

        self._draw_handheld()

        # The gripper's path through the IK iterations.
        pts = np.array([st.T[:3, 3] for st in self.trace.steps])
        if len(pts) >= 2:
            s.add_line_segments(
                "/ik_path",
                np.stack([pts[:-1], pts[1:]], axis=1),
                theme.IK_PATH_RGB,
                thickness=0.003,
                visible=self.g_show_path.value,
            )

    def _handheld_state(self) -> tuple:
        """(handheld model or None, its tool points, the arm's tool points) for the current end effector."""
        urdf = hh.HANDHELD_FOR.get(self.arm.end_effector)
        arm_points = hh.arm_tool_points(self.arm, self.q) if urdf else None
        if arm_points is None:
            return None, None, None
        model = hh.load(urdf)
        closing = hh.closing_for_gap(model, arm_points.finger_gap)
        return model, hh.handheld_tool_points(model, closing), arm_points

    def _draw_handheld(self) -> None:
        """Show the handheld UMI with its grip frame on (or beside) the arm's grip frame."""
        mode = self.g_handheld.value
        model, hand_points, arm_points = self._handheld_state()
        opacity = float(self.g_handheld_opacity.value)
        key = (model.urdf_name, opacity) if (model is not None and mode != "Hidden") else ()
        if key != self._handheld_key:
            for handle in self._handheld_nodes:
                handle.remove()
            self._handheld_nodes = []
            self._handheld_key = key
            if key:
                self._handheld_nodes = [
                    self.server.scene.add_mesh_simple(
                        f"/handheld/{i}_{part.name}", part.vertices, part.faces, color=part.rgb, opacity=opacity
                    )
                    for i, part in enumerate(model.parts)
                ]
        if not key:
            return
        T_grip = hh.arm_site_pose(self.arm, "grip_frame")
        if mode == "Beside the gripper":
            T_grip = T_grip @ kc.make_T(np.eye(3), np.array([HANDHELD_BESIDE_M, 0.0, 0.0]))
        closing = hh.closing_for_gap(model, arm_points.finger_gap)
        for handle, T in zip(self._handheld_nodes, hh.part_poses(model, closing, T_grip)):
            handle.position = T[:3, 3]
            handle.wxyz = kc.R_to_quat(T[:3, :3])

    # -------------------------------------------------------------------- gui

    def _build_gui(self) -> None:
        """The Inspect panel (docked right): model settings and one tab per topic."""
        g, arm = self.server.gui, self.arm
        click = lambda name: (lambda _: self.events.put(name))  # noqa: E731

        g.add_html(theme.stylesheet())
        tex.install(self.server)
        current_label = next(label for label, key in self._ee_labels.items() if key == self._ee_key)
        self.g_ee = g.add_dropdown(
            "End effector",
            list(self._ee_labels),
            initial_value=current_label,
            hint="What is bolted to the end of the arm. The arm itself does not change.",
        )
        self.g_view = g.add_checkbox("Explain", panels.SHOW_NOTES, hint="Show the teaching notes and equations in every tab")
        self.g_view.on_update(click("explain"))
        self.g_theme = g.add_dropdown(
            "Theme", THEMES, initial_value=self._theme_mode, hint="System follows this Mac's light / dark appearance"
        )
        self.g_theme.on_update(click("theme"))
        tabs = g.add_tab_group()

        with tabs.add_tab("FK"):
            self.g_joints = []
            for i in range(arm.n):
                lo, hi = np.degrees(arm.lower[i]), np.degrees(arm.upper[i])
                self.g_joints.append(
                    g.add_slider(
                        panels.JOINT_LABELS[i],
                        min=float(np.ceil(lo * 10) / 10),
                        max=float(np.floor(hi * 10) / 10),
                        step=0.1,
                        initial_value=float(np.degrees(self.q[i])),
                    )
                )
            self._sliders_synced = np.array([s.value for s in self.g_joints])
            self.g_opening = g.add_slider(
                "Gripper % open",
                min=0,
                max=100,
                step=1,
                initial_value=100,
                hint="Slides both fingers. It does not move the grasp point, so FK and IK are unaffected.",
            )
            self._opening_synced = 100
            g.add_button_group("Pose", ["Home", "Random"]).on_click(lambda e: self.events.put(e.target.value.lower()))
            self.g_show_frames = g.add_checkbox("Link frames", False)
            self.g_show_axes = g.add_checkbox("Joint axes", False)
            self.g_link = g.add_dropdown(
                "Matrices for", ["Whole chain"] + [c.name for c in kc.fk_chain(arm, self.q)]
            )
            self.h_fk = g.add_html("")
            with g.add_folder("About FK", expand_by_default=False):
                g.add_html(panels.FK_INTRO)

        with tabs.add_tab("IK"):
            g.add_button("Solve", color="indigo", hint="Solve from the current pose to the goal gizmo").on_click(click("solve"))
            g.add_button_group("Goal", ["To gripper", "Random start"]).on_click(
                lambda e: self.events.put({"To gripper": "snap_goal", "Random start": "reseed"}[e.target.value])
            )
            self.g_gain = g.add_slider(
                "Step size",
                min=MIN_STEP_SIZE,
                max=1.0,
                step=0.05,
                initial_value=1.0,
                hint="Fraction of the error each iteration tries to remove. 1.0 is what i2rt uses on the arm. "
                "Smaller values take more, smaller steps, so the solver's path is smoother.",
            )
            self._gain_synced = float(self.g_gain.value)
            self.g_live = g.add_checkbox("Live solve", False, hint="Re-solve every time the goal moves, starting from the current pose")
            self.g_show_path = g.add_checkbox("Show path", True, hint="The gripper position at each solver iteration")
            self.g_show_goal = g.add_checkbox(
                "Goal gizmo", True, hint="Show the draggable goal pose in 3D. Off hides it; the goal itself is kept."
            )
            self.g_show_goal.on_update(lambda _: setattr(self._goal, "visible", bool(self.g_show_goal.value)))
            self.g_iter = g.add_slider(
                "Iteration", min=0, max=max(self.trace.iterations, 1), step=1, initial_value=0
            )
            self._iter_synced = 0
            self.g_play = g.add_button_group("Playback", ["Restart", "Back", "Next", "Play"])
            self.g_play.on_click(lambda e: self.events.put("play:" + e.target.value))
            self.h_ik = g.add_html("")
            with g.add_folder("About IK", expand_by_default=False):
                g.add_html(panels.IK_INTRO)

        with tabs.add_tab("Jacobian"):
            self.g_show_jac = g.add_checkbox("Show arrows", False, hint="One arrow per joint at the gripper: where it moves if that joint turns")
            self.h_jac = g.add_html("")
            with g.add_folder("About the Jacobian", expand_by_default=False):
                g.add_html(panels.JACOBIAN_INTRO)

        with tabs.add_tab("Dynamics"):
            self.g_payload = g.add_slider("Payload kg", min=0.0, max=2.0, step=0.05, initial_value=0.0)
            self.h_dyn = g.add_html("")
            with g.add_folder("About dynamics", expand_by_default=False):
                g.add_html(panels.DYNAMICS_INTRO)

        with tabs.add_tab("Handheld"):
            self.g_handheld = g.add_dropdown(
                "Handheld UMI",
                HANDHELD_MODES,
                hint="Draw the handheld FastUMI gripper with its grip frame on the arm's grip frame, or next to it.",
            )
            self.g_handheld_opacity = g.add_slider("Opacity", min=0.2, max=1.0, step=0.1, initial_value=0.5)
            self.h_handheld = g.add_html("")
            with g.add_folder("About the handheld", expand_by_default=False):
                g.add_html(panels.HANDHELD_INTRO)

        with tabs.add_tab("Code"):
            self._code_sources = {
                "Forward kinematics: fk_chain": kc.fk_chain,
                "Jacobian: jacobian_by_hand": kc.jacobian_by_hand,
                "Inverse kinematics: solve_ik_trace": kc.solve_ik_trace,
                "Gravity torques: gravity_torques": kc.gravity_torques,
                "Mass matrix: mass_matrix": kc.mass_matrix,
            }
            self.g_code = g.add_dropdown("Function", list(self._code_sources))
            self.h_code_live = g.add_html("")
            self.h_code = g.add_html("")
            with g.add_folder("About", expand_by_default=False):
                g.add_html(panels.CODE_INTRO)

        for handle in (
            self.g_show_frames,
            self.g_show_axes,
            self.g_show_jac,
            self.g_show_path,
            self.g_link,
            self.g_payload,
            self.g_code,
            self.g_handheld,
            self.g_handheld_opacity,
        ):
            handle.on_update(lambda _: self.events.put("redraw"))

    def _build_arm_panel(self) -> None:
        """The Arm panel (docked left): bridge connection, status, Arm / Stop / Send, joint table."""
        g = self.server.gui
        panel = g.add_panel()
        with panel.add_tab("Arm"):
            self.h_status = g.add_html("")
            self.g_bridge = g.add_text("Bridge", f"{self.link.host}:{self.link.port}", hint="host:port of yam_bridge_server.py")
            self.g_connect = g.add_button("Connect")
            self.g_connect.on_click(lambda _: self.events.put("disconnect" if self.link.snapshot().connected else "connect"))
            self.g_arm = g.add_button("Arm", color="green", hint="Let the console move the arm. It holds where it is until you Send.")
            self.g_arm.on_click(lambda _: self.events.put("arm"))
            # Stop does not wait for the 30 Hz loop: it calls the bridge from viser's own thread.
            self.g_stop = g.add_button("Stop", color="red", hint="Disarm: the arm holds its last target. Not a power cut.")
            self.g_stop.on_click(lambda _: self.link.disarm())
            self.g_send = g.add_button(
                "Send to arm", color="indigo", hint="Move the real arm to the ghost along a smooth path through the bridge"
            )
            self.g_send.on_click(lambda _: self.events.put("send"))
            self.g_cmd = g.add_button_group("Arm pose", ["Hold", "Sync ghost to arm"])
            self.g_cmd.on_click(lambda e: self.events.put({"Hold": "hold", "Sync ghost to arm": "sync"}[e.target.value]))
            self.g_speed = g.add_slider(
                "Speed rad/s",
                min=SPEED_MIN,
                max=SPEED_MAX,
                step=0.05,
                initial_value=SPEED_DEFAULT,
                hint="Peak joint speed of a Send. The bridge also caps every joint at its --max-joint-speed.",
            )
            self.g_send_grip = g.add_checkbox(
                "Send gripper", False, hint="Include the gripper % open in a Send. Off: the gripper stays where it is."
            )
            self.g_phone = g.add_checkbox(
                "Phone on mount", True,
                hint="Whether the phone is in its mount. Sets the phone's mass in the bridge's gravity feedforward "
                     "(i2rt) and in this console's model. Off: the mount and fingers only.",
            )
            self.g_phone.on_update(lambda _: self.events.put("phone"))
            self.h_msg = g.add_html("")
            self.h_joints = g.add_html("")
            self.h_control = g.add_html("")
        with panel.add_tab("Policy"):
            self.h_pol_status = g.add_html("")
            self.h_pol_action = g.add_html("")
            self.g_pol_action = g.add_slider("Action i", min=0, max=49, step=1, initial_value=0)
            self.g_pol_follow = g.add_checkbox(
                "Follow execution", True, hint="Inspect the action the arm is executing now. Off: pick one with the slider."
            )
            self.h_pol_chunk = g.add_html("")
            self.g_record = g.add_button("Record", hint="Write frames, chunks and bridge states to runs/<date-time>.mcap")
            self.g_record.on_click(lambda _: self.events.put("record"))
            self.h_pol_rec = g.add_html("")
            self.g_pol_path = g.add_checkbox("Chunk path in 3D", True, hint="The gripper path of the newest chunk, shaded by region")
            with g.add_folder("About the policy view", expand_by_default=False):
                g.add_html(panels.POLICY_INTRO)
            for handle in (self.g_pol_action, self.g_pol_follow, self.g_pol_path):
                handle.on_update(lambda _: self.events.put("policy_redraw"))
        panel.dock_left()
        panel.set_width(ARM_PANEL_WIDTH_PX)

        # The camera sits in its own panel under the Arm / Policy one, so it shows whichever tab is open.
        cam_panel = g.add_panel()
        with cam_panel.add_tab("Camera"):
            self.h_camera = g.add_html("")
            self.g_cone = g.add_checkbox(
                "View cone", False, hint="The phone camera's field of view in 3D, as thin lines on the solid arm"
            )
            self.g_cone_feed = g.add_checkbox(
                "Feed in view cone", False, hint="Paint the newest camera frame on the far end of the view cone"
            )
            for handle in (self.g_cone, self.g_cone_feed):
                handle.on_update(lambda _: self.events.put("policy_redraw"))
        cam_panel.dock_below(panel)
        self._update_arm_panel(force=True)

    def _ghost7(self) -> np.ndarray:
        """The edited pose in bridge units: six joints in radians, then the gripper 0..1."""
        return np.r_[self.q, self._opening_synced / 100.0]

    def _update_arm_panel(self, force: bool = False) -> None:
        st = self.link.snapshot()
        key = (st.connected, st.armed, st.moving, st.foreign_plan, bool(st.error))
        if force or key != self._link_drawn:
            self._link_drawn = key
            self.g_connect.label = "Disconnect" if st.connected else "Connect"
            self.g_bridge.disabled = st.connected
            self.g_arm.visible = st.connected and not st.armed
            self.g_stop.visible = st.connected and st.armed
            self.g_send.visible = st.connected
            self.g_send.disabled = not st.armed or st.foreign_plan
            self.g_cmd.visible = st.connected
            self.g_speed.visible = self.g_send_grip.visible = st.connected
        self._set_html(self.h_status, "status", panels.arm_status_html(st))
        self._set_html(self.h_msg, "msg", panels.arm_message_html(st))
        # Follow the bridge's phone switch when it changes there (a --no-phone start, another console).
        if st.connected and st.payload is not None:
            on = bool(st.payload["phone_on"])
            if on != self._bridge_phone_seen:
                self._bridge_phone_seen = on
                self._phone["phone_kg"] = float(st.payload.get("phone_kg", 0.0))
                if bool(self.g_phone.value) != on:
                    self.g_phone.value = on  # fires the "phone" event, which updates our models
        elif not st.connected:
            self._bridge_phone_seen = None
        n = st.n or (self.arm.n + 1)
        ghost = self._ghost7()[:n]
        plan = self.link.plan(ghost, float(self.g_speed.value), bool(self.g_send_grip.value)) if st.connected else None
        self._set_html(self.h_joints, "joints", panels.arm_joints_html(ghost, st, plan))
        self._set_html(self.h_control, "control", self._control_html(st))

    def _control_html(self, st) -> str:
        """The Control section: gains, damping, gravity torque left to the PD, predicted and live error."""
        n = self.arm.n
        measured = self._measured()
        q = measured[:n] if measured is not None else self.q
        gains = (st.info or {}).get("gains") or {}
        gains_live = "kp" in gains
        kp = np.asarray(gains.get("kp", panels.YAM_V1_GAINS["kp"]), dtype=float)[:n]
        kd = np.asarray(gains.get("kd", panels.YAM_V1_GAINS["kd"]), dtype=float)[:n]
        factor = np.asarray(gains.get("gravity_comp_factor", panels.YAM_V1_GAINS["gravity_comp_factor"]), dtype=float)[:n]
        needed = kc.gravity_torques(self.arm, q)
        inertia = np.diag(kc.mass_matrix(self.arm, q))
        applied_live = st.connected and st.gravity_ff is not None and len(st.gravity_ff) >= n
        if applied_live:
            applied = st.gravity_ff[:n]
        else:
            applied = factor * kc.gravity_torques(self._get_arm("stock"), q)
        self.arm.set_opening(self._opening_synced / 100.0)
        self.arm.set_q(self.q)  # the calls above posed the model; put it back where the explorer had it
        track = None
        if st.connected and st.target is not None and st.joint_pos is not None:
            track = (st.target - st.joint_pos)[:n]
        i2rt_model = None
        if st.connected and st.payload is not None:
            i2rt_model = dict((st.info or {}).get("gravity_model") or {}, payload=st.payload)
        return panels.control_html(kp, kd, inertia, needed, applied, applied_live, gains_live, track, i2rt_model)

    # ---------------------------------------------------------------- policy

    def _update_policy(self, force: bool) -> None:
        """The Policy tab and its 3D overlays, from the telemetry hub. Camera up to CAMERA_HZ, the rest 10 Hz."""
        snap = self.hub.snapshot()
        now = time.monotonic()
        st = self.link.snapshot()
        if snap.recording and st.connected and st.step != self._pol_state_step:
            self._pol_state_step = st.step
            self.hub.record_state(st)

        if snap.frame_seq != self._pol_frame_seq and now - self._pol_cam_t >= 1.0 / CAMERA_HZ:
            self._pol_frame_seq = snap.frame_seq
            self._pol_cam_t = now
            self._set_html(self.h_camera, "camera", panels.camera_html(snap, now))
            if now - self._pol_frustum_t >= 1.0 / FRUSTUM_HZ:
                self._pol_frustum_t = now
                self._draw_frustum(snap, new_image=True)
        if not (force or getattr(self, "_ticks", 0) % 3 == 0):
            return
        if not any(now - f.t_recv < panels.FEED_STALE_S for f in snap.frames.values()):
            self._set_html(self.h_camera, "camera", panels.camera_html(snap, now))  # NO FEED, and how long ago

        c = snap.chunks[-1] if snap.chunks else None
        cur = sel = None
        if c is not None:
            fk_key = (snap.chunk_seq, self._ee_key)
            if fk_key != self._pol_fk_key:
                self._pol_fk_key = fk_key
                self._pol_fk = np.array([kc.fk(self.arm, a[: self.arm.n]) for a in c.joints])
                self.g_pol_action.max = max(c.H - 1, 1)
            cur = st.step - c.obs_step if st.connected else int((now - c.t_obs) * c.hz)
            if self.g_pol_follow.value:
                sel = int(np.clip(cur, 0, c.H - 1))
                if int(self.g_pol_action.value) != sel:
                    self.g_pol_action.value = sel
            else:
                sel = int(np.clip(self.g_pol_action.value, 0, c.H - 1))
        self._set_html(self.h_pol_status, "pol_status", panels.policy_status_html(snap, now, st.connected))
        self._set_html(self.h_pol_chunk, "pol_chunk", panels.chunk_html(c, cur, sel, snap.infer_recent))
        action = ""
        if c is not None:
            measured = self._measured()
            T_meas = kc.fk(self.arm, measured[: self.arm.n]) if measured is not None else None
            action = panels.action_html(c, sel, self._pol_fk[sel], T_meas, sel == cur)
        self._set_html(self.h_pol_action, "pol_action", action)
        self._set_html(self.h_pol_rec, "pol_rec", panels.recording_html(snap))
        label = "Stop recording" if snap.recording else "Record"
        if self.g_record.label != label:
            self.g_record.label = label
            self.g_record.color = "red" if snap.recording else None
        self._draw_chunk_path(c, sel)
        self._draw_frustum(snap, new_image=False)

    def _draw_chunk_path(self, c, sel: Optional[int]) -> None:
        """The newest chunk's gripper path (its poses, else FK of its joints), shaded by region; a frame at action sel."""
        s = self.server.scene
        if c is None or not self.g_pol_path.value:
            for h in (self._pol_path, self._pol_sel):
                if h is not None:
                    h.visible = False
            return
        T = c.poses if c.poses is not None else self._pol_fk
        key = (self._pol_fk_key, c.poses is not None)
        if key != self._pol_path_key and c.H > 1:
            self._pol_path_key = key
            P = T[:, :3, 3].astype(np.float32)
            d = c.delay
            tone = {"frozen": theme.rgb(theme.TEXT_3), "weighted": theme.rgb(theme.ACCENT), "new": (200, 212, 255)}
            cols = np.array([tone[panels.region(i + 1, c.H, d, c.s)] for i in range(c.H - 1)], dtype=np.uint8)
            self._pol_path = s.add_line_segments(
                "/policy/chunk_path",
                points=np.stack([P[:-1], P[1:]], axis=1),
                colors=np.repeat(cols[:, None, :], 2, axis=1),
                thickness=0.004,
            )
        if self._pol_path is not None:
            self._pol_path.visible = True
        if self._pol_sel is None:
            self._pol_sel = s.add_frame("/policy/action", axes_length=0.035, axes_radius=0.0025, origin_radius=0.006)
        self._pol_sel.position = T[sel][:3, 3]
        self._pol_sel.wxyz = kc.R_to_quat(T[sel][:3, :3])
        self._pol_sel.visible = True

    def _camera_pose(self) -> Optional[np.ndarray]:
        """World pose of the phone camera on the solid arm (the real arm while connected), or None without a phone."""
        m = self.arm.model
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, CAMERA_SITE)
        if sid < 0:
            return None
        measured = self._measured()
        self.arm.set_q(measured[: self.arm.n] if measured is not None else self.q)
        d = self.arm.data
        T = kc.make_T(d.site_xmat[sid].reshape(3, 3).copy(), d.site_xpos[sid].copy())
        self.arm.set_q(self.q)
        return T

    def _draw_frustum(self, snap, new_image: bool) -> None:
        """The phone camera's view cone on the solid arm: thin lines, with the newest frame on its far end if asked."""
        T = self._camera_pose() if self.g_cone.value else None
        if T is None:
            if self._pol_frustum is not None:
                self._pol_frustum.visible = False
            return
        frame = snap.frames[sorted(snap.frames)[0]] if snap.frames else None
        feed = bool(self.g_cone_feed.value) and frame is not None
        aspect = frame.width / frame.height if (frame is not None and frame.width and frame.height) else 4.0 / 3.0
        pixels = None
        if feed and (new_image or self._pol_frustum is None or self._pol_frustum_key[-1:] != (True,)):
            from PIL import Image

            img = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
            img.thumbnail((FRUSTUM_WIDTH_PX, FRUSTUM_WIDTH_PX))
            pixels = np.asarray(img)
            aspect = img.width / max(img.height, 1)
        key = (round(aspect, 3), feed)
        if self._pol_frustum is None or key != self._pol_frustum_key:
            self._pol_frustum_key = key
            vfov = 2.0 * np.arctan(np.tan(np.radians(IPHONE_HFOV_DEG) / 2.0) / aspect)
            self._pol_frustum = self.server.scene.add_camera_frustum(
                "/policy/camera", fov=float(vfov), aspect=float(aspect), scale=FRUSTUM_DEPTH_M,
                thickness=FRUSTUM_LINE_PX, thickness_units="screen", color=theme.GHOST_RGB,
                image=pixels, format="jpeg", cast_shadow=False, receive_shadow=False,
            )
        elif pixels is not None:
            self._pol_frustum.image = pixels
        self._pol_frustum.position = T[:3, 3]
        self._pol_frustum.wxyz = kc.R_to_quat(T[:3, :3])
        self._pol_frustum.visible = True

    def _set_html(self, handle, key: str, content: str) -> None:
        """Only push to the browser when the text actually changed."""
        if self._last_html.get(key) != content:
            self._last_html[key] = content
            handle.content = content

    def _draw_panels(self) -> None:
        arm, q = self.arm, self.q
        chain = kc.fk_chain(arm, q)
        mujoco_gap = float(np.abs(chain[-1].T_world - kc.fk_mujoco(arm, q)).max())
        self._set_html(self.h_fk, "fk", panels.fk_html(arm, q, chain, self.g_link.value, mujoco_gap))
        self._set_html(self.h_ik, "ik", panels.ik_html(arm, self.trace, self.play_idx, self.goal, q))
        self._set_html(self.h_jac, "jac", panels.jacobian_html(kc.jacobian_summary(arm, q)))
        payload = float(self.g_payload.value)
        self._set_html(
            self.h_dyn,
            "dyn",
            panels.dynamics_html(
                arm, kc.gravity_torques(arm, q), kc.gravity_torques(arm, q, payload), payload, kc.mass_matrix(arm, q)
            ),
        )
        model, hand_points, arm_points = self._handheld_state()
        self._set_html(
            self.h_handheld,
            "handheld",
            panels.handheld_html(arm_points, hand_points, model.urdf_name if model else ""),
        )
        self._set_html(self.h_code_live, "code_live", panels.code_live_html(arm, q, self.goal, self.trace))
        fn = self._code_sources[self.g_code.value]
        self._set_html(self.h_code, "code", panels.code_html(inspect.getsource(fn)))

    # ------------------------------------------------------------- behaviour

    def _set_q(self, q: np.ndarray) -> None:
        self.q = np.asarray(q, dtype=float).copy()
        self._dirty = True

    def _solve(self) -> None:
        gain = float(np.clip(self.g_gain.value, MIN_STEP_SIZE, 1.0))
        # Smaller steps need proportionally more of them, so scale i2rt's budget of 200.
        max_iters = min(int(np.ceil(I2RT_MAX_ITERS / gain)), MAX_ITERS_CAP)
        self.trace = kc.solve_ik_trace(self.arm, self.goal, self.q, gain=gain, max_iters=max_iters)
        self.g_iter.max = max(self.trace.iterations, 1)
        self._dirty = True

    def _show_iteration(self, idx: int) -> None:
        self.play_idx = int(np.clip(idx, 0, len(self.trace.steps) - 1))
        self._set_q(self.trace.steps[self.play_idx].q)

    def _set_goal(self, T: np.ndarray) -> None:
        self.goal = T.copy()
        self._goal.position = T[:3, 3]
        self._goal.wxyz = kc.R_to_quat(T[:3, :3])
        self._goal_synced = (np.array(self._goal.position), np.array(self._goal.wxyz))
        self._dirty = True

    def _handle_event(self, name: str) -> None:
        last = len(self.trace.steps) - 1
        if name == "redraw":
            self._dirty = True
        elif name == "explain":
            panels.SHOW_NOTES = bool(self.g_view.value)
            self._dirty = True
        elif name == "theme":
            dark = self._want_dark(str(self.g_theme.value))
            if dark == self._dark:
                return
            self._dark = dark
            self._apply_theme()
            self._add_robot_meshes()
            self._dirty = True
        elif name in ("connect", "disconnect", "arm", "send", "hold", "sync", "phone"):
            self._handle_arm_event(name)
        elif name == "record":
            if self.hub.snapshot().recording:
                self.hub.stop_recording()
            else:
                self.hub.start_recording()
            self._pol_state_step = -1
        elif name == "policy_redraw":
            self._update_policy(force=True)
        elif name == "home":
            self.playing = False
            self._set_q(kc.home_q(self.arm))
        elif name == "random":
            self.playing = False
            self._set_q(kc.random_q(self.arm, self.rng))
        elif name in ("solve", "reseed"):
            if name == "reseed":
                self._set_q(kc.random_q(self.arm, self.rng))
            self._solve()
            self._show_iteration(0)
            self.playing, self._play_pos = True, 0.0
        elif name == "snap_goal":
            self._set_goal(kc.fk(self.arm, self.q))
        elif name == "play:Restart":
            self.playing = False
            self._show_iteration(0)
        elif name == "play:Back":
            self.playing = False
            self._show_iteration(self.play_idx - 1)
        elif name == "play:Next":
            self.playing = False
            self._show_iteration(self.play_idx + 1)
        elif name == "play:Play":
            if self.play_idx >= last:
                self._show_iteration(0)
            self.playing, self._play_pos = True, float(self.play_idx)

    def _handle_arm_event(self, name: str) -> None:
        link = self.link
        if name == "connect":
            host, _, port = self.g_bridge.value.strip().partition(":")
            link.connect(host or "127.0.0.1", int(port or 11400))
            self._dirty = True
        elif name == "disconnect":
            link.disconnect()
            self._dirty = True
        elif name == "arm":
            link.arm()
        elif name == "phone":
            on = bool(self.g_phone.value)
            if on != self._phone["phone_on"]:
                self._phone["phone_on"] = on
                self._apply_phone()
                self._show_phone()
                self._dirty = True
            st = link.snapshot()
            if st.connected and st.payload is not None and bool(st.payload["phone_on"]) != on:
                link.set_payload(phone_on=on)
        elif name == "hold":
            link.hold()
        elif name == "sync":
            measured = self._measured()
            if measured is not None:
                self.playing = False
                self._set_q(np.clip(measured[: self.arm.n], self.arm.lower, self.arm.upper))
                if len(measured) > self.arm.n:
                    self.g_opening.value = int(round(float(np.clip(measured[self.arm.n], 0, 1)) * 100))
        elif name == "send":
            # An IK replay in progress is not a pose anyone chose; an unconverged solve is not one to send.
            if self.playing:
                link._say("IK playback is running. Wait for it to finish, then Send.", "warn")
                return
            final = self.trace.steps[-1].q
            if not self.trace.converged and np.abs(final - self.q).max() < 1e-9:
                link._say("This IK solve did not converge. Move the goal or the start pose and solve again.", "fault")
                return
            link.send(self._ghost7(), float(self.g_speed.value), bool(self.g_send_grip.value))

    def _want_dark(self, mode: str) -> bool:
        if mode == "System":
            return getattr(self, "_dark", True) if self._system_dark is None else self._system_dark
        return mode == "Dark"

    def _watch_system_theme(self) -> None:
        """Poll the macOS appearance; a change re-themes the console while Theme is System."""
        while True:
            time.sleep(SYSTEM_THEME_POLL_S)
            dark = system_dark()
            if dark is not None and dark != self._system_dark:
                self._system_dark = dark
                if self.g_theme.value == "System":
                    self.events.put("theme")

    def _tick(self) -> None:
        while not self.events.empty():
            self._handle_event(self.events.get())
        self._ticks = getattr(self, "_ticks", 0) + 1

        # Joint sliders moved by the user?
        sliders = np.array([s.value for s in self.g_joints])
        if np.abs(sliders - self._sliders_synced).max() > 1e-9:
            self.link.touch()
            self._sliders_synced = sliders
            self.playing = False
            self._set_q(np.clip(np.radians(sliders), self.arm.lower, self.arm.upper))

        # A different end effector picked?  Same joint angles and goal, new model on the end.
        key = self._ee_labels[self.g_ee.value]
        if key != self._ee_key:
            self._ee_key = key
            self.playing = False
            self.arm = self._get_arm(key)
            self.arm.set_opening(self._opening_synced / 100.0)
            self._add_robot_meshes()
            self._solve()  # the grasp point moved, so the old solve no longer applies
            self._show_iteration(0)

        # Gripper opened or closed?
        if int(self.g_opening.value) != self._opening_synced:
            self._opening_synced = int(self.g_opening.value)
            self.arm.set_opening(self._opening_synced / 100.0)
            self._dirty = True

        # Goal gizmo dragged?
        pos, wxyz = np.array(self._goal.position), np.array(self._goal.wxyz)
        if np.abs(pos - self._goal_synced[0]).max() > 1e-9 or np.abs(wxyz - self._goal_synced[1]).max() > 1e-9:
            self._goal_synced = (pos, wxyz)
            self.link.touch()
            self.goal = kc.make_T(kc.quat_to_R(wxyz), pos)
            self._dirty = True
            if self.g_live.value:
                self.playing = False
                self._solve()
                self._show_iteration(len(self.trace.steps) - 1)

        # Step size changed?  Solve the same problem again (same start pose, same goal) and replay it.
        gain = float(self.g_gain.value)
        if abs(gain - self._gain_synced) > 1e-9:
            self._gain_synced = gain
            self._set_q(self.trace.steps[0].q)
            self._solve()
            self._show_iteration(0)
            self.playing, self._play_pos = True, 0.0

        # Iteration slider scrubbed by the user?
        if int(self.g_iter.value) != self._iter_synced:
            self.playing = False
            self._show_iteration(int(self.g_iter.value))

        if self.playing:
            # Advance so a full replay takes about PLAYBACK_SECONDS: slower than one iteration per
            # tick for short traces (but never slower than MIN_PLAY_RATE), several per tick for long ones.
            last = len(self.trace.steps) - 1
            rate = max(self.trace.iterations / (PLAYBACK_SECONDS * TICK_HZ), MIN_PLAY_RATE)
            self._play_pos = min(self._play_pos + rate, float(last))
            if int(self._play_pos) > self.play_idx:
                self._show_iteration(int(self._play_pos))
            if self.play_idx >= last:
                self.playing = False

        if self._dirty:
            self._dirty = False
            with self.server.atomic():
                self._draw_scene()
            # Write the pose back to the sliders so they always show the arm's state.
            for i, slider in enumerate(self.g_joints):
                slider.value = round(float(np.degrees(self.q[i])), 1)
            self._sliders_synced = np.array([s.value for s in self.g_joints])
            self.g_iter.value = self.play_idx
            self._iter_synced = int(self.g_iter.value)
            self._draw_panels()
        else:
            # The real arm moved (or the link came or went) without anything else changing.
            measured = self._measured()
            moved = (measured is None) != (self._measured_drawn is None) or (
                measured is not None and np.abs(measured - self._measured_drawn).max() > 1e-4
            )
            if moved:
                with self.server.atomic():
                    if (measured is None) != (self._measured_drawn is None):
                        self._draw_scene()
                    else:
                        self._draw_mirror()

        if self._ticks % 3 == 0:  # the Arm panel at 10 Hz
            self._update_arm_panel()
        self._update_policy(force=False)

    def run(self) -> None:
        print(f"Kinematics explorer running at http://localhost:{self.server.get_port()}  (Ctrl+C to stop)")
        period = 1.0 / TICK_HZ
        while True:
            t0 = time.perf_counter()
            self._tick()
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default="yam")
    parser.add_argument("--gripper", default="linear_4310")
    parser.add_argument(
        "--end-effector",
        default="stock",
        choices=list(umi_model.VARIANTS),
        help="what is on the end of the arm at start-up; it can be changed in the UI",
    )
    parser.add_argument("--site", default="grasp_site", help="the point on the gripper that FK reports and IK moves")
    parser.add_argument("--port", type=int, default=8094)
    parser.add_argument("--theme", choices=THEMES, default="System", help="System follows this Mac's appearance")
    parser.add_argument("--light", action="store_true", help="same as --theme Light")
    parser.add_argument(
        "--reload", action="store_true",
        help="restart the console whenever a .py file in yam_console/ or bridge/ changes; the open page reconnects",
    )
    parser.add_argument("--bridge", default=DEFAULT_BRIDGE, help="host:port of bridge/yam_bridge_server.py")
    parser.add_argument("--connect", action="store_true", help="connect to the bridge at start-up (mirror only; Arm stays manual)")
    parser.add_argument(
        "--telemetry-port", type=int, default=tm.DEFAULT_PORT, help="port the policy runner pushes frames and chunks to (0 = off)"
    )
    args = parser.parse_args(argv)
    if args.reload:
        run_with_reload(sys.argv[1:] if argv is None else list(argv))
        return

    explorer = None
    try:
        explorer = Explorer(
            args.arm,
            args.gripper,
            args.site,
            args.end_effector,
            port=args.port,
            theme_mode="Light" if args.light else args.theme,
            bridge=args.bridge,
            connect=args.connect,
            telemetry_port=args.telemetry_port,
        )
        explorer.run()
    except KeyboardInterrupt:
        pass
    finally:
        if explorer is not None:
            explorer.link.disconnect()  # disarms first if armed
            explorer.hub.close()  # finishes any recording


def _source_mtimes() -> dict:
    root = Path(__file__).resolve().parent.parent
    return {p: p.stat().st_mtime for d in ("yam_console", "bridge") for p in (root / d).glob("*.py")}


def run_with_reload(argv: List[str]) -> None:
    """Run the console in a child process; restart it when a source file changes.

    The child is stopped with Ctrl+C's signal, so it disconnects from the bridge (disarming the arm if armed)
    and finishes any recording before the new one starts. The browser page reconnects by itself.
    """
    child = [sys.executable, "-m", "yam_console.explorer", *[a for a in argv if a != "--reload"]]
    # Ctrl+C must stop both processes cleanly, even when started from somewhere that ignores it (a background
    # job); the child inherits these. A terminate signal is treated the same as Ctrl+C.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    while True:
        seen = _source_mtimes()
        proc = subprocess.Popen(child)
        try:
            while _source_mtimes() == seen:
                if proc.poll() is not None:  # crashed, e.g. a syntax error: wait for the fix
                    print("[reload] the console exited; waiting for a file to change", flush=True)
                    while _source_mtimes() == seen:
                        time.sleep(0.5)
                    break
                time.sleep(0.5)
        except KeyboardInterrupt:
            # Ctrl+C in a terminal reaches the child too; a signal sent to this process alone does not.
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            return
        now = _source_mtimes()
        changed = sorted(p.name for p in set(now) | set(seen) if now.get(p) != seen.get(p))
        print(f"[reload] {', '.join(changed)} changed; restarting the console", flush=True)
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
