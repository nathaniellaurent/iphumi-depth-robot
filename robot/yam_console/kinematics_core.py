"""Kinematics and dynamics of the YAM arm, written to be read.

No UI code lives here.  Everything the explorer shows is computed by the
functions in this file, so the numbers on screen and the code below are the
same thing.

Conventions
-----------
q        the 6 arm joint angles in radians, joint1..joint6 (base to wrist).
T        a 4x4 homogeneous transform.  T[:3, :3] is a rotation, T[:3, 3] a
         position in metres.  ``T_a_b`` maps points in frame b into frame a.
world    the frame the arm base is bolted to.  z is up.
gripper  the "grasp_site" point between the fingers, the thing IK moves.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import mink
import mujoco
import numpy as np

from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml
from yam_console import umi_model

GRAVITY = 9.81


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class Arm:
    """The MuJoCo model plus the bookkeeping the rest of this file needs."""

    model: mujoco.MjModel
    data: mujoco.MjData
    xml_path: str
    site_name: str
    site_id: int
    joint_ids: List[int]  # MuJoCo joint ids of the 6 arm hinges
    qpos_adr: np.ndarray  # where each arm joint lives in model qpos
    dof_adr: np.ndarray  # where each arm joint lives in model qvel
    joint_names: List[str]
    lower: np.ndarray  # joint limits, radians
    upper: np.ndarray
    q_full_default: np.ndarray  # full qpos (arm + fingers) used as a template
    end_effector: str = "stock"  # a key of umi_model.VARIANTS
    added_parts: List["umi_model.PartMass"] = field(default_factory=list)  # masses the UMI build added
    fingertip_reach: float = 0.0  # metres grasp_site sits beyond the stock gripper's
    finger_adr: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # finger slides in qpos
    finger_closed: np.ndarray = field(default_factory=lambda: np.zeros(0))  # slide values, fingers together
    finger_open: np.ndarray = field(default_factory=lambda: np.zeros(0))  # slide values, fingers apart
    opening: float = 1.0  # 0 = closed, 1 = open

    @property
    def n(self) -> int:
        return len(self.joint_ids)

    def full_q(self, q: np.ndarray) -> np.ndarray:
        """Arm angles -> full MuJoCo qpos (fingers held at the current opening)."""
        full = self.q_full_default.copy()
        full[self.qpos_adr] = q
        return full

    def set_opening(self, opening: float) -> None:
        """Slide both fingers: 0 = closed, 1 = fully open.  They move together on the real gripper."""
        self.opening = float(np.clip(opening, 0.0, 1.0))
        if len(self.finger_adr):
            self.q_full_default[self.finger_adr] = self.finger_closed + self.opening * (
                self.finger_open - self.finger_closed
            )

    def set_q(self, q: np.ndarray) -> None:
        """Write q into the model and recompute every position-dependent quantity."""
        self.data.qpos[:] = self.full_q(q)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)


def load_arm(
    arm: str = "yam",
    gripper: str = "linear_4310",
    site_name: str = "grasp_site",
    end_effector: str = "stock",
) -> Arm:
    """Load the same MuJoCo XML that i2rt uses to control the real arm.

    ``end_effector`` other than "stock" swaps the fingertips for the UMI fingers and adds whatever
    else that variant bolts to the gripper (see ``umi_model.py``).  The arm itself is unchanged.
    """
    xml_path = combine_arm_and_gripper_xml(ArmType.from_string_name(arm), GripperType.from_string_name(gripper))
    if end_effector != "stock" and (arm, gripper) != ("yam", "linear_4310"):
        raise ValueError("the UMI end effectors are built for the yam arm with the linear_4310 gripper")
    umi = umi_model.build(xml_path, end_effector)
    xml_path = umi.xml_path
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id == -1:
        raise ValueError(f"site {site_name!r} not in model")

    joint_ids = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    qpos_adr = np.array([model.jnt_qposadr[j] for j in joint_ids])
    dof_adr = np.array([model.jnt_dofadr[j] for j in joint_ids])

    # Fingers.  They slide sideways, so they never move the grasp site and do not enter the
    # kinematics; their position only shifts a little mass around.  Work out which end of each
    # slide is "open" by seeing which one puts the two fingertip bodies further apart.
    q_full = model.qpos0.copy()
    slides = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE]
    finger_adr = np.array([model.jnt_qposadr[j] for j in slides], dtype=int)
    lo = np.array([model.jnt_range[j][0] for j in slides])
    hi = np.array([model.jnt_range[j][1] for j in slides])
    finger_closed, finger_open = lo, hi
    if len(slides) == 2:
        tips = [model.jnt_bodyid[j] for j in slides]

        def gap(values: np.ndarray) -> float:
            data.qpos[:] = model.qpos0
            data.qpos[finger_adr] = values
            mujoco.mj_kinematics(model, data)
            return float(np.linalg.norm(data.xipos[tips[0]] - data.xipos[tips[1]]))

        if gap(lo) > gap(hi):
            finger_closed, finger_open = hi, lo
    if len(slides):
        q_full[finger_adr] = finger_open

    arm_obj = Arm(
        model=model,
        data=data,
        xml_path=xml_path,
        site_name=site_name,
        site_id=site_id,
        joint_ids=joint_ids,
        qpos_adr=qpos_adr,
        dof_adr=dof_adr,
        joint_names=[model.joint(j).name for j in joint_ids],
        lower=np.array([model.jnt_range[j][0] for j in joint_ids]),
        upper=np.array([model.jnt_range[j][1] for j in joint_ids]),
        q_full_default=q_full,
        end_effector=end_effector,
        added_parts=list(umi.parts),
        fingertip_reach=umi.fingertip_reach_m,
        finger_adr=finger_adr,
        finger_closed=finger_closed,
        finger_open=finger_open,
    )
    arm_obj.set_q(home_q(arm_obj))
    return arm_obj


def home_q(arm: Arm) -> np.ndarray:
    """A comfortable bent-elbow pose inside every joint limit."""
    q = np.array([0.0, 1.0, 1.2, 0.0, 0.0, 0.0])[: arm.n]
    return np.clip(q, arm.lower, arm.upper)


def random_q(arm: Arm, rng: np.random.Generator, margin: float = 0.15) -> np.ndarray:
    """A random pose, kept a little away from the joint limits."""
    return rng.uniform(arm.lower + margin, arm.upper - margin)


# ---------------------------------------------------------------------------
# Small transform helpers
# ---------------------------------------------------------------------------


def make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def quat_to_R(wxyz: np.ndarray) -> np.ndarray:
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, np.asarray(wxyz, dtype=float))
    return R.reshape(3, 3)


def R_to_quat(R: np.ndarray) -> np.ndarray:
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).flatten())
    return q


def axis_angle_R(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' formula: rotation by ``angle`` about the unit vector ``axis``.

    R = I + sin(a) K + (1 - cos(a)) K^2,   K = the cross-product matrix of axis
    """
    x, y, z = axis / np.linalg.norm(axis)
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def R_to_rpy(R: np.ndarray) -> np.ndarray:
    """Roll, pitch, yaw (rotations about fixed x, then y, then z), radians."""
    pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


# ---------------------------------------------------------------------------
# Forward kinematics: joint angles -> gripper pose
# ---------------------------------------------------------------------------


@dataclass
class ChainLink:
    """One factor in the FK product."""

    name: str  # "joint3", or "base" / "grasp_site" for the fixed ends
    axis: Optional[np.ndarray]  # rotation axis in the link's own frame; None if fixed
    angle: float  # joint angle, radians (0 for fixed links)
    T_fixed: np.ndarray  # where this link is bolted onto the previous one
    T_joint: np.ndarray  # the rotation the motor adds (identity if fixed)
    T_local: np.ndarray  # T_fixed @ T_joint
    T_world: np.ndarray  # product of every T_local up to and including this one


def fk_chain(arm: Arm, q: np.ndarray) -> List[ChainLink]:
    """Forward kinematics, one link at a time.

    Each link contributes   T_local = T_fixed @ T_joint(q_i)

      T_fixed   comes from the CAD: where the link is mounted on its parent.
      T_joint   is a pure rotation by q_i about the joint's axis.

    The gripper pose is the product of all of them, base to tip:

      T_world_gripper = T_base @ T_1(q1) @ T_2(q2) @ ... @ T_6(q6) @ T_site
    """
    m = arm.model

    # Walk from the gripper's body up to the world to get the bodies in order.
    body = m.site_bodyid[arm.site_id]
    bodies = []
    while body != 0:
        bodies.append(body)
        body = m.body_parentid[body]
    bodies.reverse()

    joint_of_body = {m.jnt_bodyid[j]: (i, j) for i, j in enumerate(arm.joint_ids)}

    links: List[ChainLink] = []
    T_world = np.eye(4)
    for b in bodies:
        T_fixed = make_T(quat_to_R(m.body_quat[b]), m.body_pos[b])
        if b in joint_of_body:
            i, j = joint_of_body[b]
            axis = m.jnt_axis[j].copy()
            angle = float(q[i] - m.qpos0[m.jnt_qposadr[j]])
            # Rotate about an axis through the joint's anchor point.
            anchor = m.jnt_pos[j]
            R = axis_angle_R(axis, angle)
            T_joint = make_T(R, anchor - R @ anchor)
            name = m.joint(j).name
        else:
            axis, angle, T_joint, name = None, 0.0, np.eye(4), m.body(b).name
        T_local = T_fixed @ T_joint
        T_world = T_world @ T_local
        links.append(ChainLink(name, axis, angle, T_fixed, T_joint, T_local, T_world.copy()))

    # Last factor: the fixed offset from the wrist body to the grasp point.
    T_site = make_T(quat_to_R(m.site_quat[arm.site_id]), m.site_pos[arm.site_id])
    T_world = T_world @ T_site
    links.append(ChainLink(arm.site_name, None, 0.0, T_site, np.eye(4), T_site, T_world.copy()))
    return links


def fk(arm: Arm, q: np.ndarray) -> np.ndarray:
    """Gripper pose in the world frame, from the chain product above."""
    return fk_chain(arm, q)[-1].T_world


def fk_mujoco(arm: Arm, q: np.ndarray) -> np.ndarray:
    """The same pose as computed by MuJoCo itself.  Used to check ``fk``."""
    arm.set_q(q)
    return make_T(arm.data.site_xmat[arm.site_id].reshape(3, 3), arm.data.site_xpos[arm.site_id])


# ---------------------------------------------------------------------------
# Jacobian: joint speeds -> gripper velocity
# ---------------------------------------------------------------------------


def jacobian(arm: Arm, q: np.ndarray) -> np.ndarray:
    """The 6x6 geometric Jacobian of the gripper, in the world frame.

        [ v ]            v = linear velocity of the grasp point  (m/s)
        [ w ] = J(q) q'  w = angular velocity of the gripper     (rad/s)
                         q' = joint speeds                       (rad/s)

    Column i is "what the gripper does if only joint i turns at 1 rad/s".
    For a hinge with world axis a_i through point p_i:

        w_i = a_i
        v_i = a_i x (p_gripper - p_i)
    """
    arm.set_q(q)
    jac_p = np.zeros((3, arm.model.nv))
    jac_r = np.zeros((3, arm.model.nv))
    mujoco.mj_jacSite(arm.model, arm.data, jac_p, jac_r, arm.site_id)
    return np.vstack([jac_p[:, arm.dof_adr], jac_r[:, arm.dof_adr]])


def jacobian_by_hand(arm: Arm, q: np.ndarray) -> np.ndarray:
    """The same Jacobian from the cross-product formula.  Used to check ``jacobian``."""
    arm.set_q(q)
    p_grip = arm.data.site_xpos[arm.site_id]
    J = np.zeros((6, arm.n))
    for i, j in enumerate(arm.joint_ids):
        a = arm.data.xaxis[j]  # joint axis in the world frame
        p = arm.data.xanchor[j]  # a point on that axis in the world frame
        J[:3, i] = np.cross(a, p_grip - p)
        J[3:, i] = a
    return J


@dataclass
class JacobianSummary:
    J: np.ndarray
    singular_values: np.ndarray  # of the full 6x6
    manipulability: float  # sqrt(det(J J^T)) = product of singular values
    condition: float  # largest / smallest singular value
    weakest_direction: np.ndarray  # 6-vector the gripper can barely move along


def jacobian_summary(arm: Arm, q: np.ndarray) -> JacobianSummary:
    """How well-conditioned the arm is at this pose.

    The singular values of J are the gains from joint speed to gripper speed
    along six orthogonal directions.  When the smallest one reaches zero the
    arm is at a singularity: there is a direction it cannot move in at all,
    and IK has to ask for huge joint motion to make small gripper motion.
    """
    J = jacobian(arm, q)
    U, s, _ = np.linalg.svd(J)
    return JacobianSummary(
        J=J,
        singular_values=s,
        manipulability=float(np.prod(s)),
        condition=float(s[0] / max(s[-1], 1e-12)),
        weakest_direction=U[:, -1],
    )


# ---------------------------------------------------------------------------
# Inverse kinematics: gripper pose -> joint angles
# ---------------------------------------------------------------------------


@dataclass
class IKStep:
    """Everything that happened in one iteration of the solver."""

    q: np.ndarray  # joint angles at the start of this iteration
    T: np.ndarray  # gripper pose at q
    error: np.ndarray  # 6-vector: [position error (m), rotation error (rad)], gripper frame
    pos_err: float  # |error[:3]|, metres
    rot_err: float  # |error[3:]|, radians
    J: np.ndarray  # d(error)/dq, 6x6
    mu: float  # Levenberg-Marquardt damping used this iteration
    dq: np.ndarray  # the step taken (zeros on the final, converged entry)
    dq_free: np.ndarray  # the step the formula gives when joint limits are ignored
    limits_active: bool  # True if joint limits changed the step
    at_limit: np.ndarray  # per joint: is it sitting on a limit after this step


@dataclass
class IKTrace:
    steps: List[IKStep] = field(default_factory=list)
    target: Optional[np.ndarray] = None
    converged: bool = False
    q_final: Optional[np.ndarray] = None
    solve_ms: float = 0.0
    gain: float = 1.0  # step size alpha the solve used (1 = i2rt's setting)
    max_iters: int = 200  # iteration budget the solve was given

    @property
    def iterations(self) -> int:
        return max(len(self.steps) - 1, 0)


def solve_ik_trace(
    arm: Arm,
    target: np.ndarray,
    q0: np.ndarray,
    max_iters: int = 200,
    pos_threshold: float = 1e-4,
    ori_threshold: float = 1e-4,
    damping: float = 1e-4,
    lm_damping: float = 1.0,
    dt: float = 0.01,
    solver: str = "quadprog",
    gain: float = 1.0,
) -> IKTrace:
    """Solve IK exactly as ``i2rt.robots.kinematics.Kinematics.ik`` does, but keep every step.

    With the defaults this is i2rt's solver, setting for setting.  ``gain`` (alpha below) is
    the one extra knob: i2rt leaves it at 1.

    There is no formula that gives joint angles from a pose directly, so the
    solver starts at q0 and improves it a step at a time.  Each iteration:

    1. Measure the error e: the 6-vector motion (3 translation, 3 rotation)
       that would carry the gripper onto the target.

           e = log(T_gripper^-1 @ T_target)

    2. Linearise.  Near the current q, a small joint step dq changes the
       error by J dq, where J = d(e)/dq.  Removing all of the error in one
       step would mean  e + J dq = 0.  We ask for a fraction alpha of that:

           alpha e + J dq = 0,     0 < alpha <= 1     (alpha = gain)

    3. Solve for the step with damped least squares:

           minimise   |J dq + alpha e|^2 + (mu + lambda) |dq|^2
           subject to (q_min - q) <= dq <= (q_max - q)     (scaled by 0.95)

       with mu = lm_damping * |alpha e|^2  and  lambda = damping.
       Without the limits this has the closed form

           dq = -alpha (J^T J + (mu + lambda) I)^-1 J^T e

       mu is large when far from the target (small, careful steps) and
       vanishes close to it (full Newton steps, fast convergence).

    4. Take the step: q <- q + dq.  Stop when both the position and the
       rotation error are below their thresholds.

    alpha = 1 aims to remove the whole error every iteration, which reaches
    the answer in the fewest iterations.  That is all i2rt needs, because it
    only uses the final q.  A smaller alpha removes a fraction of the error
    each time: near the goal the error shrinks by a factor (1 - alpha) per
    iteration, so the same answer arrives over many more, smaller steps.
    Small alphas need a larger ``max_iters`` than the default.

    Note that dt cancels out: mink returns a velocity v = dq / dt and the
    loop integrates it for dt, so each iteration applies the whole step dq.
    """
    cfg = mink.Configuration(arm.model)
    cfg.update(arm.full_q(q0))

    task = mink.FrameTask(
        frame_name=arm.site_name,
        frame_type="site",
        position_cost=1.0,
        orientation_cost=1.0,
        gain=gain,
        lm_damping=lm_damping,
    )
    task.set_target(mink.SE3.from_matrix(target))

    nv = arm.model.nv
    span = arm.upper - arm.lower
    trace = IKTrace(target=target.copy(), gain=gain, max_iters=max_iters)
    t0 = time.perf_counter()

    def snapshot() -> tuple:
        q = cfg.q[arm.qpos_adr].copy()
        T = cfg.get_transform_frame_to_world(arm.site_name, "site").as_matrix()
        e = task.compute_error(cfg)
        return q, T, e

    for _ in range(max_iters):
        q, T, e = snapshot()
        J_full = task.compute_jacobian(cfg)  # 6 x nv, d(error)/dq
        mu = lm_damping * gain**2 * float(e @ e)

        # Step 3, closed form, ignoring joint limits (for comparison only).
        H = J_full.T @ J_full + (mu + damping) * np.eye(nv)
        dq_free_full = -gain * np.linalg.solve(H, J_full.T @ e)

        # Step 3, as actually solved: the same objective with joint limits.
        v = mink.solve_ik(cfg, [task], dt, solver, damping=damping)
        dq_full = v * dt

        # Step 4.
        cfg.integrate_inplace(v, dt)

        q_next = cfg.q[arm.qpos_adr]
        trace.steps.append(
            IKStep(
                q=q,
                T=T,
                error=e,
                pos_err=float(np.linalg.norm(e[:3])),
                rot_err=float(np.linalg.norm(e[3:])),
                J=J_full[:, arm.dof_adr].copy(),
                mu=mu,
                dq=dq_full[arm.dof_adr].copy(),
                dq_free=dq_free_full[arm.dof_adr].copy(),
                limits_active=not np.allclose(dq_full, dq_free_full, atol=1e-6),
                at_limit=(q_next - arm.lower < 1e-3 * span) | (arm.upper - q_next < 1e-3 * span),
            )
        )

        e_next = task.compute_error(cfg)
        if np.linalg.norm(e_next[:3]) <= pos_threshold and np.linalg.norm(e_next[3:]) <= ori_threshold:
            trace.converged = True
            break

    # Final entry: where the solver ended up (no further step taken).
    q, T, e = snapshot()
    trace.steps.append(
        IKStep(
            q=q,
            T=T,
            error=e,
            pos_err=float(np.linalg.norm(e[:3])),
            rot_err=float(np.linalg.norm(e[3:])),
            J=task.compute_jacobian(cfg)[:, arm.dof_adr].copy(),
            mu=lm_damping * gain**2 * float(e @ e),
            dq=np.zeros(arm.n),
            dq_free=np.zeros(arm.n),
            limits_active=False,
            at_limit=(q - arm.lower < 1e-3 * span) | (arm.upper - q < 1e-3 * span),
        )
    )
    trace.q_final = q
    trace.solve_ms = (time.perf_counter() - t0) * 1e3
    return trace


# ---------------------------------------------------------------------------
# Dynamics: what the motors have to do
# ---------------------------------------------------------------------------


def gravity_torques(arm: Arm, q: np.ndarray, payload_kg: float = 0.0) -> np.ndarray:
    """Torque each motor must apply just to hold this pose still, in N.m.

    Every link of mass m_k pulls down with force m_k g at its centre of mass.
    A force F at a point whose Jacobian is J_k produces joint torques J_k^T F,
    so holding the arm up takes

        tau_g(q) = sum over links of  J_k(q)^T [0, 0, m_k g]

    MuJoCo computes this sum as ``qfrc_bias`` when the joint speeds are zero.
    A payload held at the grasp point adds one more term of the same shape.
    """
    arm.set_q(q)
    tau = arm.data.qfrc_bias[arm.dof_adr].copy()
    if payload_kg > 0.0:
        J_grip = jacobian(arm, q)[:3]  # linear part, at the grasp point
        tau += J_grip.T @ np.array([0.0, 0.0, payload_kg * GRAVITY])
    return tau


def gravity_torques_by_hand(arm: Arm, q: np.ndarray) -> np.ndarray:
    """The sum in the docstring above, written out.  Used to check ``gravity_torques``."""
    arm.set_q(q)
    tau = np.zeros(arm.model.nv)
    jac_p = np.zeros((3, arm.model.nv))
    for b in range(1, arm.model.nbody):
        mujoco.mj_jacBodyCom(arm.model, arm.data, jac_p, None, b)
        tau += jac_p.T @ np.array([0.0, 0.0, arm.model.body_mass[b] * GRAVITY])
    return tau[arm.dof_adr]


def mass_matrix(arm: Arm, q: np.ndarray) -> np.ndarray:
    """The joint-space inertia matrix M(q), 6x6, in kg.m^2.

    It plays the role of mass in  tau = M(q) q'' + (velocity terms) + tau_g(q).

    M[i, i]  how hard joint i is to accelerate with the others held still.
             It changes with pose: the shoulder feels heavier with the arm
             stretched out than tucked in.
    M[i, j]  coupling: accelerating joint j produces a reaction torque at
             joint i that its motor has to resist.
    """
    arm.set_q(q)
    nv = arm.model.nv
    M = np.zeros((nv, nv))
    # Column i of M is the torque needed for a unit acceleration of joint i alone.
    for i in range(nv):
        unit_accel = np.zeros(nv)
        unit_accel[i] = 1.0
        column = np.zeros(nv)
        mujoco.mj_mulM(arm.model, arm.data, column, unit_accel)
        M[:, i] = column
    return M[np.ix_(arm.dof_adr, arm.dof_adr)]


def link_masses(arm: Arm) -> List[tuple]:
    """(body name, mass in kg) for every body in the model."""
    return [(arm.model.body(b).name, float(arm.model.body_mass[b])) for b in range(1, arm.model.nbody)]
