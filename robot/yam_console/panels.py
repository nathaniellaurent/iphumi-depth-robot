"""HTML for the explorer's side panels.  Formatting only; no math lives here.

Formulas are LaTeX, typeset in the browser by KaTeX (``yam_console/tex.py``). Prose helpers (``_h``,
``_note``, ``_intro``, ``_kv`` labels, ``_bars`` labels) typeset each ``$...$`` they contain; ``_eq``
lines and ``_matrix`` labels are TeX throughout. ``_p`` does not, since it also carries messages from
outside; wrap its math in ``tex.md`` by hand.
"""

from __future__ import annotations

import html
from typing import List, Optional, Sequence

import numpy as np

from yam_console import kinematics_core as kc
from yam_console import tex
from yam_console import theme

JOINT_LABELS = ["J1 base", "J2 shoulder", "J3 elbow", "J4 wrist pitch", "J5 wrist yaw", "J6 wrist roll"]
JOINT_HEX = theme.JOINT_HEX
JOINT_RGB = theme.JOINT_RGB

# Teaching text (how it is computed, why it matters) is shown only when the Explain switch is on.
SHOW_NOTES = False


# ------------------------------------------------------------------ pieces


def _wrap(*parts: str) -> str:
    return f'<div class="g-wrap">{"".join(parts)}</div>'


def _h(title: str) -> str:
    return f'<div class="g-h">{tex.md(title)}</div>'


def _p(text: str) -> str:
    """A line that carries state (a result, a warning). Always shown."""
    return f'<div class="g-p">{text}</div>'


def _note(text: str, always: bool = False) -> str:
    """Teaching prose. Hidden unless SHOW_NOTES."""
    return f'<div class="g-note">{tex.md(text)}</div>' if (always or SHOW_NOTES) else ""


def _intro(text: str) -> str:
    return _note(text, always=True)


def _eq(*lines: str, always: bool = False) -> str:
    """Display equations, one per line. Each line is TeX."""
    if not (always or SHOW_NOTES):
        return ""
    return f'<div class="g-eq">{"".join(tex.display(line) for line in lines)}</div>'


def _status(cls: str, text: str) -> str:
    return f'<span class="g-{cls}">{text}</span>'


def _jcol(i: int) -> str:
    """Joint i's column label, in its colour (TeX)."""
    return rf"{{\small\textcolor{{{JOINT_HEX[i]}}}{{\textbf{{J{i + 1}}}}}}}"


def _jcols(n: int) -> List[str]:
    return [_jcol(i) for i in range(n)]


def _lab(text: str) -> str:
    """A small text label for a matrix row or column (TeX)."""
    return rf"{{\small\text{{{text}}}}}"


def _matrix(
    M: np.ndarray,
    rows: Optional[Sequence[str]] = None,
    cols: Optional[Sequence[str]] = None,
    fmt: str = "{:+.3f}",
    heat: bool = True,
    lhs: Optional[str] = None,
    split: bool = False,
) -> str:
    """A bracketed matrix, typeset. ``rows`` / ``cols`` are TeX labels. With ``heat``, accent entries are
    positive, copper negative, stronger = larger. ``lhs`` names it; ``split`` draws a 4×4 transform as [R | p]."""
    src = tex.matrix(
        M, rows=rows, cols=cols, fmt=fmt, heat=(theme.HEAT_POS, theme.HEAT_NEG) if heat else None, lhs=lhs, split=split
    )
    return f'<div class="g-mat">{tex.display(src)}</div>'


_num = tex.num


def _bars(labels: Sequence[str], values: np.ndarray, full_scale: float, unit: str) -> str:
    """Horizontal bars growing left (negative) or right (positive) from a centre line."""
    out = ['<table class="g-num" style="width:100%">']
    if unit:
        out.append(f'<tr class="head"><td></td><td>{unit}</td><td></td></tr>')
    for label, v in zip(labels, values):
        frac = min(abs(v) / full_scale, 1.0) * 50.0
        left = 50.0 - frac if v < 0 else 50.0
        tint = theme.HEAT_NEG if v < 0 else theme.HEAT_POS
        out.append(
            f'<tr><td class="l">{tex.md(label)}</td><td>{_num("{:+.2f}", v)}</td>'
            f'<td style="width:50%"><div class="g-bar"><div class="mid"></div>'
            f'<div class="fill" style="left:{left:.1f}%;width:{frac:.1f}%;background:rgba({tint},0.8)"></div></div></td></tr>'
        )
    out.append("</table>")
    return "".join(out)


def _kv(rows: Sequence[tuple]) -> str:
    """Label / value pairs, values right-aligned in mono. Labels typeset their ``$...$``."""
    return '<div class="g-kv">' + "".join(f'<div class="k">{tex.md(k)}</div><div class="v">{v}</div>' for k, v in rows) + "</div>"


def _pose_rows(T: np.ndarray) -> str:
    p, rpy = T[:3, 3] * 1e3, np.degrees(kc.R_to_rpy(T[:3, :3]))
    return _matrix(
        np.array([p, rpy]),
        rows=[r"p\;(\text{mm})", r"\phi\,\theta\,\psi\;(^\circ)"],
        cols=[r"x\,/\,\phi", r"y\,/\,\theta", r"z\,/\,\psi"],
        fmt="{:+.1f}",
        heat=False,
    )


def _vec(v: np.ndarray, fmt: str = "{:+.3f}") -> str:
    return "[" + ", ".join(_num(fmt, x) for x in v) + "]"


# -------------------------------------------------------------------- FK

FK_INTRO = _wrap(
    _intro(
        "<b>Forward kinematics</b> answers: given the six joint angles, where is the gripper? "
        "Move a slider and watch the pose below change."
    )
)


def fk_html(arm: kc.Arm, q: np.ndarray, chain: List[kc.ChainLink], selected: str, mujoco_gap: float) -> str:
    T = chain[-1].T_world
    parts = [
        _h("Grasp point, world frame"),
        _note(_grasp_point_note(arm)),
        _pose_rows(T),
        _h("Transform $T$, world → grasp point"),
        _matrix(T, fmt="{:+.3f}", heat=False, lhs=r"T = \begin{bmatrix} R & p \\ 0 & 1 \end{bmatrix}", split=True),
        _note("$R$, top-left 3×3, is the gripper's orientation; $p$, the right column, is its position in metres."),
        _h("How it is computed") if SHOW_NOTES else "",
        _eq(
            r"T_{\text{world}\to\text{gripper}} = T_{\text{base}}\, T_1(q_1)\, T_2(q_2) \cdots T_6(q_6)\, T_{\text{site}}",
            r"T_i(q_i) = T_{\text{fixed},i}\; \operatorname{Rot}(a_i, q_i)",
        ),
        _note(
            "Each link adds one 4×4 matrix: a fixed part from the CAD (where it is bolted to the previous link) "
            "times a rotation by its joint angle. Multiplying them base to tip gives the gripper pose."
        ),
        _kv([("chain product vs MuJoCo", f"{mujoco_gap:.1e} m")]),
    ]
    if selected == "Whole chain":
        rows = "".join(
            f'<tr><td class="l">{_link_name(arm, c)}</td>'
            f'<td>{"" if c.axis is None else _num("{:+.1f}", np.degrees(c.angle))}</td>'
            + "".join(f"<td>{_num('{:+.0f}', v * 1e3)}</td>" for v in c.T_world[:3, 3])
            + "</tr>"
            for c in chain
        )
        parts += [
            _h("The chain, base to tip"),
            '<table class="g-num"><tr class="head"><td></td><td>angle °</td><td>x mm</td><td>y mm</td><td>z mm</td></tr>'
            f"{rows}</table>",
            _note("Pick a link in the dropdown above to see its matrices."),
        ]
    else:
        c = next(c for c in chain if c.name == selected)
        parts.append(_h(f"Link: {_link_name(arm, c)}"))
        parts += [
            _note(r"$T_{\text{fixed}}$: where this link is mounted on the previous one."),
            _matrix(c.T_fixed, heat=False, lhs=r"T_{\text{fixed}}", split=True),
        ]
        if c.axis is not None:
            a = ", ".join(_num("{:+.0f}", x) for x in c.axis)
            parts += [
                _note(
                    rf"$\operatorname{{Rot}}(a, q)$: rotation by $q = {np.degrees(c.angle):+.1f}^\circ$ about the link's "
                    rf"axis $a = [{a}]$. This is the only part the motor changes."
                ),
                _matrix(c.T_joint, heat=False, lhs=r"\operatorname{Rot}(a, q)", split=True),
                _matrix(c.T_local, heat=False, lhs=r"T_i = T_{\text{fixed}} \operatorname{Rot}(a, q)", split=True),
            ]
        else:
            parts.append(_note("This link has no motor, so it contributes only its fixed transform."))
        parts += [
            _note("Product of every matrix up to and including this link (its frame in the world):"),
            _matrix(c.T_world, heat=False, lhs=r"T_{\text{world}}", split=True),
        ]
    return _wrap(*parts)


def _grasp_point_note(arm: kc.Arm) -> str:
    """Which physical point the pose below describes."""
    if arm.site_name != "grasp_site":
        return f"The point tracked is the model's <code>{arm.site_name}</code> site."
    if arm.end_effector == "stock":
        return "The point tracked is the grasp point: midway between the far ends of the two stock fingertips."
    return (
        "The point tracked is the grasp point: midway between the far ends of the two TPU fingers, "
        f"{arm.fingertip_reach * 1e3:.1f} mm further out than on the stock gripper."
    )


def _link_name(arm: kc.Arm, c: kc.ChainLink) -> str:
    if c.name in arm.joint_names:
        i = arm.joint_names.index(c.name)
        return f'<span style="color:{JOINT_HEX[i]};font-weight:600">{JOINT_LABELS[i]}</span>'
    return c.name


# -------------------------------------------------------------------- IK

IK_INTRO = _wrap(
    _intro(
        "<b>Inverse kinematics</b> answers the reverse question: which joint angles put the gripper at a goal pose? "
        "Drag the <b>goal</b> gizmo in the 3D view (arrows move it, arcs rotate it), then press Solve."
    ),
    _intro(
        "There is no direct formula, so the solver improves a guess step by step. "
        "The playback below replays those steps; they are the solver's search, not a motion the real arm would make."
    ),
    _intro(
        "How many steps it takes is an outcome, not a setting: the solver stops once it is within 0.1 mm of the goal. "
        "<b>Step size</b> changes that. At 1.0 each iteration tries to remove the whole error, which is what i2rt "
        "does because it only needs the final answer. Lower it and each iteration removes only that fraction, "
        "so the same answer arrives over more, smaller steps and the path is smoother."
    ),
)


PLOT_FLOOR = 1e-4  # a log plot cannot show zero; smaller errors are drawn at this value
_POS_COLOR, _ROT_COLOR = theme.ACCENT, theme.JOINT_HEX[1]


def error_plot_svg(trace: kc.IKTrace, idx: int) -> str:
    """Position and rotation error against iteration, log scale, with a marker at iteration ``idx``.

    Drawn as inline SVG rather than a chart widget so it scales with the panel and can show the
    current iteration.
    """
    steps = trace.steps
    n = max(len(steps) - 1, 1)
    series = [
        (np.maximum([s.pos_err * 1e3 for s in steps], PLOT_FLOOR), _POS_COLOR, "position error (mm)"),
        (np.maximum([np.degrees(s.rot_err) for s in steps], PLOT_FLOOR), _ROT_COLOR, "rotation error (deg)"),
    ]
    lo = int(np.floor(np.log10(min(v.min() for v, _, _ in series))))
    hi = int(np.ceil(np.log10(max(v.max() for v, _, _ in series))))
    hi = max(hi, lo + 1)

    W, H, left, right, top, bottom = 420, 230, 46, 10, 26, 30
    x_of = lambda i: left + (W - left - right) * i / n  # noqa: E731
    y_of = lambda v: top + (H - top - bottom) * (hi - np.log10(v)) / (hi - lo)  # noqa: E731

    out = [
        f'<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;display:block;margin:0.4em 0" '
        'font-family="ui-monospace,Menlo,monospace" font-size="10" fill="currentColor">'
    ]
    for k in range(lo, hi + 1):  # one grid line per factor of ten
        y = y_of(10.0**k)
        label = f"{10.0**k:g}" if -4 <= k <= 4 else f"1e{k}"
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{W - right}" y2="{y:.1f}" stroke="rgba(128,128,128,0.3)"/>')
        out.append(f'<text x="{left - 5}" y="{y + 3:.1f}" text-anchor="end">{label}</text>')
    tick_every = max(1, int(np.ceil(n / 8)))
    for i in list(range(0, n, tick_every)) + [n]:
        if i != n and n - i < tick_every / 2:  # do not crowd the last label
            continue
        out.append(f'<text x="{x_of(i):.1f}" y="{H - bottom + 13}" text-anchor="middle">{i}</text>')
    out.append(f'<text x="{(left + W - right) / 2:.1f}" y="{H - 3}" text-anchor="middle" opacity="0.7">iteration</text>')

    # Where playback is now.
    out.append(
        f'<line x1="{x_of(idx):.1f}" y1="{top}" x2="{x_of(idx):.1f}" y2="{H - bottom}" '
        'stroke="rgba(128,128,128,0.9)" stroke-dasharray="3 3"/>'
    )
    legend_x = left
    for values, color, label in series:
        points = " ".join(f"{x_of(i):.1f},{y_of(v):.1f}" for i, v in enumerate(values))
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.8"/>')
        if len(values) <= 40:  # show each iteration as a dot while there is room
            out += [f'<circle cx="{x_of(i):.1f}" cy="{y_of(v):.1f}" r="2" fill="{color}"/>' for i, v in enumerate(values)]
        out.append(f'<circle cx="{x_of(idx):.1f}" cy="{y_of(values[idx]):.1f}" r="4" fill="{color}"/>')
        out.append(f'<rect x="{legend_x}" y="6" width="10" height="3" fill="{color}"/>')
        out.append(f'<text x="{legend_x + 14}" y="12">{label}</text>')
        legend_x += 150
    out.append("</svg>")
    return "".join(out)


def ik_html(arm: kc.Arm, trace: kc.IKTrace, idx: int, goal: np.ndarray, q: np.ndarray) -> str:
    n = trace.iterations
    step = trace.steps[idx]
    last = trace.steps[-1]
    goal_moved = trace.target is None or np.abs(trace.target - goal).max() > 1e-9
    arm_moved = np.abs(step.q - q).max() > 1e-9

    if trace.converged:
        status = (
            f'<span class="g-ok">Converged</span> in {n} iteration{"s" if n != 1 else ""} '
            f"({trace.solve_ms:.1f} ms of computing)."
        )
    else:
        status = (
            f'<span class="g-fault">Did not converge</span> in {n} iterations: stopped '
            f"{last.pos_err * 1e3:.1f} mm and {np.degrees(last.rot_err):.1f}° from the goal. "
            "The goal is out of reach, or the solver is stuck against a joint limit. Try a different start pose."
        )
    stale = ""
    if goal_moved or arm_moved:
        what = "goal" if goal_moved else "arm"
        stale = _p(_status("warn", f"The {what} has moved since this solve. Press Solve to update."))

    e = step.error
    err_table = (
        _matrix(
            np.array([np.r_[e[:3] * 1e3, step.pos_err * 1e3], np.r_[np.degrees(e[3:]), np.degrees(step.rot_err)]]),
            rows=[r"e_p\;(\text{mm})", r"e_\omega\;(^\circ)"],
            cols=["x", "y", "z", r"\lVert\cdot\rVert"],
            fmt="{:+.3f}",
            heat=False,
        )
    )

    parts = [
        error_plot_svg(trace, idx),
        _h("Goal"),
        _pose_rows(goal),
        _h("Result"),
        _p(status),
        stale,
        _h(f"Iteration {idx} of {n}"),
        _note("<b>1. Error</b> $e$: the motion that would carry the gripper onto the goal, in the gripper's own frame."),
        err_table,
    ]
    if idx < len(trace.steps) - 1:
        dq_rows = [np.degrees(step.dq)]
        dq_labels = [r"\Delta q\;(^\circ)"]
        if step.limits_active:
            dq_rows.append(np.degrees(step.dq_free))
            dq_labels.append(r"\Delta q_{\text{no limits}}")
        hit = [JOINT_LABELS[i] for i in range(arm.n) if step.at_limit[i]]
        mu = tex.sci(step.mu)
        parts += [
            _note(r"<b>2. Linearise</b>: $J = \partial e / \partial q$ says how each joint changes the error."),
            _matrix(step.J, rows=["x", "y", "z", "r_x", "r_y", "r_z"], cols=_jcols(arm.n)),
            _note(
                rf"<b>3. Solve for the step</b> with step size $\alpha = {trace.gain:.2f}$ and damping "
                rf"$\mu = \lVert \alpha e \rVert^2 = {mu}$ "
                f"({'far from the goal, so steps are cautious' if step.mu > 1e-3 else _near_goal_note(trace.gain)})."
            ),
            _matrix(np.array(dq_rows), rows=dq_labels, cols=_jcols(arm.n), fmt="{:+.2f}"),
            _note(
                "A joint limit changed this step: compare the two rows."
                if step.limits_active
                else "No joint limit was in the way, so the step equals the closed-form answer below."
            ),
            _p(_status("fault", f"At a limit after this step: {', '.join(hit)}.")) if hit else "",
            _note(r"<b>4. Take the step</b>: $q \leftarrow q + \Delta q$, then repeat."),
        ]
    else:
        parts.append(_note("This is where the solver stopped. No further step was taken."))
    parts += [
        _h("The math of one iteration") if SHOW_NOTES else "",
        _eq(
            r"e = \log\!\left(T_{\text{gripper}}^{-1}\, T_{\text{goal}}\right)",
            r"J = \frac{\partial e}{\partial q}",
            r"\min_{\Delta q}\; \lVert J\,\Delta q + \alpha e \rVert^2 + (\mu + \lambda)\,\lVert \Delta q \rVert^2"
            r"\quad \text{s.t.}\quad q_{\min} \le q + \Delta q \le q_{\max}",
            r"\Delta q = -\alpha \left(J^\top J + (\mu + \lambda) I\right)^{-1} J^\top e \qquad \text{(no limit active)}",
            r"q \leftarrow q + \Delta q",
        ),
        _note(
            rf"$\alpha = {trace.gain:.2f}$ is the step size: the fraction of the error each iteration tries to remove. "
            r"Near the goal the error shrinks by a factor $(1 - \alpha)$ per iteration, so a small $\alpha$ means many "
            "small steps."
        ),
        _note(
            r"$\mu = \lVert \alpha e \rVert^2$ shrinks as the error shrinks; $\lambda = 10^{-4}$ is a small constant that "
            "keeps the matrix invertible. "
            "This is the Levenberg–Marquardt method, solved as a small quadratic program by the mink library"
            + (
                ", with the same settings i2rt uses on the real arm."
                if trace.gain == 1.0
                else f". i2rt uses $\\alpha = 1$ and at most 200 iterations; this solve was allowed {trace.max_iters}."
            )
        ),
    ]
    return _wrap(*parts)


def _near_goal_note(gain: float) -> str:
    if gain == 1.0:
        return "close to the goal, so this is nearly a full Newton step"
    return f"close to the goal, so this is nearly {gain:.2f} of a full Newton step"


# -------------------------------------------------------------- Jacobian

JACOBIAN_INTRO = _wrap(
    _intro(
        "The <b>Jacobian</b> $J(q)$ converts joint speeds into gripper velocity at the current pose. "
        "It is the local, linear version of FK, and it is what IK inverts at every step."
    ),
    _eq(r"\begin{bmatrix} v \\ \omega \end{bmatrix} = J(q)\, \dot q", always=True),
)


def jacobian_html(s: kc.JacobianSummary) -> str:
    n = s.J.shape[1]
    cond_note = (
        "Well conditioned: the gripper can move freely in every direction."
        if s.condition < 50
        else "Getting close to a singularity: one direction is much harder to move in than the others."
        if s.condition < 500
        else "Near a singularity: the arm has almost lost a direction of motion, and IK steps blow up here."
    )
    w = s.weakest_direction
    return _wrap(
        _h("$J$ at this pose (world frame)"),
        _matrix(
            s.J,
            rows=["v_x", "v_y", "v_z", r"\omega_x", r"\omega_y", r"\omega_z"],
            cols=_jcols(n),
        ),
        _note(
            "Column $i$ is what the gripper does if only joint $i$ turns at 1 rad/s: top three rows are the grasp "
            "point's velocity in m/s, bottom three its rotation rate in rad/s. The coloured arrows in the 3D view are "
            "the top three rows of each column."
        ),
        _eq(r"J_{:,i} = \begin{bmatrix} a_i \times (p_{\text{gripper}} - p_i) \\ a_i \end{bmatrix}"),
        _note("$a_i$ is joint $i$'s axis and $p_i$ a point on it (the coloured lines on the arm)."),
        _h("Singular values"),
        _bars([f"$\\sigma_{i + 1}$" for i in range(len(s.singular_values))], s.singular_values, float(s.singular_values[0]), ""),
        _note(
            r"The singular values $\sigma$ are the gains from joint speed to gripper speed along six independent "
            "directions. A value near zero means a direction the gripper cannot move in."
        ),
        _kv(
            [
                (r"condition number $\sigma_1 / \sigma_6$", f"{s.condition:.1f}"),
                (r"manipulability $\sigma_1 \cdots \sigma_6$", f"{s.manipulability:.2e}"),
                ("weakest direction $v$", _vec(w[:3], "{:+.2f}")),
                (r"weakest direction $\omega$", _vec(w[3:], "{:+.2f}")),
            ]
        ),
        _p(cond_note),
        _note(r"Try it: straighten the elbow (J3 to 0°) or line J4 and J6 up, and watch $\sigma_6$ collapse."),
    )


# -------------------------------------------------------------- Dynamics

DYNAMICS_INTRO = _wrap(
    _intro(
        "Kinematics is geometry only. <b>Dynamics</b> adds mass: the torque each motor needs. "
        "The values below update with the pose, so pose the arm on the FK tab and compare."
    ),
    _eq(r"\tau = M(q)\,\ddot q + C(q, \dot q)\,\dot q + \tau_g(q)", always=True),
    _intro(r"At rest only the last term is left: $\tau_g$, the torque needed just to hold the arm up."),
)


def dynamics_html(
    arm: kc.Arm, tau_arm: np.ndarray, tau_total: np.ndarray, payload: float, M: np.ndarray
) -> str:
    full_scale = max(10.0, float(np.abs(tau_total).max()))
    labels = [f'<span style="color:{JOINT_HEX[i]};font-weight:600">{JOINT_LABELS[i]}</span>' for i in range(arm.n)]
    masses = kc.link_masses(arm)
    mass_rows = "".join(f'<tr><td class="l">{name}</td><td>{m:.3f}</td></tr>' for name, m in masses)
    parts = [
        _h(r"Holding torque $\tau_g$ at this pose"),
        _bars(labels, tau_total, full_scale, "N·m"),
        _note(f"Bars are full at ±{full_scale:.0f} N·m. Sign follows each joint's positive direction."),
    ]
    if payload > 0:
        parts += [
            _p(f"Of which the {payload:.2f} kg payload contributes:"),
            _matrix((tau_total - tau_arm)[None, :], rows=[r"\tau_{\text{payload}}"], cols=_jcols(arm.n), fmt="{:+.2f}"),
        ]
    parts += [
        _eq(r"\tau_g(q) = \sum_{\text{links } k} J_k(q)^\top \begin{bmatrix} 0 & 0 & m_k g \end{bmatrix}^\top"),
        _note(
            "Each link's weight acts at its centre of mass; the Jacobian of that point turns the force into joint "
            "torques. The shoulder and elbow carry the most when the arm is stretched out horizontally, and almost "
            "nothing when it points straight up."
        ),
        _h("Mass matrix $M(q)$, kg·m²"),
        _matrix(M, rows=_jcols(arm.n), cols=_jcols(arm.n), fmt="{:+.4f}"),
        _note(
            "Diagonal: how hard each joint is to accelerate with the others held still. It depends on the pose: "
            "the shoulder's entry grows as the arm reaches out. Off-diagonal: coupling, the reaction torque one "
            "joint feels when another accelerates."
        ),
        _h("Link masses, kg"),
        f'<table class="g-num">{mass_rows}'
        f'<tr class="total"><td class="l">total</td><td>{sum(m for _, m in masses):.3f}</td></tr></table>',
    ]
    if arm.added_parts:
        part_rows = "".join(
            f'<tr><td class="l">{part.name}</td><td>{part.mass_kg * 1e3:.0f}</td><td class="l g-dim">{part.source}</td></tr>'
            for part in arm.added_parts
        )
        parts += [
            _h("Where this end effector's mass comes from"),
            f'<table class="g-num"><tr class="head"><td></td><td>g</td><td></td></tr>{part_rows}</table>',
            _p(
                "<b>None of these has been weighed.</b> \"Sliced file\" is the filament the slicer laid down for "
                "that part at its infill, with supports and brim left out. \"Estimate\" is for parts with no sliced "
                "file, scaled from the ones that have one. Screws, nuts and a phone case are not counted. To use "
                "real weights, set <code>MEASURED_MASS_KG</code> in <code>yam_console/umi_model.py</code>."
            ),
        ]
    return _wrap(*parts)


# -------------------------------------------------------------- Handheld

HANDHELD_INTRO = _wrap(
    _intro(
        "Demonstrations are recorded with the <b>handheld UMI</b> and replayed on the arm. For that to transfer, "
        "the camera has to sit in the same place relative to the fingers on both. Show the handheld on the "
        "gripper to see it, and read the numbers below to check it."
    ),
    _intro(
        "Both are lined up on the <b>grip frame</b>: centre plane between the fingers, at the face where the TPU "
        "fingers leave their holders. x points to the right finger, y along the fingers, z up."
    ),
)


def handheld_html(arm_points, hand_points, urdf_name: str) -> str:
    """Tool points on the arm against the handheld.  ``arm_points`` is None without a phone on the arm."""
    if arm_points is None or hand_points is None:
        return _wrap(
            _note(
                '<span class="g-warn">Pick one of the "UMI fingers + phone" end effectors above. '
                "The comparison needs the phone camera on the arm.</span>"
            )
        )
    mm = lambda v: _vec(np.asarray(v) * 1e3, "{:+.2f}")  # noqa: E731
    cam_gap = float(np.linalg.norm(arm_points.camera - hand_points.camera)) * 1e3
    cam_turn = float(np.degrees(np.arccos(np.clip((np.trace(arm_points.camera_R.T @ hand_points.camera_R) - 1) / 2, -1, 1))))
    tip_diff = (arm_points.fingertip - hand_points.fingertip) * 1e3
    tip_gap = float(np.linalg.norm(tip_diff))

    def verdict(off: float, tolerance: float, unit: str) -> str:
        if off <= tolerance:
            return f'<span class="g-ok">match</span> ({off:.3f} {unit})'
        return f'<span class="g-fault">{off:.2f} {unit} apart</span>'

    cell = 'style="text-align:left"'
    gap = lambda v: _num("{:.1f}", v * 1e3)  # noqa: E731
    rows = [
        ("camera lens x, y, z", mm(hand_points.camera), mm(arm_points.camera), verdict(cam_gap, 0.01, "mm")),
        (
            "camera pitched down",
            f"{hand_points.camera_pitch_down_deg:.2f}°",
            f"{arm_points.camera_pitch_down_deg:.2f}°",
            verdict(cam_turn, 0.01, "deg"),
        ),
        ("fingertip point x, y, z", mm(hand_points.fingertip), mm(arm_points.fingertip), verdict(tip_gap, 0.05, "mm")),
        ("finger gap, fully open", gap(hand_points.finger_gap_open), gap(arm_points.finger_gap_open), ""),
        ("finger gap, fully closed", gap(hand_points.finger_gap_closed), gap(arm_points.finger_gap_closed), ""),
        ("finger gap, now", gap(hand_points.finger_gap), gap(arm_points.finger_gap), ""),
    ]
    body = ""
    for label, on_hand, on_arm, result in rows:
        # Label and verdict on one line, the two values on the next, so the table fits the panel.
        body += f'<tr><td colspan="2" class="l" style="padding-top:6px">{label} &nbsp;{result}</td></tr>'
        body += f"<tr><td {cell}>{on_hand}</td><td {cell}>{on_arm}</td></tr>"
    table = (
        '<div style="overflow-x:auto"><table class="g-num">'
        f'<tr class="head"><td {cell}>handheld</td><td {cell}>arm</td></tr>{body}</table></div>'
        + _p("Positions in mm, in the grip frame.")
    )
    parts = [_h("Handheld against arm"), _p(f"Handheld model: <code>fastumi/{urdf_name}</code>."), table]
    if tip_gap > 0.05:
        parts.append(
            _p(
                f"<b>The fingertips are {abs(tip_diff[1]):.1f} mm {'short' if tip_diff[1] < 0 else 'long'} on the arm in this "
                "model.</b> That is the gap between i2rt's two models of the gripper: the phone mounts and finger adapters "
                "were designed on i2rt's URDF, and the explorer follows i2rt's MuJoCo model, which seats the finger slides "
                f"{abs(tip_diff[1]):.1f} mm closer to the gripper body. If the real gripper matches the URDF, the real arm "
                "matches the handheld and only this model is off. If it matches the MuJoCo model, the real fingertips "
                "are that much short of where the camera expects them."
            )
        )
    parts += [
        _note(
            "The arm's gripper opens wider than the handheld and its fingers slide independently of any trigger, so "
            "the gap only matches inside the handheld's range. The handheld shown in 3D is set to the arm's current "
            "gap, or to its own limit when the arm is beyond it."
        ),
        _h("Why the camera row matters most") if SHOW_NOTES else "",
        _note(
            "A UMI policy sees through the camera and commands the fingers. If camera-to-finger geometry differs "
            "between recording and replay, every grasp lands off by that amount."
        ),
    ]
    return _wrap(*parts)


# ------------------------------------------------------------------ Code

CODE_INTRO = _wrap(
    _intro(
        "Every number in the other tabs comes from the functions below, in "
        "<code>yam_console/kinematics_core.py</code>. Their docstrings carry the math."
    )
)


def code_html(source: str) -> str:
    """A function's source, scrollable sideways so long lines are not cut off."""
    return _wrap(
        _h("Source"),
        '<pre class="g-pre">'
        f"{html.escape(source)}</pre>",
    )


def code_live_html(arm: kc.Arm, q: np.ndarray, goal: np.ndarray, trace: kc.IKTrace) -> str:
    """The equivalent i2rt calls, with the current numbers filled in."""
    T = kc.fk(arm, q)
    q_final = trace.q_final if trace.q_final is not None else q
    code = (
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
    return _wrap(
        _h("Equivalent i2rt calls, current values"),
        f'<pre class="g-pre">{html.escape(code)}</pre>',
        _note("With the gripper model loaded, i2rt's q has two extra finger entries after these six."),
    )


# ------------------------------------------------------------------- Arm


def arm_status_html(s) -> str:
    """The status strip at the top of the Arm panel. ``s`` is an ``arm_link.LinkState``."""
    pills = []
    if not s.connected:
        pills.append(('fault' if s.error else '', "OFFLINE"))
    else:
        pills.append(("", "SIM") if s.sim else ("accent", f"LIVE {s.info.get('channel') or ''}".strip()))
        pills.append(("ok", "ARMED") if s.armed else ("", "DISARMED"))
        if not s.robot_ok:
            pills.append(("fault", "ROBOT STOPPED"))
        if s.foreign_plan:
            pills.append(("warn", "OTHER CLIENT DRIVING"))
        elif s.moving:
            pills.append(("accent", "MOVING"))
        if s.error:
            pills.append(("fault", "LINK ERROR"))
    meta = f"step {s.step} · {s.rtt_ms:.1f} ms" if s.connected else (s.host or "")
    body = "".join(f'<span class="g-pill {cls}">{html.escape(text)}</span>' for cls, text in pills)
    return f'<div class="g-strip">{body}<span class="g-meta">{html.escape(meta)}</span></div>'


def arm_message_html(s) -> str:
    if s.connected and not s.robot_ok:
        why = html.escape(s.fault or "the motor loop is not running")
        return _wrap(f'<div class="g-p"><span class="g-fault">Robot stopped: {why}.</span> '
                     "Fix the cause (power, the motor's cable), then restart the bridge (Bridge tab).</div>")
    text = s.error if (s.error and not s.message) else s.message
    if not s.connected and not s.error:
        text = "Not connected. Sliders and IK move the model only."
    if not text:
        return ""
    level = "fault" if (s.error and text == s.error) else s.message_level
    return _wrap(f'<div class="g-p"><span class="g-{level}">{html.escape(text)}</span></div>')


def arm_joints_html(ghost: np.ndarray, s, plan) -> str:
    """Per DOF: the pose you are aiming at (the ghost), where the arm is, and what Send would do.

    ``ghost`` and the link's vectors are in bridge units: radians for the joints, 0..1 for the gripper.
    ``plan`` is ``ArmLink.plan(...)`` or None.
    """
    n = len(ghost)
    labels = JOINT_LABELS[: min(n, 6)] + (["Gripper"] if n > 6 else [])
    measured = s.joint_pos if (s.connected and s.joint_pos is not None) else None

    def ang(i, v):
        if v is None:
            return '<span class="g-dim">—</span>'
        return f"{v * 100:.0f}%" if i >= 6 else _num("{:+.1f}", np.degrees(v))

    head = '<tr class="head"><td></td><td>aim °</td><td>arm °</td><td>error °</td><td>move °</td></tr>'
    rows = []
    for i in range(n):
        m = None if measured is None or i >= len(measured) else measured[i]
        err = "" if m is None else ghost[i] - m
        err_cell = '<span class="g-dim">—</span>'
        if m is not None:
            big = abs(err) > (0.05 if i >= 6 else np.radians(2.0))
            text = f"{err * 100:+.0f}%" if i >= 6 else _num("{:+.1f}", np.degrees(err))
            err_cell = f'<span class="g-warn">{text}</span>' if big else text
        move = '<span class="g-dim">—</span>'
        if plan is not None and i < len(plan[2]):
            d = plan[2][i]
            move = (f"{d * 100:+.0f}%" if i >= 6 else _num("{:+.1f}", np.degrees(d))) if abs(d) > 1e-4 else '<span class="g-dim">0</span>'
        color = JOINT_HEX[i] if i < 6 else theme.TEXT_2
        rows.append(
            f'<tr><td class="l"><span style="color:{color}">●</span> {labels[i]}</td>'
            f"<td>{ang(i, ghost[i])}</td><td>{ang(i, m)}</td><td>{err_cell}</td><td>{move}</td></tr>"
        )
    foot = ""
    if plan is not None and np.abs(plan[2]).max() > 1e-4:
        foot = _kv([("Send takes", f"{plan[1]:.1f} s"), ("largest joint change", f"{np.degrees(np.abs(plan[2][:6]).max()):.1f}°")])
    elif plan is not None:
        foot = _p('<span class="g-dim">The arm is at the ghost.</span>')
    return _wrap(_h("Joints"), f'<table class="g-num" style="width:100%">{head}{"".join(rows)}</table>', foot)


# ---------------------------------------------------------------- Policy

POLICY_INTRO = _wrap(
    _intro(
        "Live view of the policy runner: the frames it observes and each action chunk it produces, pushed by "
        "<code>bridge/telemetry_client.py</code>. The console only listens; the policy talks to the bridge "
        "directly, so closing this tab changes nothing about the arm's motion."
    ),
    _intro(
        "A chunk is $H$ actions, one per control step (20 Hz: 50 ms apart; the bridge moves smoothly between them) "
        "from the observation step $t$. The first $d$ went by "
        "while the model was thinking (frozen: the previous chunk played them). The last $s$ are new. In "
        "between, real-time chunking pulls the new chunk towards the old one with guidance weights."
    ),
    _eq(
        r"d = \left\lceil t_{\text{inference}}\, f \right\rceil",
        r"\underbrace{[0,\, d)}_{\text{frozen}} \;\; \underbrace{[d,\, H - s)}_{\text{weighted}} \;\;"
        r" \underbrace{[H - s,\, H)}_{\text{new}}",
        always=True,
    ),
)


def region(i: int, H: int, d: int, s: int) -> str:
    if i < d:
        return "frozen"
    return "new" if i >= H - s else "weighted"


def policy_status_html(snap, now: float, connected: bool) -> str:
    """Status strip of the Policy tab. ``snap`` is a ``telemetry.HubSnapshot``."""
    pills = []
    if not snap.listening:
        pills.append(("fault", "TELEMETRY OFF"))
    elif not snap.cameras and not snap.chunk_count:
        pills.append(("", f"WAITING :{snap.port}"))
    for name, cs in snap.cameras.items():
        age = now - cs.last_recv
        pills.append(("ok", f"{name.upper()} {cs.fps:.0f} FPS") if age < 1.0 else ("warn", f"{name.upper()} STALE"))
    if snap.chunk_count:
        last = snap.chunks[-1]
        pills.append(("accent", f"CHUNK #{last.id}") if now - last.t_recv < 3.0 else ("warn", "NO NEW CHUNKS"))
    if snap.recording:
        pills.append(("fault", "● REC"))
    meta = ""
    if snap.infer_recent:
        meta = f"mean inference {np.mean(snap.infer_recent) * 1e3:.0f} ms"
    if not connected and snap.chunk_count:
        meta = (meta + " · " if meta else "") + "bridge not connected"
    body = "".join(f'<span class="g-pill {cls}">{html.escape(text)}</span>' for cls, text in pills)
    note = ""
    if snap.error:
        note = _wrap(_p(f'<span class="g-fault">{html.escape(snap.error)}</span>'))
    return f'<div class="g-strip">{body}<span class="g-meta">{html.escape(meta)}</span></div>{note}'


FEED_STALE_S = 2.0  # a camera whose newest frame is older than this shows NO FEED


def camera_html(snap, now: float) -> str:
    """The camera box: the newest frame of each live camera, or a NO FEED card of the same size."""
    import base64

    live = {n: f for n, f in sorted(snap.frames.items()) if now - f.t_recv < FEED_STALE_S}
    if not live:
        if not snap.listening:
            why = html.escape(snap.error or "telemetry is off")
        elif snap.frames:
            name, f = max(snap.frames.items(), key=lambda kv: kv[1].t_recv)
            why = f"{html.escape(name)} stopped {now - f.t_recv:.0f} s ago"
        else:
            why = f"nothing has sent frames to :{snap.port}"
        return _wrap(
            '<div class="g-cam"><div class="g-nofeed"><b>NO FEED</b>'
            f"<span>{why}</span></div>"
            f'<div class="cap"><span>phone: <code>bridge/camera_stream.py</code> from Terminal</span><span></span></div></div>'
        )
    parts = []
    for name, f in live.items():
        b64 = base64.b64encode(f.jpeg).decode("ascii")
        age_ms = (now - f.t_capture) * 1e3
        fps = snap.cameras[name].fps if name in snap.cameras else 0.0
        parts.append(
            f'<div class="g-cam"><img src="data:image/jpeg;base64,{b64}"/>'
            f'<div class="cap"><span>{html.escape(name)} · {f.width}×{f.height} · {fps:.0f} fps</span>'
            f"<span>step {f.obs_step} · {age_ms:.0f} ms</span></div></div>"
        )
    return _wrap(*parts)


def chunk_strip_html(c, d: int, current: Optional[int], selected: Optional[int]) -> str:
    """One row of H cells shaded by region, the executing action outlined, the inspected one marked."""
    H, s = c.H, c.s
    cells = []
    for i in range(H):
        reg = region(i, H, d, s)
        style = ""
        if reg == "weighted":
            w = float(c.weights[i]) if c.weights is not None and i < len(c.weights) else 0.5
            style = f' style="background:rgba({theme.HEAT_POS},{0.15 + 0.6 * float(np.clip(w, 0, 1)):.2f})"'
        cls = {"frozen": "fz", "weighted": "wt", "new": "nw"}[reg]
        if i == current:
            cls += " cur"
        if i == selected:
            cls += " sel"
        cells.append(f'<div class="{cls}"{style} title="action {i} · {reg}"></div>')
    axis = (f'<div class="g-chunk-axis"><span>{tex.inline("0")}</span><span>{tex.inline(f"d = {d}")}</span>'
            f'<span>{tex.inline(f"H - s = {H - s}")}</span><span>{tex.inline(f"H = {H}")}</span></div>')
    legend = (
        '<div class="g-legend"><span><i class="fz"></i>frozen</span>'
        f'<span><i class="wt"></i>weighted{"" if c.weights is not None else " (weights not sent)"}</span>'
        '<span><i class="nw"></i>new</span><span><i class="cur"></i>executing</span>'
        '<span><i class="sel"></i>inspected</span></div>'
    )
    return f'<div class="g-chunk">{"".join(cells)}</div>{axis}{legend}'


def chunk_html(c, current: Optional[int], selected: Optional[int], infer_recent: Sequence[float]) -> str:
    """Summary of the newest chunk: the numbers the RTC handover runs on, then the region strip."""
    if c is None:
        return _wrap(_h("Action chunk"), _p('<span class="g-dim">No chunks yet.</span>'))
    d = c.delay
    mean_inf = float(np.mean(infer_recent)) if len(infer_recent) else c.infer_s
    sub = c.submit or {}
    if sub and not sub.get("accepted", True):
        landed = f'<span class="g-fault">rejected: {html.escape(str(sub.get("reason", "?")))}</span>'
    elif sub:
        landed = f"accepted, {tex.inline(f'd = {d}')}"
    else:
        landed = '<span class="g-dim">not reported</span>'
    if current is None:
        executing = '<span class="g-dim">—</span>'
    elif current >= c.H:
        executing = '<span class="g-dim">finished</span>'
    else:
        executing = f"{current} ({region(current, c.H, d, c.s)})"
    rows = [
        ("chunk", f"#{c.id}" + (f" after #{c.prev_id}" if c.prev_id is not None else "") + (f" · {html.escape(c.source)}" if c.source else "")),
        ("obs step $t$", f"{c.obs_step}"),
        (r"$H \cdot s \cdot f$", f"{c.H} · {c.s} · {c.hz:.0f} Hz"),
        ("inference", f"{c.infer_s * 1e3:.0f} ms · mean {mean_inf * 1e3:.0f} ms of {len(infer_recent)}"),
        (r"expected $d = \lceil \bar t_{\text{inference}}\, f \rceil$", f"{int(np.ceil(mean_inf * c.hz))}"),
        ("at the bridge", landed),
        *([("IK", f"{int(np.sum(c.ik_ok))} of {len(c.ik_ok)} reached" if c.ik_ok.all()
            else f'<span class="g-fault">{int(np.sum(~c.ik_ok))} of {len(c.ik_ok)} failed</span>')]
          if c.ik_ok is not None else []),
        *([("raw actions", f"[{c.actions.shape[0]}, {c.actions.shape[1]}] from the policy, decoded to joints")]
          if c.actions is not None else []),
        ("executing", executing),
    ]
    warn = ""
    if d > c.H - c.s:
        warn = _p(f'<span class="g-warn">{tex.inline(f"d = {d}")} is past {tex.inline(f"H - s = {c.H - c.s}")}: '
                  "the arm ran out of the previous chunk before this one landed.</span>")
    return _wrap(_h("Action chunk"), _kv(rows), chunk_strip_html(c, d, current, selected), warn)


def _rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    cos = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def action_html(c, i: int, T_fk: np.ndarray, T_meas: Optional[np.ndarray], is_current: bool) -> str:
    """Action i of chunk c: its pose T_i, its joints q_i = IK(T_i), and how far each is from the other."""
    q = c.joints[i]
    d = c.delay
    head = _p(f"Action <b>{i}</b> of {c.H} · step {c.obs_step + i} · {region(i, c.H, d, c.s)}")
    if c.poses is not None:
        T = c.poses[i]
        pose_title = "$T_i$, the decoded grip-frame target IK was asked for"
    else:
        T = T_fk
        pose_title = r"$T_i = \operatorname{FK}(q_i)$ · this chunk came as joints, no poses sent"
    cols = _jcols(min(len(q), 6)) + ([_lab("grip")] if len(q) > 6 else [])
    vals = np.r_[np.degrees(q[:6]), q[6:] * 100]
    qtab = _matrix(vals[None, :], rows=["q_i"], cols=cols, fmt="{:+.1f}", heat=False)
    rows = []
    if c.ik_ok is not None and i < len(c.ik_ok):
        rows.append(("IK", '<span class="g-ok">reached</span>' if c.ik_ok[i] else '<span class="g-fault">failed</span>'))
    if c.poses is not None:
        rows.append((r"IK residual $\lVert \operatorname{FK}(q_i) - T_i \rVert$",
                     f"{np.linalg.norm(T_fk[:3, 3] - T[:3, 3]) * 1e3:.1f} mm · {_rot_err_deg(T_fk[:3, :3], T[:3, :3]):.2f}°"))
    if T_meas is not None and is_current:
        rows.append(("arm now vs $T_i$",
                     f"{np.linalg.norm(T_meas[:3, 3] - T[:3, 3]) * 1e3:.1f} mm · {_rot_err_deg(T_meas[:3, :3], T[:3, :3]):.2f}°"))
    elif T_meas is not None:
        rows.append(("arm now vs $T_i$", '<span class="g-dim">shown for the executing action</span>'))
    q_title = tex.md(r"$q_i = \operatorname{IK}(T_i)$, as sent to the bridge (°, gripper %)")
    return _wrap(
        _h("Action"), head,
        f'<div class="g-sub">{tex.md(pose_title)}</div>', _pose_rows(T),
        f'<div class="g-sub">{q_title}</div>', qtab,
        _kv(rows) if rows else "",
    )


def recording_html(snap) -> str:
    if not snap.recording:
        return _wrap(_p('<span class="g-dim">Not recording. Record writes frames, chunks and bridge states to '
                        "<code>runs/&lt;date-time&gt;.mcap</code> (opens in Foxglove too).</span>"))
    drops = f' · <span class="g-warn">{snap.record_dropped} dropped</span>' if snap.record_dropped else ""
    return _wrap(_kv([("file", f"<code>{html.escape(snap.recording)}</code>"),
                      ("written", f"{snap.recorded} messages · {snap.record_bytes / 1e6:.1f} MB{drops}")]))


# ---------------------------------------------------------------- Control

# What i2rt runs a YAM v1 with (i2rt/robots/config/yam_v1.yml), used until a bridge reports its own.
YAM_V1_GAINS = {
    "kp": [80.0, 80.0, 80.0, 10.0, 10.0, 10.0],
    "kd": [5.0, 5.0, 5.0, 1.5, 1.5, 1.5],
    "gravity_comp_factor": [1.0, 1.1, 1.1, 1.2, 1.0, 1.0],
}


def _payload_text(model: dict) -> str:
    p = model.get("payload") or {}
    phone = f"phone on, {float(p.get('phone_kg', 0)) * 1e3:.0f} g" if p.get("phone_on") else "phone off"
    obj = f", object {float(p.get('object_kg', 0)) * 1e3:.0f} g" if float(p.get("object_kg", 0) or 0) > 0 else ""
    return f"{html.escape(str(model.get('variant', '?')))} · {phone}{obj}"


def control_html(kp, kd, inertia, needed, applied, applied_live: bool, gains_live: bool, track,
                 i2rt_model: Optional[dict] = None) -> str:
    """How each joint closes its error: gains, damping, the gravity torque left for the PD, and the error it causes.

    All per joint (six arm joints). ``needed``: gravity torque our model says this end effector needs.
    ``applied``: what i2rt feeds forward. ``track``: live target − measured in rad, or None offline.
    ``i2rt_model``: the bridge's gravity model (variant + payload) when it replaced i2rt's, else None.
    """
    kp, kd, inertia = np.asarray(kp, float), np.asarray(kd, float), np.asarray(inertia, float)
    short = np.asarray(needed, float) - np.asarray(applied, float)
    pred = short / kp  # rad, target − arm, the error a PD with no integral term settles at
    zeta = kd / (2.0 * np.sqrt(kp * np.maximum(inertia, 1e-9)))
    gains, damping = tex.inline("k_p / k_d"), tex.inline(r"\zeta")
    head = (f'<tr class="head"><td></td><td>{gains}</td><td>{damping}</td>'
            "<td>needs</td><td>i2rt</td><td>pred °</td><td>track °</td></tr>")
    rows = []
    for i in range(len(kp)):
        z = f'<span class="g-warn">{zeta[i]:.2f}</span>' if zeta[i] < 0.6 else f"{zeta[i]:.2f}"
        p = _num("{:+.1f}", np.degrees(pred[i]))
        p = f'<span class="g-warn">{p}</span>' if abs(np.degrees(pred[i])) > 1.0 else p
        if track is None:
            t = '<span class="g-dim">—</span>'
        else:
            t = _num("{:+.1f}", np.degrees(track[i]))
            t = f'<span class="g-warn">{t}</span>' if abs(np.degrees(track[i])) > 2.0 else t
        rows.append(
            f'<tr><td class="l"><span style="color:{JOINT_HEX[i]}">●</span> J{i + 1}</td>'
            f"<td>{kp[i]:g} / {kd[i]:g}</td><td>{z}</td><td>{_num('{:+.2f}', needed[i])}</td>"
            f"<td>{_num('{:+.2f}', applied[i])}</td><td>{p}</td><td>{t}</td></tr>"
        )
    src = _kv([
        ("gains", "from the bridge" if gains_live else '<span class="g-dim">i2rt yam_v1 defaults (not reported)</span>'),
        ("i2rt column", "live from the bridge" if applied_live
         else '<span class="g-dim">estimated: stock gripper model × factor</span>'),
        ("i2rt model", _payload_text(i2rt_model) if i2rt_model
         else '<span class="g-dim">stock linear_4310 gripper (no UMI parts, no phone)</span>'),
    ])
    model_note = ("The bridge has replaced i2rt's gravity model with ours (bridge/mjcf/), so needs and i2rt should "
                  "agree up to gravity_comp_factor; what is left is mass the models don't know about."
                  if i2rt_model else
                  "i2rt's gravity model is the arm with the stock linear_4310 gripper; the UMI fingers, mount and "
                  "phone are not in it.")
    return _wrap(
        _h("Control"),
        _p('<span class="g-dim">Torques in N·m. needs: gravity torque this end effector needs (our model). '
           "i2rt: the feedforward it adds. pred: error that leaves the PD holding. track: target − arm now.</span>"),
        f'<table class="g-num" style="width:100%">{head}{"".join(rows)}</table>',
        src,
        _note(r"Each motor runs $\tau = k_p (q_{\text{target}} - q) + k_d (v_{\text{target}} - v) + \tau_{\text{gravity}}$. "
              "With no integral term the PD only makes torque by being off target, so any gravity torque i2rt "
              r"misses becomes a steady error of $(\tau_{\text{needs}} - \tau_{\text{i2rt}}) / k_p$. " + model_note),
        _eq(r"\text{pred} = \frac{\tau_{\text{needs}} - \tau_{\text{i2rt}}}{k_p}",
            r"\zeta = \frac{k_d}{2\sqrt{k_p I}}, \qquad I = M(q)_{ii} \;\text{ with this end effector (no rotor inertia)}"),
        _note(r"$\zeta$ below about 0.6 (amber) means the joint overshoots and rings after a move: 0.4 is about 25 % "
              "overshoot. The shoulder and elbow sit there with the phone on."),
    )
