"""Layout preview of milestones M4–M7, driven by a made-up policy, so the finished console can be seen early.

    .venv-i2rt/bin/python -m yam_console.preview_suite --end-effector umi_phone_plate_20deg

then open http://localhost:8091. Everything the explorer does still works; this adds four tabs to the left panel
and the chunk traces in 3D. Every number in those tabs is invented and each tab says so. Nothing here talks to the
arm: the fake chunks are decoded and drawn, never submitted.

What each piece previews:
  M4 Trace   a UMI chunk decoded the real way: H relative grip poses composed with FK of the arm at the observation
             step, then IK per step seeded with the previous answer. 3D shows the requested poses (accent, split
             frozen / weighted / new), FK of the IK answers (green), IK failures (red), frames at d, H − s and H,
             and the last three chunks as a grey fan.
  M5 RTC     the timeline strip: previous chunk A(t − s) over the new chunk A(t), cells shaded by the guidance
             weight W(i), markers for obs, lands (t + d), s and H, a live cursor and dry ticks.
  M6 CAN     per-motor command / feedback / rates / gaps, as the VM's CAN listener will report them.
  M7 Replay  a recording picker and one scrubber that drives the cursor, the traces and the timeline together.

The fake policy is a slow figure-eight in the gripper frame. Every 4th chunk's tail is pushed out of reach so the
IK failure markers have something to show, and every 9th chunk lands late (d > H − s) to light the RTC warning.
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Dict, List, Optional

import numpy as np

from yam_console import kinematics_core as kc
from yam_console import panels, tex, theme, umi_model
from yam_console.explorer import DEFAULT_BRIDGE, Explorer

HZ = 50  # control steps per second (the bridge's clock)
H = 50  # actions per chunk
S = 25  # execution horizon: steps played before the next observation
JUMP_RAD = 0.3  # the bridge's max_jump: a joint step this large would be rejected
FAN = 3  # previous chunks kept as a grey fan

ACCENT = theme.rgb(theme.ACCENT)
OK = theme.rgb(theme.OK)
FAULT = theme.rgb(theme.FAULT)
WARN = theme.rgb(theme.WARN)

MOTORS = ["J1 base", "J2 shoulder", "J3 elbow", "J4 wrist pitch", "J5 wrist yaw", "J6 wrist roll", "Gripper"]
RUNS = ["2026-11-14_15-20 pick cup (mock)", "2026-11-14_14-02 sine sweep (mock)", "2026-11-13_18-41 teleop (mock)"]


def weight(i: int, d: int, s: int = S, h: int = H) -> float:
    """RTC guidance weight W(i): 1 while frozen, exponential fall-off, 0 for the last s actions."""
    if i < d:
        return 1.0
    if i >= h - s:
        return 0.0
    c = (h - s - i) / (h - s - d + 1)
    return c * (math.exp(c) - 1) / (math.e - 1)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def fake_relative_chunk(j: int) -> np.ndarray:
    """(H, 4, 4) grip poses relative to the pose at chunk j's observation step: a slow figure-eight."""
    rel = np.repeat(np.eye(4)[None], H, axis=0)
    for i in range(H):
        t = (j * S + i) / HZ
        t0 = j * S / HZ
        # Offsets relative to where the gripper was at the observation, so step 0 is ~identity.
        p = lambda tt: np.array([0.05 * math.sin(0.9 * tt), 0.03 * math.sin(1.8 * tt), 0.02 * math.cos(0.9 * tt)])
        rel[i, :3, 3] = p(t) - p(t0)
        rel[i, :3, :3] = _rot_z(0.25 * (math.sin(0.9 * t) - math.sin(0.9 * t0)))
        # A real policy's chunks disagree more the further ahead they look; RTC keeps the frozen part equal.
        wobble = np.random.default_rng(j).normal(0, 1, 3)
        rel[i, :3, 3] += 0.006 * max(0.0, (i - delay_of(j)) / H) ** 2 * wobble
        if j % 4 == 3 and i >= H - 6:
            rel[i, :3, 3] += np.array([0.0, 0.0, 0.6]) * (i - (H - 7)) / 6  # out of reach on purpose
    return rel


def fake_relative_chunk_offset(step: int) -> np.ndarray:
    """Where the figure-eight has moved the gripper by ``step`` (world frame, preview only)."""
    t = step / HZ
    return np.array([0.05 * math.sin(0.9 * t), 0.03 * math.sin(1.8 * t), 0.02 * math.cos(0.9 * t) - 0.02])


def delay_of(j: int) -> int:
    """Steps between chunk j's observation and its arrival at the bridge."""
    return S + 1 if j % 9 == 8 else 10 + (j * 7) % 5


class Chunk:
    """One decoded chunk: requested poses, IK answers and what went wrong."""

    def __init__(self, j: int, arm: kc.Arm, q_obs: np.ndarray) -> None:
        self.j, self.t, self.d = j, j * S, delay_of(j)
        self.infer_ms = self.d * 1000 / HZ - 7.0
        # The arm does not really move in the preview, so stand in for "the gripper pose at step t" with where
        # the figure-eight had taken it by then. A live run uses FK of the measured joints at step t.
        T0 = kc.fk(arm, q_obs)
        T0[:3, 3] += fake_relative_chunk_offset(self.t)
        self.T = np.einsum("ab,ibc->iac", T0, fake_relative_chunk(j))  # absolute grip poses
        self.q = np.zeros((H, arm.n))
        self.ok = np.zeros(H, bool)
        self.limit = np.zeros(H, bool)
        seed = q_obs.copy()
        t0 = time.perf_counter()
        for i in range(H):
            tr = kc.solve_ik_trace(arm, self.T[i], seed, max_iters=60)
            self.q[i] = tr.steps[-1].q
            self.ok[i] = tr.converged
            self.limit[i] = bool(np.any(tr.steps[-1].at_limit))
            seed = self.q[i]
        self.decode_ms = (time.perf_counter() - t0) * 1e3
        self.jump = np.r_[False, np.abs(np.diff(self.q, axis=0)).max(axis=1) > JUMP_RAD]
        self.achieved = np.array([kc.fk(arm, q)[:3, 3] for q in self.q])
        arm.set_q(q_obs)  # leave the model where the explorer had it

    @property
    def requested(self) -> np.ndarray:
        return self.T[:, :3, 3]


class PreviewSuite(Explorer):
    # ------------------------------------------------------------------ build

    def _build_arm_panel(self) -> None:
        # Borrow the left panel the explorer creates, then add the preview tabs after its own.
        g = self.server.gui
        original, box = g.add_panel, {}

        def capture(*args, **kwargs):
            box["panel"] = original(*args, **kwargs)
            return box["panel"]

        g.add_panel = capture
        try:
            super()._build_arm_panel()
        finally:
            g.add_panel = original
        self._pv_init()
        self._pv_build_tabs(box["panel"])

    def _pv_init(self) -> None:
        self._pv_t0 = time.monotonic()
        self._pv_k = 0.0  # virtual control step
        self._pv_paused = False
        self._pv_cache: Dict[int, Chunk] = {}
        self._pv_drawn: tuple = ()
        self._pv_setting = False
        self._pv_frame = 0

    def _pv_build_tabs(self, panel) -> None:
        g = self.server.gui
        with panel.add_tab("Trace"):
            self.h_pv_trace = g.add_html("")
            self.g_pv_req = g.add_checkbox("Requested poses", True)
            self.g_pv_ik = g.add_checkbox("FK of IK answers", True)
            self.g_pv_fan = g.add_checkbox("Previous chunks", True)
            self.g_pv_marks = g.add_checkbox("Frames at d, H − s, H", True)
            self.g_pv_freeze = g.add_checkbox("Freeze on this chunk", False)
        with panel.add_tab("RTC"):
            self.h_pv_rtc = g.add_html("")
        with panel.add_tab("CAN"):
            self.h_pv_can = g.add_html("")
        with panel.add_tab("Replay"):
            self.h_pv_rec = g.add_html("")
            self.g_pv_run = g.add_dropdown("Recording", ["Live (no file)"] + RUNS)
            self.g_pv_scrub = g.add_slider("Time s", 0.0, 300.0, 0.02, 0.0, hint="Drives the 3D view, traces and timeline")
            self.g_pv_play = g.add_button_group("Playback", ["◀ 1 chunk", "Pause", "Play", "1 chunk ▶"])
            self.g_pv_speed = g.add_dropdown("Speed", ["0.25×", "0.5×", "1×", "2×"], initial_value="1×")
            self.h_pv_rec2 = g.add_html("")
        self.g_pv_scrub.on_update(self._pv_on_scrub)
        self.g_pv_play.on_click(lambda e: self.events.put("pv:" + e.target.value))

    # ------------------------------------------------------------------ events

    def _pv_on_scrub(self, _) -> None:
        if self._pv_setting:
            return
        self._pv_paused = True
        self._pv_k = float(self.g_pv_scrub.value) * HZ

    def _handle_event(self, name: str) -> None:
        if not name.startswith("pv:"):
            return super()._handle_event(name)
        what = name[3:]
        if what == "Pause":
            self._pv_paused = True
        elif what == "Play":
            self._pv_paused = False
        elif what.startswith("◀"):
            self._pv_paused, self._pv_k = True, max(0.0, self._pv_k - S)
        elif what.endswith("▶"):
            self._pv_paused, self._pv_k = True, self._pv_k + S

    # ------------------------------------------------------------------ model

    def _pv_chunk(self, j: int) -> Optional[Chunk]:
        if j < 0:
            return None
        if j not in self._pv_cache:
            measured = self._measured()
            q_obs = measured[: self.arm.n] if measured is not None else self.q
            self._pv_cache[j] = Chunk(j, self.arm, np.asarray(q_obs, float))
            for old in [k for k in self._pv_cache if k < j - FAN - 2]:
                del self._pv_cache[old]
        return self._pv_cache[j]

    def _pv_current(self, k: float) -> int:
        """Index of the chunk the bridge is playing at step k (the newest one that has landed)."""
        j = int(k // S)
        while j > 0 and j * S + delay_of(j) > k:
            j -= 1
        return j

    # ------------------------------------------------------------------ tick

    def _tick(self) -> None:
        super()._tick()
        now = time.monotonic()
        dt = now - getattr(self, "_pv_last", now)
        self._pv_last = now
        speed = float(self.g_pv_speed.value.rstrip("×"))
        if not self._pv_paused:
            self._pv_k += dt * HZ * speed
        self._pv_frame += 1
        if self._pv_frame % 3:  # 10 Hz is plenty for a preview
            return
        k = self._pv_k
        j = self._pv_current(k)
        if self.g_pv_freeze.value:
            j = getattr(self, "_pv_frozen", j)
        self._pv_frozen = j
        cur = self._pv_chunk(j)
        self._pv_draw_scene(cur, k)
        self._set_html(self.h_pv_trace, "pv_trace", self._pv_trace_html(cur, k))
        self._set_html(self.h_pv_rtc, "pv_rtc", self._pv_rtc_html(cur, self._pv_chunk(j - 1), k))
        self._set_html(self.h_pv_can, "pv_can", self._pv_can_html(k))
        self._set_html(self.h_pv_rec, "pv_rec", self._pv_rec_html(k))
        if not self._pv_paused:
            self._pv_setting = True
            self.g_pv_scrub.value = min(300.0, round(k / HZ, 2))
            self._pv_setting = False

    # ------------------------------------------------------------------ 3D

    def _pv_draw_scene(self, cur: Chunk, k: float) -> None:
        sc = self.server.scene
        played = int(np.clip(k - cur.t, 0, H))  # actions of this chunk already executed
        key = (cur.j, played, self.g_pv_req.value, self.g_pv_ik.value, self.g_pv_fan.value, self.g_pv_marks.value)
        if key == self._pv_drawn:
            return
        self._pv_drawn = key
        grey = np.array(theme.ROBOT_ACCENT_RGB["dark" if self._dark else "light"], float)

        def segments(points):
            return np.stack([points[:-1], points[1:]], axis=1)

        # Requested poses: accent, fading with the RTC weight; the last s dashed; executed steps grey.
        req = cur.requested
        cols, keep = [], []
        for i in range(H - 1):
            w = weight(i, cur.d)
            c = np.array(ACCENT, float) * (0.35 + 0.65 * w) + grey * (0.65 - 0.65 * w)
            if i < played:
                c = grey
            cols.append(np.repeat(c[None], 2, axis=0))
            keep.append(not (i >= H - S and i % 2))  # dashes for the new region
        seg, col = segments(req)[keep], np.array(cols)[keep].astype(np.uint8)
        sc.add_line_segments("/preview/requested", seg, col, thickness=0.004, visible=bool(self.g_pv_req.value))

        ach = cur.achieved
        sc.add_line_segments("/preview/ik", segments(ach), np.array(OK, np.uint8), thickness=0.002,
                             visible=bool(self.g_pv_ik.value))
        bad = ~cur.ok | cur.jump
        pts = req[bad] if bad.any() else np.zeros((1, 3))
        sc.add_point_cloud("/preview/ik_fail", pts, np.array(FAULT, np.uint8), point_size=0.012,
                           point_shape="circle", visible=bool(self.g_pv_ik.value and bad.any()))

        for n in range(1, FAN + 1):
            old = self._pv_cache.get(cur.j - n)
            name = f"/preview/fan{n}"
            if old is None:
                continue
            shade = (grey * (1.0 - 0.2 * n)).astype(np.uint8)
            sc.add_line_segments(name, segments(old.requested), shade, thickness=0.0015,
                                 visible=bool(self.g_pv_fan.value))

        for label, i in (("d", cur.d), ("H − s", H - S), ("H", H - 1)):
            i = min(i, H - 1)
            T = cur.T[i]
            vis = bool(self.g_pv_marks.value)
            sc.add_frame(f"/preview/mark_{label}", axes_length=0.03, axes_radius=0.002, origin_radius=0.005,
                         wxyz=kc.R_to_quat(T[:3, :3]), position=T[:3, 3], visible=vis)
            sc.add_label(f"/preview/mark_{label}/label", label, position=(0.0, 0.0, 0.02), visible=vis)

    # ------------------------------------------------------------------ panels

    @staticmethod
    def _badge(milestone: str, note: str) -> str:
        return (f'<div class="g-strip"><span class="g-pill warn">PREVIEW {milestone}</span>'
                f'<span class="g-meta">{note}</span></div>')

    def _pv_trace_html(self, cur: Chunk, k: float) -> str:
        prev = self._pv_cache.get(cur.j - 1)
        drift = "—"
        handover = "—"
        if prev is not None:
            # The new chunk's first d steps against the old chunk's same steps (zero when inpainting works).
            overlap = [(i, i + S) for i in range(cur.d) if i + S < H]
            if overlap:
                drift = f"{max(np.linalg.norm(cur.requested[a] - prev.requested[b]) for a, b in overlap) * 1e3:.1f} mm"
            b = cur.d + S
            if b < H:
                handover = f"{np.abs(cur.q[cur.d] - prev.q[b]).max():.3f} rad"
        cells = []
        for i in range(H):
            if not cur.ok[i]:
                bg = "var(--g-fault)"
            elif cur.jump[i]:
                bg = "var(--g-fault)"
            elif cur.limit[i]:
                bg = "var(--g-warn)"
            else:
                bg = f"rgba(76,195,138,{0.35 + 0.5 * weight(i, cur.d):.2f})"
            mark = " cur" if int(k - cur.t) == i else ""
            cells.append(f'<div class="{mark.strip()}" style="background:{bg}"></div>')
        nok = int(cur.ok.sum())
        ik_line = (panels._status("ok", f"{nok}/{H} converged") if nok == H
                   else panels._status("fault", f"{H - nok} of {H} unreachable"))
        return panels._wrap(
            self._badge("M4", "made-up chunks, nothing is sent"),
            panels._h(f"Chunk #{cur.j}"),
            panels._kv([
                ("observation step t", f"{cur.t}"),
                ("inference", f"{cur.infer_ms:.0f} ms"),
                ("landed after d", f"{cur.d} steps"),
                ("decode (FK + {0} IK)".format(H), f"{cur.decode_ms:.1f} ms"),
                ("IK", ik_line),
                ("joint jumps > 0.3 rad", panels._status("fault", str(int(cur.jump.sum()))) if cur.jump.any() else "0"),
                ("steps at a joint limit", str(int(cur.limit.sum()))),
                ("first d vs previous chunk", drift),
                ("handover discontinuity", handover),
            ]),
            panels._h("IK per action"),
            '<div class="g-chunk">' + "".join(cells) + "</div>",
            '<div class="g-chunk-axis"><span>0</span><span>d</span><span>H − s</span><span>H</span></div>',
            '<div class="g-legend"><span><i style="background:rgba(76,195,138,.8)"></i>solved</span>'
            '<span><i style="background:var(--g-warn)"></i>at a limit</span>'
            '<span><i style="background:var(--g-fault)"></i>unreachable or jump</span></div>',
            panels._p('<span class="g-dim">3D: accent = requested poses (dashed = new), green = FK of the IK '
                      'answers, red = failures, grey fan = previous chunks.</span>'),
        )

    def _pv_rtc_html(self, cur: Chunk, prev: Optional[Chunk], k: float) -> str:
        W, cell, x0 = 340, 6.0, 10.0
        span = H + S  # steps shown: from the previous observation to the end of the new chunk
        start = cur.t - S
        x = lambda step: x0 + (step - start) * (W - 2 * x0) / span  # noqa: E731
        cw = (W - 2 * x0) / span - 0.6
        rows = []

        def row(chunk: Optional[Chunk], y: float, label: str, live_from: int) -> None:
            rows.append(f'<text x="{x0}" y="{y - 4}" class="lab">{label}</text>')
            if chunk is None:
                return
            for i in range(H):
                step = chunk.t + i
                if step < start or step >= start + span:
                    continue
                w = weight(i, chunk.d)
                if step < k:
                    fill, op = "var(--g-t3)", 0.35
                elif chunk is cur:
                    fill, op = "var(--g-accent)", 0.15 + 0.85 * w
                else:
                    fill, op = "var(--g-t2)", 0.5 if step < live_from else 0.15
                stroke = ' stroke="var(--g-accent)" stroke-width="0.8"' if chunk is cur and i >= H - S else ""
                rows.append(f'<rect x="{x(step):.1f}" y="{y}" width="{cw:.1f}" height="14" rx="1" '
                            f'fill="{fill}" fill-opacity="{op:.2f}"{stroke}/>')

        lands = cur.t + cur.d
        row(prev, 26, "A(t − s)  previous chunk", lands)
        row(cur, 60, "A(t)  new chunk, shaded by W(i)", lands)
        marks = [("obs t · inference starts", cur.t, "var(--g-t1)"), ("lands t + d", lands, "var(--g-accent)"),
                 ("t + s · next obs", cur.t + S, "var(--g-t2)"), ("t + H", cur.t + H, "var(--g-t2)")]
        lines = []
        for n, (label, step, col) in enumerate(marks):
            xx = x(step)
            lines.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="18" y2="84" stroke="{col}" stroke-width="1"/>')
            lines.append(f'<text x="{xx + 2:.1f}" y="{96 + 11 * (n % 2)}" class="mk" fill="{col}">{label}</text>')
        # Dry ticks: steps after the previous chunk ran out and before this one landed.
        dry = []
        if prev is not None:
            for step in range(prev.t + H, lands):
                dry.append(f'<rect x="{x(step):.1f}" y="80" width="{cw:.1f}" height="4" fill="var(--g-fault)"/>')
        cursor = ""
        if start <= k < start + span:
            cursor = f'<line x1="{x(k):.1f}" x2="{x(k):.1f}" y1="14" y2="86" stroke="var(--g-warn)" stroke-width="2"/>'
        svg = (f'<svg viewBox="0 0 {W} 116" width="100%" style="font-family:{theme.FONT_NUM}">'
               '<style>.lab{font-size:9.5px;fill:var(--g-t2)} .mk{font-size:8.5px}</style>'
               + "".join(rows) + "".join(dry) + "".join(lines) + cursor + "</svg>")
        warns = []
        if cur.d > H - S:
            warns.append(panels._status("warn", tex.md(f"$d = {cur.d} > H - s = {H - S}$: no guidance left for this chunk")))
        if dry:
            warns.append(panels._status("fault", f"{len(dry)} dry tick(s): the arm held its last target"))
        legend = ('<div class="g-legend"><span><i style="background:var(--g-accent)"></i>W = 1 frozen</span>'
                  '<span><i style="background:rgba(138,164,255,.35)"></i>W falling</span>'
                  '<span><i class="nw"></i>new (W = 0)</span><span><i style="background:var(--g-t3)"></i>played</span>'
                  '<span><i style="background:var(--g-warn)"></i>cursor</span></div>')
        return panels._wrap(
            self._badge("M5", f"step {int(k)}"),
            panels._kv([("$H$", str(H)), ("$s$ (execution horizon)", str(S)), ("$d$ (this chunk)", str(cur.d)),
                        (r"$\Delta t$", f"{1000 // HZ} ms")]),
            svg, legend,
            *(panels._p(w_) for w_ in warns),
            panels._p('<span class="g-dim">Final version runs as a strip along the bottom of the 3D view.</span>'),
        )

    def _pv_can_html(self, k: float) -> str:
        t = k / HZ
        rng = np.random.default_rng(int(k) // 5)
        q = self.q if len(self.q) else np.zeros(6)
        rows = []
        for m, name in enumerate(MOTORS):
            cmd = float(np.degrees(q[m])) if m < len(q) else 42.0
            fb = cmd + rng.normal(0, 0.15)
            vel = rng.normal(0, 0.02)
            tau = [0.1, 4.2, 2.6, 0.9, 0.2, 0.05, 0.3][m] + rng.normal(0, 0.05)
            temp = [34, 41, 39, 36, 33, 32, 35][m] + 0.002 * t
            gap = rng.uniform(19, 22)
            bad = m == 4 and int(t) % 20 >= 17  # J5 drops out for a few seconds every 20 s
            rate = "0" if bad else f"{1000 / gap:.0f}"
            gap_txt = panels._status("fault", f"{(t % 20 - 17) * 1000:.0f}") if bad else f"{gap:.0f}"
            rows.append(f'<tr><td class="l">0x{m + 1:02X} {name}</td><td>{cmd:+.1f}</td><td>{fb:+.1f}</td>'
                        f'<td>{vel:+.2f}</td><td>{tau:.2f}</td><td>{temp:.0f}</td><td>{rate}</td><td>{gap_txt}</td></tr>')
        head = ('<tr class="head"><td></td><td>cmd °</td><td>fb °</td><td>rad/s</td><td>N·m</td><td>°C</td>'
                '<td>Hz</td><td>gap ms</td></tr>')
        load = 38 + 3 * math.sin(t)
        strip = (f'<div class="g-strip"><span class="g-pill warn">PREVIEW M6</span><span class="g-pill">can0 · 1 Mbit/s</span>'
                 f'<span class="g-pill">{load:.0f}% bus</span><span class="g-pill">{2450 + int(20 * math.sin(3 * t))} frames/s</span>'
                 f'<span class="g-meta">0 error frames</span></div>')
        return panels._wrap(
            strip,
            f'<div style="overflow-x:auto"><table class="g-num" style="width:100%">{head}{"".join(rows)}</table></div>',
            panels._p('<span class="g-dim">Final version: a listener on can* in the VM decodes every command and '
                      'feedback frame. A motor that stops answering shows its gap within 1 s.</span>'),
        )

    def _pv_rec_html(self, k: float) -> str:
        live = self.g_pv_run.value.startswith("Live")
        pills = ['<span class="g-pill warn">PREVIEW M7</span>',
                 '<span class="g-pill">LIVE</span>' if live else '<span class="g-pill accent">REPLAY</span>',
                 '<span class="g-pill">PAUSED</span>' if self._pv_paused else '<span class="g-pill ok">PLAYING</span>']
        self._set_html(self.h_pv_rec2, "pv_rec2", panels._wrap(panels._kv([
            ("control step", str(int(k))), ("chunk", f"#{self._pv_current(k)}"),
            ("file", "—" if live else self.g_pv_run.value.split(" ")[0] + ".mcap"),
            ("streams", "joints · chunks · frames · CAN"),
        ]), panels._p('<span class="g-dim">Drag the scrubber: the cursor, the 3D traces and the RTC strip all '
                      'follow. Play resumes.</span>')))
        return f'<div class="g-strip">{"".join(pills)}<span class="g-meta">{k / HZ:.1f} s</span></div>'


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--end-effector", default="umi_phone_plate_20deg", choices=list(umi_model.VARIANTS))
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--light", action="store_true")
    p.add_argument("--bridge", default=DEFAULT_BRIDGE)
    args = p.parse_args(argv)
    suite = None
    try:
        suite = PreviewSuite(end_effector=args.end_effector, port=args.port, dark=not args.light, bridge=args.bridge)
        suite.run()
    except KeyboardInterrupt:
        pass
    finally:
        if suite is not None:
            suite.link.disconnect()


if __name__ == "__main__":
    main()
