"""Graphite: the console's one design language.

Dark-first instrument panel. Neutral greys for structure, one accent for "what you are aiming at",
three status colours that only ever mean state, monospace tabular numbers. If a colour is on screen,
it means something.

viser 1.1.1 exposes only ``brand_color`` and dark mode, so the rest is one stylesheet injected through
an HTML element (``stylesheet()``). It overrides Mantine's CSS variables first, which survive most
viser upgrades, and a few Mantine class names after that. Without it the console still works, it
just looks like stock viser.
"""

from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------ tokens

BG_CANVAS = "#0E0F11"
BG_PANEL = "#15171A"
BG_FIELD = "#1D2024"
BG_HOVER = "#24282D"
LINE = "#2A2E34"
TEXT_1 = "#E6E8EB"
TEXT_2 = "#A3AAB4"
TEXT_3 = "#6E7681"

ACCENT = "#8AA4FF"
OK = "#4CC38A"
WARN = "#E8B34B"
FAULT = "#F0565E"

# Joint identity only: axes, Jacobian arrows, joint rows. Six desaturated hues, J1 to J6.
JOINT_HEX = ["#D9776A", "#D6A25E", "#9CBF6E", "#5FB3A9", "#6E95D9", "#A585D0"]

# Heat maps (signed matrices): accent for +, a muted copper for −.
HEAT_POS = "138,164,255"
HEAT_NEG = "201,139,91"


def rgb(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


JOINT_RGB = [rgb(h) for h in JOINT_HEX]

# 3D scene. The robot is one quiet material; only what you act on takes colour.
ROBOT_RGB = {"dark": (62, 66, 73), "light": (120, 126, 136)}
ROBOT_ACCENT_RGB = {"dark": (84, 89, 98), "light": (150, 155, 164)}  # alternate links, a step lighter
GHOST_RGB = rgb(ACCENT)
GHOST_OPACITY = 0.35
IK_PATH_RGB = rgb(ACCENT)
GRID = {"dark": ((36, 39, 44), (58, 62, 70)), "light": ((214, 217, 222), (178, 183, 190))}  # cell, section
CANVAS = {"dark": rgb(BG_CANVAS), "light": (244, 245, 247)}

FONT_UI = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif"
FONT_NUM = "'JetBrains Mono', 'SF Mono', ui-monospace, Menlo, monospace"


def canvas_image(dark: bool) -> np.ndarray:
    """A 1×1 image in the canvas colour, for ``scene.set_background_image``."""
    return np.array([[CANVAS["dark" if dark else "light"]]], dtype=np.uint8)


# -------------------------------------------------------------- stylesheet

_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --g-accent: %(ACCENT)s; --g-ok: %(OK)s; --g-warn: %(WARN)s; --g-fault: %(FAULT)s;
  --mantine-font-family: %(FONT_UI)s;
  --mantine-font-family-headings: %(FONT_UI)s;
  --mantine-font-family-monospace: %(FONT_NUM)s;
}
:root[data-mantine-color-scheme="dark"] {
  --g-canvas: %(BG_CANVAS)s; --g-panel: %(BG_PANEL)s; --g-field: %(BG_FIELD)s; --g-hover: %(BG_HOVER)s;
  --g-line: %(LINE)s; --g-t1: %(TEXT_1)s; --g-t2: %(TEXT_2)s; --g-t3: %(TEXT_3)s;
  --mantine-color-body: var(--g-panel);
  --mantine-color-text: var(--g-t1);
  --mantine-color-dimmed: var(--g-t2);
  --mantine-color-placeholder: var(--g-t3);
  --mantine-color-default: var(--g-field);
  --mantine-color-default-hover: var(--g-hover);
  --mantine-color-default-color: var(--g-t1);
  --mantine-color-default-border: var(--g-line);
  --mantine-color-dark-0: %(TEXT_1)s; --mantine-color-dark-1: #C4C9D0; --mantine-color-dark-2: %(TEXT_2)s;
  --mantine-color-dark-3: %(TEXT_3)s; --mantine-color-dark-4: %(LINE)s; --mantine-color-dark-5: %(BG_HOVER)s;
  --mantine-color-dark-6: %(BG_FIELD)s; --mantine-color-dark-7: %(BG_PANEL)s; --mantine-color-dark-8: #111316;
  --mantine-color-dark-9: %(BG_CANVAS)s;
}
:root[data-mantine-color-scheme="light"] {
  --g-canvas: #F4F5F7; --g-panel: #FBFBFC; --g-field: #F0F1F3; --g-hover: #E7E9EC;
  --g-line: #DDE0E4; --g-t1: #16181B; --g-t2: #5A616B; --g-t3: #8A919B;
  --mantine-color-body: var(--g-panel);
  --mantine-color-dimmed: var(--g-t2);
  --mantine-color-default-border: var(--g-line);
}

body, .mantine-Text-root, .mantine-InputWrapper-label { font-family: %(FONT_UI)s; }
.mantine-Paper-root { background: var(--g-panel); }

/* Labels beside controls: quiet, no negative tracking. */
.mantine-Text-root label, .mantine-Text-root { letter-spacing: 0 !important; }

/* Inputs: flat fields, 1 px line, numbers in mono. */
.mantine-Input-input, .mantine-Select-input, .mantine-NumberInput-input, .mantine-TextInput-input {
  background: var(--g-field) !important; border: 1px solid var(--g-line) !important; border-radius: 6px !important;
}
.mantine-NumberInput-input { font-family: %(FONT_NUM)s !important; font-variant-numeric: tabular-nums; font-size: 11.5px !important; }
.mantine-Select-dropdown { background: var(--g-panel) !important; border: 1px solid var(--g-line) !important; }

/* Buttons: quiet grey by default. color="indigo" = the panel's one primary action,
   color="red" = Stop, color="green" = Arm. */
.mantine-Button-root {
  --button-bg: var(--g-field) !important; --button-hover: var(--g-hover) !important;
  --button-color: var(--g-t1) !important; --button-bd: 1px solid var(--g-line) !important;
  border-radius: 6px !important; font-weight: 500 !important; letter-spacing: 0 !important;
}
.mantine-Button-root[style*="indigo"] {
  --button-bg: var(--g-accent) !important; --button-hover: #A3B7FF !important;
  --button-color: #0E0F11 !important; --button-bd: 1px solid transparent !important; font-weight: 600 !important;
}
.mantine-Button-root[style*="red"] {
  --button-bg: var(--g-fault) !important; --button-hover: #F57379 !important;
  --button-color: #fff !important; --button-bd: 1px solid transparent !important; font-weight: 600 !important;
}
.mantine-Button-root[style*="green"] {
  --button-bg: transparent !important; --button-hover: rgba(76,195,138,0.12) !important;
  --button-color: var(--g-ok) !important; --button-bd: 1px solid var(--g-ok) !important; font-weight: 600 !important;
}
.mantine-Button-root:disabled, .mantine-Button-root[data-disabled] {
  --button-bg: transparent !important; --button-color: var(--g-t3) !important; opacity: 0.6;
}

/* Sliders: thin track, small thumb, no min/max captions under every slider. */
.mantine-Slider-track { height: 3px !important; }
.mantine-Slider-track::before { background: var(--g-line) !important; }
.mantine-Slider-bar { background: var(--g-accent) !important; }
.mantine-Slider-thumb { width: 11px !important; height: 11px !important; border: 2px solid var(--g-accent) !important; background: var(--g-panel) !important; }
.mantine-Slider-markLabel, .mantine-Slider-mark { display: none !important; }

/* Checkboxes and switches take the accent. */
.mantine-Checkbox-input:checked { background: var(--g-accent) !important; border-color: var(--g-accent) !important; }
.mantine-Checkbox-input { border-radius: 4px !important; background: var(--g-field) !important; border: 1px solid var(--g-t3) !important; }

/* Tabs: text only, accent underline on the active one. */
[role="tablist"] { border-bottom: 1px solid var(--g-line); }
[role="tab"] { font-size: 12px !important; font-weight: 500 !important; color: var(--g-t2) !important; letter-spacing: 0.01em; }
[role="tab"][aria-selected="true"], [role="tab"][data-active] { color: var(--g-t1) !important; }

/* ---- panel HTML (yam_console/panels.py) ---- */
.g-wrap { padding: 0 12px 10px; font-size: 12px; line-height: 1.5; color: var(--g-t1); }
.g-h { font-size: 10.5px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--g-t3); margin: 14px 0 6px; }
.g-h:first-child { margin-top: 4px; }
.g-p { margin: 4px 0; color: var(--g-t2); }
.g-note { margin: 4px 0; color: var(--g-t2); font-size: 11.5px; }
.g-eq { background: var(--g-field); border: 1px solid var(--g-line); border-radius: 6px; padding: 4px 10px; margin: 6px 0;
        font-family: %(FONT_UI)s; font-size: 12px; color: var(--g-t1); overflow-x: auto; overflow-y: hidden; white-space: nowrap; }

/* LaTeX (yam_console/tex.py). Before KaTeX typesets it, or if it never loads, the source shows in mono. */
.g-tex:not([data-done]) { font-family: %(FONT_NUM)s; font-size: 10.5px; color: var(--g-t2); }
.g-tex.d { display: block; }
.g-wrap .katex { font-size: 1.12em; }
.g-h .katex { text-transform: none; letter-spacing: 0; font-size: 1.25em; }  /* q must not become Q */
.g-tex .katex-display { margin: 3px 0; }
.g-tex .katex-display > .katex { text-align: left; }
.g-mat { overflow-x: auto; overflow-y: hidden; margin: 4px 0; padding: 2px 0; }
.g-mat .katex { font-size: 1em; }
.g-chunk-axis .katex, .g-num tr.head .katex { font-size: 1em; }
.g-num, .g-num td { font-family: %(FONT_NUM)s; font-size: 11px; font-variant-numeric: tabular-nums; }
.g-num { border-collapse: collapse; margin: 4px 0; }
.g-num td { padding: 2px 6px; text-align: right; white-space: nowrap; }
.g-num td.l { text-align: left; color: var(--g-t2); font-family: %(FONT_UI)s; font-size: 11.5px; padding-left: 0; }
.g-num tr.head td { color: var(--g-t3); font-family: %(FONT_UI)s; font-size: 10.5px; letter-spacing: 0.04em; }
.g-num tr.total td { border-top: 1px solid var(--g-line); color: var(--g-t1); font-weight: 600; }
.g-kv { display: grid; grid-template-columns: auto 1fr; gap: 3px 12px; margin: 4px 0; }
.g-kv .k { color: var(--g-t2); }
.g-kv .v { font-family: %(FONT_NUM)s; font-size: 11.5px; font-variant-numeric: tabular-nums; text-align: right; }
.g-pre { font-family: %(FONT_NUM)s; font-size: 10.5px; background: var(--g-field); border: 1px solid var(--g-line);
         border-radius: 6px; padding: 8px 10px; overflow-x: auto; white-space: pre; margin: 4px 0; color: var(--g-t1); }
.g-pre.wrap { white-space: pre-wrap; word-break: break-all; }
.g-steps { margin: 4px 0 6px; }
.g-step { display: grid; grid-template-columns: 16px 1fr auto; gap: 6px; align-items: baseline; padding: 1px 0;
          color: var(--g-t3); }
.g-step .m { font-family: %(FONT_NUM)s; font-size: 11px; text-align: center; }
.g-step .t { font-family: %(FONT_NUM)s; font-size: 10.5px; font-variant-numeric: tabular-nums; }
.g-step.done { color: var(--g-t2); }
.g-step.done .m { color: var(--g-ok); }
.g-step.cur { color: var(--g-t1); font-weight: 600; }
.g-step.cur .m { color: var(--g-warn); }
.g-step.fail { color: var(--g-fault); font-weight: 600; }
.g-ok { color: var(--g-ok); font-weight: 600; }
.g-warn { color: var(--g-warn); font-weight: 600; }
.g-fault { color: var(--g-fault); font-weight: 600; }
.g-dim { color: var(--g-t3); }
.g-wrap code { font-family: %(FONT_NUM)s; font-size: 11px; color: var(--g-t1); }
.g-wrap b { font-weight: 600; color: var(--g-t1); }

/* Status strip and pills (Arm panel). */
.g-strip { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; padding: 8px 12px 4px; }
.g-pill { font-family: %(FONT_NUM)s; font-size: 10.5px; font-weight: 500; letter-spacing: 0.06em; padding: 2px 7px;
          border-radius: 4px; border: 1px solid var(--g-line); color: var(--g-t2); }
.g-pill.ok { color: var(--g-ok); border-color: rgba(76,195,138,0.45); background: rgba(76,195,138,0.08); }
.g-pill.warn { color: var(--g-warn); border-color: rgba(232,179,75,0.45); background: rgba(232,179,75,0.08); }
.g-pill.fault { color: var(--g-fault); border-color: rgba(240,86,94,0.45); background: rgba(240,86,94,0.08); }
.g-pill.accent { color: var(--g-accent); border-color: rgba(138,164,255,0.45); background: rgba(138,164,255,0.08); }
.g-meta { font-family: %(FONT_NUM)s; font-size: 10.5px; color: var(--g-t3); margin-left: auto; }
.g-bar { position: relative; height: 8px; background: var(--g-field); border-radius: 2px; }
.g-bar .mid { position: absolute; left: 50%%; top: 0; bottom: 0; width: 1px; background: var(--g-line); }
.g-bar .fill { position: absolute; top: 1px; bottom: 1px; border-radius: 1px; }

/* Policy tab: camera frames, the chunk strip (frozen / weighted / new) and its legend. */
.g-sub { font-size: 11px; color: var(--g-t2); margin: 8px 0 2px; }
.g-cam { margin: 4px 0 8px; }
.g-cam img { width: 100%%; display: block; border-radius: 6px; border: 1px solid var(--g-line); background: #000; }
.g-nofeed { aspect-ratio: 4 / 3; display: flex; flex-direction: column; align-items: center; justify-content: center;
             gap: 4px; border-radius: 6px; border: 1px dashed var(--g-line); background: var(--g-field); }
.g-nofeed b { font-family: %(FONT_NUM)s; font-size: 11px; letter-spacing: 0.12em; color: var(--g-t3); font-weight: 600; }
.g-nofeed span { font-size: 11px; color: var(--g-t3); }
.g-cam .cap { display: flex; justify-content: space-between; font-family: %(FONT_NUM)s; font-size: 10.5px;
              color: var(--g-t3); margin-top: 3px; }
.g-chunk { display: flex; gap: 1px; height: 16px; margin: 8px 0 2px; }
.g-chunk div { flex: 1 1 0; border-radius: 1px; position: relative; }
.g-chunk .fz, .g-legend i.fz { background: var(--g-line); }
.g-chunk .nw, .g-legend i.nw { box-shadow: inset 0 0 0 1px rgba(138,164,255,0.7); }
.g-legend i.wt { background: rgba(138,164,255,0.45); }
.g-chunk .cur, .g-legend i.cur { outline: 2px solid var(--g-t1); outline-offset: 0; z-index: 1; }
.g-chunk .sel::after { content: ""; position: absolute; left: 0; right: 0; bottom: -5px; height: 3px;
                       background: var(--g-warn); border-radius: 1px; }
.g-legend i.sel { background: var(--g-warn); height: 3px !important; margin-top: 4px; }
.g-chunk-axis { display: flex; justify-content: space-between; font-family: %(FONT_NUM)s; font-size: 10px;
                color: var(--g-t3); margin-top: 6px; }
.g-legend { display: flex; flex-wrap: wrap; gap: 4px 12px; font-size: 10.5px; color: var(--g-t3); margin: 6px 0 2px; }
.g-legend span { display: inline-flex; align-items: center; gap: 5px; }
.g-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; }
"""


def stylesheet() -> str:
    """The whole Graphite stylesheet as a ``<style>`` element, for ``gui.add_html``."""
    tokens = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, str)}
    return "<style>" + (_CSS % tokens) + "</style>"


def apply(server, dark: bool) -> None:
    """viser's own theme knobs: dark mode, accent, no logo or share button."""
    server.gui.configure_theme(
        dark_mode=dark,
        show_logo=False,
        show_share_button=False,
        brand_color=rgb(ACCENT),
        control_width="large",
    )
