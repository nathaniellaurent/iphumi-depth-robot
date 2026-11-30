---
name: YAM console
description: A bench console for the YAM arm, set like a robotics textbook: figure, equation, live substitution, result.
---

# Design System: YAM console

## Overview

"Worked Example": the console reads the BASES site (bases.stanford.edu) through the robotics textbook: the 3D view is the figure, the Inspect panel is the worked example (the symbolic equation, the same line with live values substituted in each joint's colour, then the matrix), and Explain prose reads like the book's paragraphs.

Quiet, typographic, light on chrome. Structure is ink hairlines on the page ground: no grey panels, no shadows. The only colours on screen that aren't ink mean state: red is Stop or a fault, green and amber are ok and degraded. Motion is 150 ms and only for state changes. Light and dark both ship; Auto (follow the OS) is the default.

## Colors

Restrained: neutral grounds tinted from the BASES palette, ink as the only accent, red reserved for danger. Values are OKLCH.

### Neutral

| Role | Light | Dark |
|---|---|---|
| Ground (page, docks) | oklch(0.99 0 0) | oklch(0.14 0.005 250) |
| Field (inputs, segmented track) | oklch(0.965 0.003 48) | oklch(0.18 0.006 250) |
| Figure ground (3D view inset) | oklch(0.97 0.003 48) | oklch(0.18 0.006 250) |
| Ink (values, titles, primary button) | oklch(0.19 0.013 48) | oklch(0.88 0.01 48) |
| Ink, hover | oklch(0.30 0.013 48) | oklch(0.95 0.008 48) |
| Ink, muted (labels) | oklch(0.41 0.014 48) | oklch(0.69 0.012 48) |
| Ink, faint (units, placeholders) | oklch(0.56 0.012 48) | oklch(0.58 0.01 48) |
| Hairline | ink at 10% | ink at 10% |
| Hairline, strong | ink at 28% | ink at 28% |

### Primary

Ink. There is no hue accent: the active tab underline, the slider fill and thumb, links, selection and the one filled button (Send) are all ink. The commanded ghost arm is ink at 18% (light) / 22% (dark).

### State

| Role | Light | Dark |
|---|---|---|
| ok | oklch(0.52 0.13 150) | oklch(0.76 0.14 150) |
| warn (dot) | oklch(0.70 0.15 72) | oklch(0.82 0.14 80) |
| warn (text) | oklch(0.50 0.12 65) | oklch(0.85 0.13 82) |
| warn (cell tint) | oklch(0.95 0.055 88) | oklch(0.30 0.06 75) |
| fault | oklch(0.53 0.21 27) | oklch(0.70 0.17 27) |
| Stop fill | oklch(0.53 0.21 27) | oklch(0.56 0.20 27) |
| Text on Stop | oklch(0.99 0 0) | oklch(0.99 0 0) |

### Joints

Joints are named, not coloured: J1 to J6 in labels, table rows, matrix headers and the 3D axis tags, all in ink. There is no per-joint hue. A live value substituted into an equation is set in bold, not in colour.

### The arm

The 3D arm is drawn in the real YAM's colourway, not the palette: black anodized aluminium everywhere except the white shells on the two long links (upper arm and forearm). Printed UMI parts are a matte near-black, the TPU fingers a darker matte, the phone graphite. These are physical colours (yam_console/web/src/scene/Viewport.tsx, FINISH) and do not change with the theme. The commanded ghost stays ink.

### Named Rules

- **Red means danger.** Stanford red appears only on Stop and on faults. If red is on screen, something is dangerous or broken.
- **No rainbow.** Nothing is told apart by hue alone: joints by name, axes by letter, states by a dot plus words.
- **Axes are ink.** Coordinate triads are drawn in ink with x / y / z letters, never red / green / blue.

## Typography

- **Author** (Fontshare): the UI. Body 14 px / 400, labels 12.5 px / 500.
- **Switzer** (Fontshare): every number, with tabular figures. Author has none (measured: "1111" 49 px against "8888" 79 px).
- **Newsreader** (Google Fonts) 400: the wordmark (22 px, −0.02 em), section titles (22 px, −0.015 em) and Explain prose (15 px).
- **KaTeX Computer Modern**: all mathematics, at 1.1 em of the surrounding text.

### Hierarchy

12.5 / 14 / 15 / 22 / 30 px, steps of about 1.2 to 1.25. Section titles are Newsreader, sentence case, with an optional muted note right-aligned on the same line (units, frame, "connected"). No uppercase tracked labels.

## Layout

8 px unit; steps 8, 12, 16, 20, 24, 32. Rows 32 px, controls 34 px, key/value rows 26 px, tab bar 44 px.

- **Status bar:** 56 px, full width.
- **Left dock:** 320 px (Arm / Policy / VM).
- **Right dock:** 396 px (FK / IK / Jacobian / Dynamics / Handheld / Code).
- **Centre:** the 3D view, always the largest region. It is an inset figure with a caption line beneath it.
- **Bottom:** Camera and the RTC timeline arrive later, as a strip under the figure. [to be resolved during implementation]

## Elevation & Depth

Flat. No shadows anywhere except the 1 px lift on the selected segment of a segmented control. Depth comes from the figure's tinted inset against the page ground and from 1 px hairlines.

## Shapes

Radii: 6 px chips, 8 px controls, 12 px the 3D figure, 16 px popovers. Docks are square to the window edge. Pills are fully rounded.

## Do's and Don'ts

### Do:
- Put every number in Switzer with tabular figures: right-aligned, fixed decimals, a sign on signed values, units in the header or the section note, never on each value.
- Write each Inspect section as equation → substitution (live values in bold) → result.
- Keep Stop visible in the status bar whenever the arm is armed.
- Give every state a dot or mark as well as a colour.

### Don't:
- Don't use red for anything that isn't Stop or a fault.
- Don't add grey panels, cards inside cards, or drop shadows.
- Don't draw RGB axes or give joints their own colours.
- Don't add a second filled button to a dock.
