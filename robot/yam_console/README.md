# yam_console/

One browser interface for the YAM arms: a kinematics explorer that runs on the Mac with no arm attached, and a
link to the real arm through `bridge/`. The plan for the rest (camera, action-chunk traces, RTC timeline, replay) is
still to be written.

## Run

The console is a Python server (`server.py`) and a web app (`web/`, React). Build the web app once, then run the server:

```bash
cd yam_console/web && npm install && npm run build && cd ../..
```

```bash
.venv-i2rt/bin/python -m yam_console.server --end-effector umi_phone_plate_20deg --connect
```

Open http://localhost:8090. Options: `--arm`, `--gripper`, `--end-effector`, `--site`, `--port`, `--host`,
`--bridge host:port` (default 127.0.0.1:11400), `--connect` (mirror only; Arm stays manual) and `--no-bridge-tab`.
The **Bridge** tab starts and stops the bridge on this Mac (`bridge/macctl.py`): the arms on the Mac's own USB, no VM. While changing the web app, also run
`npm run dev` in `yam_console/web` and open http://localhost:5173 instead: it reloads on save and forwards to the
server on 8090. The look is set in `yam_console/DESIGN.md`.

**Episodes** (Policy tab): every episode of a LeRobot dataset, by number (`--episodes <folder>`, default
`../training/data/lerobot/tape-bowl-v2`; needs pandas and pyarrow). Pick one and **Roll out from the arm's pose**:
`episodes.py` applies the demonstration's motion from the joints the arm has now (the model's pose with no arm
connected), relative to the gripper as the policy's actions are, through IK and the table and reach limits of
`bridge/iphumi_rollout.py`, and loads the result as a rollout. Nothing moves until **On the arm**: Arm, Move to
start, Run. Its speed is set to **Fit**, the fastest rate that keeps every joint under the bridge's limit (a handheld
demonstration needs two to four times that limit as recorded).

The old viser console (`python -m yam_console.explorer`) now opens on http://localhost:8094 and still has the
Policy tab; it goes once the new console has it. Port 8080 is left for i2rt's own viser demo.

## Driving the real arm

The **Arm** panel on the left is a client of `bridge/yam_bridge_server.py`. The console never opens CAN.

```bash
# test it on the Mac first, against the MuJoCo sim
.venv-i2rt/bin/python bridge/yam_bridge_server.py --sim
.venv-i2rt/bin/python -m yam_console.explorer --connect
# the real arms: start the bridge from the console's Bridge tab, or in a terminal
.venv-i2rt/bin/python bridge/macctl.py start
```

| State | Solid arm | Sliders and IK move | Send |
|---|---|---|---|
| Not connected | the model | the model | hidden |
| Connected | the real arm's measured joints | a ghost (accent) | disabled until **Arm** |
| Armed | the real arm | the ghost | moves the real arm to the ghost |

**Send to arm** moves from the bridge's current target to the ghost along a minimum-jerk path whose peak joint speed
is the **Speed** slider (0.05 to 0.6 rad/s), submitted as one chunk, so the bridge's joint-limit clip, 1 rad/s cap,
0.3 rad jump check and watchdog all apply. The gripper moves with the joints; turn off **Send the gripper too** to leave it where it is. **Stop**
disarms (the arm holds its last target; it is not a power cut). **Hold** cancels a move without disarming. **Sync
ghost to arm** copies the measured pose into the sliders. The console refuses to Send while another client's chunk
is playing, and disarms itself after 5 minutes armed with no input.

**Gravity calibration** (Arm tab, `gravity_calibration.py`) runs `bridge/gravity_check.py`'s loop on the arm you armed:
four poses approached from below and above, the phone mass fitted and set in the bridge in steps of at most 50 g, up
to four passes. **Measure only** changes nothing. It needs the table height in the arm's base frame, typed once.
**Stop** disarms; the arm holds where it is. Its moves count as your input, as Sends do, and the other motion controls
wait until it ends. Each finished run is saved in `calibration/`; **Apply** sets a saved phone mass in the running
bridge, and **Use at start** makes the Bridge tab's Start pass its `--phone-kg` and `--gravity-factor`.

Before the first Send on hardware: connect without arming and check that the mirrored arm matches the real one in a
few poses, and check whether the bridge's gripper value 1 means open on `linear_4310` (the mirror assumes it does).

```bash
.venv-i2rt/bin/python -m pytest yam_console -q
```

## What the explorer shows

It loads the same MuJoCo XML that i2rt uses to control the real arm (`yam` + `linear_4310`). The
**End effector** dropdown swaps what is on the end of it (see below); the arm itself never changes.

| Tab | What you do | What you see |
|---|---|---|
| FK | Move the six joint sliders | Gripper pose, the 4×4 transform, and each link's matrix in the chain product |
| IK | Drag the goal gizmo, press Solve; lower **Step size** for more, smaller iterations | The solver replayed one iteration at a time: error, Jacobian, damping, step, joint limits, error plot |
| Jacobian | Pose the arm | The 6×6 Jacobian, one arrow per joint at the gripper, singular values, distance from a singularity |
| Dynamics | Pose the arm, set a payload | Torque each motor needs to hold the pose, the mass matrix, link masses |
| Handheld | Show the handheld FastUMI on or beside the gripper | Camera and fingertip positions relative to the fingers, handheld against arm, with the difference |
| Code | Pick a function | Its source, and the equivalent i2rt calls with the current numbers |

## End effectors

| Option | What is on the arm |
|---|---|
| Stock gripper | i2rt's `linear_4310` as shipped |
| UMI fingers | Rack sliders + printed adapters + FastUMI TPU fingers, and the wrist ring |
| UMI fingers + phone, plate / clamp mount 20° | The above plus the one-piece 20° phone mount and the iPhone |
| UMI fingers + phone, hinged plate / clamp mount | The above with the hinged holder instead |

`umi_model.py` builds these from `yam_umi/*.urdf` and its meshes:

- **Placement** comes from the URDFs. Parts on the gripper body land where the URDF puts them to the micron;
  the fingers keep the URDF's position relative to the stock fingertip.
- **`grasp_site`** moves out to the TPU fingertips, 69.6 mm beyond the stock one, by i2rt's own definition
  (midway between the two fingertips' far ends). FK reports that point and IK aims it.
- **Mass** does not come from the URDFs, which treat printed parts as solid plastic or leave them massless.
  See the table below.
- **`grip_frame` and `iphone_main_camera`** from the phone URDFs are kept as sites.

### Mass of the added parts

| Part | Mass | Where the number comes from |
|---|---|---|
| I2RT rack slider, each | 31.7 g | I2RT's stock fingertip density × mesh volume |
| Finger adapter, each | 28.2 g | Sliced file: PLA, 20% infill |
| TPU finger, each | 43.2 g | Sliced file: TPU, 15% infill |
| Plate mount 20° | 58.1 g | Sliced file: PLA, 40% infill |
| Clamp mount 20°, rear / front | 79.0 g / 15.2 g | Sliced file: PLA, 40% infill |
| Hinged plate mount | 13.5 g | Estimate (no sliced file) |
| Hinged clamp mount, rear | 29.4 g | Estimate (no sliced file) |
| iPhone holder (hinged mounts) | 38.5 g | Estimate (no sliced file); thin enough to print solid |
| Phone | 204 g | iPhone 13 Pro, no case |

A fingertip is 103 g, against 71 g for the stock one. "Sliced file" is the filament PrusaSlicer laid down for
that one part, supports, brim and purge line left out, read from the toolpaths in the `.bgcode` files:

```bash
python3 tools/bgcode_part_masses.py CAD_Files/Fixed_phone_mounts_20deg/YAM_phone_plate_mount_20deg_MK3.9S.bgcode
```

"Estimate" is solid mass times a fill fraction that depends on how thin the part is, fitted to the three sliced
mount parts (it reproduces them to 3%). The numbers live in `SLICED_MASS_KG` in `umi_model.py`.

**To do, low priority: weigh the real parts.** Nothing above has been on a scale. Not counted at all: screws,
nuts, the thumbscrew, a phone case. The finger adapters also exist as an unsliced 15% infill project, so the
printed ones may differ from the 20% file used here. Weigh an assembled fingertip, the phone mount with its
screws and the phone as flown, and put the results in `MEASURED_MASS_KG` in `umi_model.py`, which overrides
everything else. Mass only affects the Dynamics tab and, later, gravity compensation, and the differences are a
few tens of grams, so this can wait.

Known gap: i2rt's MJCF and i2rt's URDF place the stock fingertip about 2 mm apart along the fingers (and
0.5 mm apart at the closed stop). The explorer follows the MJCF, because that is what i2rt's IK uses; the
CAD in this repo was built on the URDF. Measuring the real gripper would settle which is right.

## Handheld against arm

The Handheld tab draws the FastUMI handheld (`fastumi_iphone_fixed_20deg.urdf` for the 20° mounts,
`fastumi_iphone.urdf` for the hinged ones) with its grip frame on the arm's grip frame, and compares the two:

- **Camera:** same position and same 20° pitch relative to the fingers on both, to under a micron.
- **Fingertip point:** 2.1 mm short on the arm in this model. That is the MJCF/URDF gap above, nothing else.
- **Finger gap:** the handheld opens to 80 mm, the arm's gripper to 94 mm.

## Files

| File | What |
|---|---|
| `kinematics_core.py` | All the math: FK chain, Jacobian, IK with a per-iteration trace, gravity torques, mass matrix. No UI imports. The docstrings carry the equations. |
| `panels.py` | Turns those results into the HTML in the side panels. Teaching notes show only with **Explain** on. |
| `explorer.py` | The viser app: 3D scene, Inspect and Arm panels, the 30 Hz loop. |
| `theme.py` | Graphite, the one design language: tokens, scene colours, and the stylesheet injected into viser. |
| `arm_link.py` | Bridge client: 20 Hz state poll (also the watchdog heartbeat), Arm, Stop, Hold, min-jerk Send. |
| `test_arm_link.py` | Checks the Send trajectory's endpoints and peak speed. |
| `umi_model.py` | Builds the MuJoCo model for each UMI end effector from i2rt's MJCF plus `yam_umi/*.urdf`. |
| `handheld.py` | Poses the handheld FastUMI from `fastumi/*.urdf` and measures its tool points and the arm's in the shared grip frame. |
| `test_core.py` | Checks the hand-written math against MuJoCo, and the IK trace against `i2rt.robots.kinematics.Kinematics.ik`. |
| `test_umi_model.py` | Checks every UMI part sits where its URDF puts it, the arm is unchanged, the added mass adds up, and the sliced masses match the `.bgcode` files. |
| `../tools/bgcode_part_masses.py` | Reads a PrusaSlicer `.bgcode` and reports filament per part and per feature (infill, walls, supports, brim). |
| `test_handheld.py` | Checks the camera sits in the same place relative to the fingers on the arm and the handheld. |

The IK trace calls mink with the same settings as i2rt and returns the same answer; it only keeps the
intermediate steps that i2rt throws away.

## Stages

1. **Kinematics explorer, no arm** (done). FK, IK, Jacobian, dynamics on the simulated model.
2. **Real end effector** (done). UMI fingers, phone mounts and phone on the model, selectable in the UI.
3. **Live arm, read-only.** Mirror the real joint angles into the same 3D view through `bridge/`, with a joint
   status panel: angle, velocity, torque, temperature, error flags per motor. Sends nothing to the arm.
4. **CAN monitor.** Per bus: every frame with its ID, raw bytes and bits, decoded into motor command and
   feedback fields; frame rates, gaps and bus errors. Needs a tap on the Mac bus (`mac_can.MacGsUsbBus`)
   that streams frames to the console.
5. **Command from the UI** (working in sim, not yet run on hardware). Send an FK or IK pose to the real arm through
   the bridge's safety limits, behind an explicit Arm step. See "Driving the real arm" above.
6. **Policy view.** While a model runs: camera frames, each action chunk drawn as a ghost trajectory, inference
   latency and dry ticks.
7. **Debug UI.** Record and replay a session across all of the above on one timeline.

Stages 3 to 7 reuse `kinematics_core.py` unchanged. viser's dockable panels leave room for the joint and CAN
views beside the 3D scene; if the CAN table outgrows them, the 3D view can be embedded in a page of our own.
