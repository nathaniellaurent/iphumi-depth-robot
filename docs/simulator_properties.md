# What the tape-in-bowl simulator assumes

This is the register of every property the simulator puts into a rollout. The numbers live in:

- `robot/bridge/sim_params.json`: arm, gripper and camera numbers, loaded by `sim_world.Params`.
- `robot/bridge/sim_scene/scene.json`: the scene, loaded by `sim_world.Scene`.

The code is in:

- `robot/bridge/sim_world.py`
- `robot/bridge/sim_rollout.py`

## Kind

Each property is one of three kinds:

- **ideal**: the sim does exactly what the code or model says, with nothing added.
- **imperfection**: a measured or fitted way in which the real robot falls short of ideal. `--ideal <name>` removes it.
- **setting**: a value that a real run chose with its command-line flags.

## Removing imperfections

Pass `--ideal <name>` to `sim_rollout.py`. Repeat the flag, or comma-separate the names. Without it, every imperfection is on, as fitted to the real arm.

Each episode records the switches that were on. They appear in `episodes.json` (`ideal`) and in the npz (`sim_summary` and `sim_params`).

| switch | what it removes |
|---|---|
| `gravity` | The mismatch between the bridge's gravity feed-forward and the arm's true gravity: no sag. |
| `friction` | Joint dry friction and viscous damping. |
| `tracking` | Almost all tracking error. The arm is driven by a very stiff, critically damped drive: 8000 N·m/rad on joints 1–3 and 1000 on 4–6. Its torque is still limited to the real motors' (27 / 7 N·m). In free air it stays within 0.1 mm (median) and 0.5 mm (p95) of the last command sent. Against the tape or table it pushes no harder than the real motors could. The gripper is unchanged. |
| `delays` | The CAN command and measurement delays. |
| `camera-latency` | The age of the camera frame and of the depth map. |
| `inference-latency` | The policy's inference time and the loop's IK time. The policy then becomes instantaneous on the virtual clock. |
| `image` | The blur and colour grading added to renders. |
| `all` | Everything above. |

The table height and table limit are not switches. They are real rollout flags that pass through after `--`: `--table-z`, `--table-clearance`, `--no-table-limit`.

## Arm and motors

| property | value | source | uncertainty / fit error | kind |
|---|---|---|---|---|
| Arm and end-effector geometry and masses | The console's model `kc.load_arm(end_effector="umi_phone_plate_20deg")`. i2rt's YAM MJCF plus `yam_umi` URDF/CAD. Sliced-file masses (`yam_console/README.md`). | yam_console | Masses not weighed (README "To do"). | ideal |
| Phone mass | 0.402 kg | The real runs' `--phone-kg 0.402` (weighed) | — | setting |
| Motor PD gains | kp 80, 80, 80, 10, 10, 10; kd 5, 5, 5, 1.5, 1.5, 1.5. Gripper kp 20, kd 0.5 (motor units). | i2rt `yam_v1.yml`, `linear_4310.yml` | — | ideal |
| Motor torque limits | ±27 N·m on J1–J3 (DM4340); ±7 N·m on J4–J6 (DM4310) | Data sheets | Approximate | ideal |
| Gravity feed-forward | The bridge's model `robot/bridge/mjcf/yam_umi_phone_plate_20deg.xml` with the phone at `phone_kg`, times `gravity_factor` 1.0, 1.1, 1.1, 1.03, 1, 1 | The real runs' `--gravity-factor` | — | setting |
| Gravity mismatch (the real arm sags) | Extra torque = −(`grav_scale`·g(q) + `grav_offset`). `grav_scale` = −0.39, 0.084, 0.112, 0.110, −0.049, −0.40. `grav_offset` = 0.144, 0.040, −0.214, −0.206, −0.008, −0.031 N·m. | Fitted to 27 × 20 s windows of 20 real runs (`sim_fit_tracking.py`) | Held-out sag per joint: real −2.6, −0.0, 0.9, 9.0, −4.8, −0.8 mrad; sim −2.3, −2.3, 2.1, 10.3, −5.3, −1.1 mrad. J1 and J6 scales are poorly determined because their gravity torque is near 0. | **imperfection** (`gravity`) |
| Rotor inertia (armature) | 0.122, 0.055, 0.085, 0.0005, 0.0005, 0.0005 kg·m² | Fitted (same windows) | J4–J6 sit at the lower bound. | ideal (physical inertia) |
| Joint dry friction | 0.49, 1.5, 1.5, 0.16, 0.11, 0.13 N·m | Fitted. J2 and J3 at the fit's upper bound 1.5. | Bound-limited, so the real value may be higher. | **imperfection** (`friction`) |
| Joint viscous damping | 0.45, 0.61, 0.10, 0.023, 0.082, 0.026 N·m·s/rad | Fitted | — | **imperfection** (`friction`) |
| Command delay | 3.9 ms | Fitted | — | **imperfection** (`delays`) |
| Measurement delay | 0 ms (fit gave 1e-7 s) | Fitted | — | **imperfection** (`delays`) |
| Tracking overall | — | — | On 39 held-out runs (59 × 20 s windows, open-loop replay of the logged commands), sim vs real fingertip position: RMS 8.9 mm, median 4.9 mm, p95 19 mm. Baseline "arm exactly at its target": real tracking error 12.7 mm RMS. Lag behind the target per joint, real / sim: 40/45, 60/60, 45/40, 25/25, 25/25, 25/25 ms; gripper 40/30 ms. | — |
| Physics | MuJoCo 4.0.1, 1 ms step, implicitfast integrator, elliptic cones. Feed-forward updated every 2 ms; bridge servo ticks every 10 ms. | Chosen | — | ideal |
| Contacts with the tape | Scripted pushes (`sim_contact_check.py`). Sweeping the open fingers through the tape at about 0.2–0.4 m/s moves it at most 0.5 m/s (0.7 m/s with the stiff drive) and lifts it under 5 mm. Pressing the closed fingers on its top or into the table overlaps them by under 0.7 mm, with at most about 40 N on the tape. | `training/outputs/sim/contact_check_*.json` | — | ideal |

## The bridge (unchanged code: `yam_bridge_server.ChunkExecutor`)

| property | value | source | kind |
|---|---|---|---|
| Action rate | 20 Hz | Bridge defaults, the same as the real `yam_bridge_server.py` (it ran with no overrides) | setting |
| Servo rate | 100 Hz, linear interpolation with velocity feed-forward ×1.0 | Bridge defaults | setting |
| Joint speed limit | 1.0 rad/s | Bridge defaults | setting |
| Gripper rate limit | 2.0 /s | Bridge defaults | setting |
| Chunk jump check | 0.3 rad | Bridge defaults | setting |
| Joint limit margin | 0.05 rad | Bridge defaults | setting |
| Client timeout | 1.0 s | Bridge defaults | setting |
| Joint limits | i2rt's, read from `get_yam_robot(sim=True)` (XML limits ± 0.15) | i2rt | ideal |

## The rollout (unchanged code: `robot/bridge/iphumi_rollout.py`)

All rollout flags pass through after `--`. The real old-RGB runs used these (from the shell history):

```
--iphumi-meta tape-bowl-v3/meta/iphumi.json --camera iphumi --start-q=0,0.445,0.14,0.096,0,0 --start-gripper 0.92 --hand-gap-open 0.092 --table-z=-0.022 --table-clearance 0.005 --max-reach 0.6 --duration 20 --smooth-rows 5 --denoise-steps 32
```

`--table-clearance` was 0.001 for the later runs. All other rollout settings were the defaults: execution horizon 16, RTC on, `--replan-steps` 8 on progress, speed margin 0.95, width-open 0.1027, width-closed 0.

The table limit (`--table-z`) is a **setting**. The real runs set the table at −22 mm in the base frame. The sim's table is at its measured height, about −14 mm near the tape (see Scene). The guard therefore lets the fingers aim up to about 8 mm into the real table, minus the clearance. The real arm gets the same.

IK is the rollout's own: `yam_console.decode`, mink, i2rt's settings, 1 mm and 0.5° tolerance, 0.25 rad branch-flip check. It is unchanged and **ideal**.

## Scene (`scene.json`, measured from real frames and depth; methods and n there)

| property | value | uncertainty | kind |
|---|---|---|---|
| Table plane | z = 0.0289x + 0.0170y − 0.0278 m. That is −14.8 mm at (0.45, 0), tilted 1.9° (rising toward +x/+y). | ±4 mm view-to-view. The tilt may be a joint-zero offset rather than a real table tilt. | measured |
| Table extent | Far edge x = 0.708 m. Right edge y = −0.32 m. Seam line x = 0.38 m. The edge on the arm's side is never seen; it is set at x = −0.35 m. | ±1 cm (the arm-side edge is assumed) | measured / assumed |
| Floor | Solid, 0.54 m below the table. Anything pushed off the table lands on it. | Height rough (scene.json) | assumed |
| Table texture | Fine grain from a rectified real crop, high-passed, at the real mean colour, mirrored to tile seamlessly | Shading pattern removed | measured + processed |
| Tape roll (Scotch 2090, 1.41 in) | Outer diameter 107 mm. Core outer 82.5 mm. Hole 75.9 mm. Height 36 mm. Mass 0.135 kg. | Diameters ±1.5 mm. Height: image fit 37.7 [35.5–40.5] mm, depth 34.8 mm. Mass estimated from volume. | measured; mass assumed |
| Tape collision | 24 box segments, μ 0.8 | Approximation of the ring | ideal |
| Bowl | Rim diameter 157 mm, height 60.7 mm, foot 78 mm, outer profile exponent 1.83. Wall 4 mm and floor 10 mm are assumed. Mass 0.40 kg (assumed). | Rim ±2.5 mm. The inside is not measurable (glossy). | measured / assumed |
| Placements | Per real run: tape and bowl centres (`scene.json` placements, 64 and 58 runs). Random layouts are a real layout ± 1.5 cm, with a random yaw. | 3–12 mm view-to-view | measured |
| Room behind the table | The real start frame of run 234652 on a card 1.5 m out along that view, plus a flat wall at 2.6 m and a floor at −0.54 m | The background is static, and parallax is wrong for large camera moves | measured / assumed |
| Lighting (override for tests: env `SIM_KEY_LIGHT=x,y,z`; tape height: `SIM_TAPE_HEIGHT`) | Headlight ambient 0.50, diffuse 0.37. Key light 0.42, split over four shadow-casting lamps 0.7 m apart, above and behind the arm, so the gripper's soft shadow falls ahead of it as in the real close-up frames. Fill 0.25 from the front right. | Brightness tuned so the rendered table matches real frames within ~5 %. Direction read from real close-up frames. | tuned |
| Tape albedo | 0.8 × the photographed swatch colour | Tuned so rendered tape pixels match real ones (mean RGB 89, 114, 161 vs 96, 115, 165) | tuned |

## Gripper and fingers

| property | value | source | uncertainty | kind |
|---|---|---|---|---|
| Finger geometry | The console model's TPU finger, adapter and rack meshes. Collision uses their convex hulls. Gap −1.0..94.0 mm over command 0..1. | yam_console, CAD | Convex hull is coarser than the fin-ray shape | ideal |
| Gripper drive | Each slide is position-driven at 40,000 N/m and 1000 N·s/m (25 ms time constant), force-limited at 50 N (i2rt's force limiter), slide friction 5.9 N | 50 N from i2rt `get_robot.py`. The time constant was fitted to logged gripper motion. The stiffness was raised by hand so the gripper reaches the commanded gap through the fingers, as the real one does (`scene.json` gripper: measured ≈ command, 0.118 while holding). | Gripper lag held-out: real 40 ms vs sim 30 ms | fitted / assumed |
| TPU finger compliance | Each finger's TPU part rides a sprung slide: 3000 N/m, 8 N·s/m, up to 8 mm | Assumed. Chosen so a hold on the 15.5 mm wall closes to the real ~10 mm gap. | Not measured | assumed |
| Finger friction | μ 1.3 (TPU on paper tape), torsional 0.02 | Assumed | — | assumed |
| Grasp outcome | Wall grasps lift the tape when the fingertip point is ≤ 28 mm above the table (≥ 8 mm down the 36 mm wall). At 31 mm and above they fail. Over the hole, or closing along the wall, they fail. | `sim_grasp_check.py` | The one real holding grasp we could see (235016) closed at 33 mm measured, so the sim may need ~4 mm more overlap than reality (within the table-height uncertainty) | — |

## Camera and depth

| property | value | source | uncertainty / fit error | kind |
|---|---|---|---|---|
| Pose | The model's `iphone_main_camera` site on the gripper body. It moves with the simulated, sagging arm. | yam_umi CAD | Validated on 280 real frames from 35 runs. Distance from each sim outline to the nearest real edge (median / p90): fingers 5.3 / 12 px, tape 9.4 / 21 px, bowl 11.9 / 24 px, table far edge 7.6 / 17 px (960×720). | ideal |
| Intrinsics | The dataset's K_main scaled to 960×720: fx = fy = 713.28, cx 482.26, cy 359.66 | `meta/iphumi.json` | Live ARKit K of the real depth runs agree | ideal |
| Picture | 960×720 RGB, through JPEG quality 85 (the app's stream). Gaussian blur σ 0.9 px. Colour gain (R, G, B) 0.965, 1.028, 1.065; bias −0.7, −4.8, −12.4. | Blur matched to real sharpness (Laplacian variance); colour matched per channel (mean, std). Both fitted on 32 real/sim picture pairs (`sim_visual_probe.py --pairs`). | Global colour now matches: table and tape mean RGB within 3 %. The policy still reads sim pictures differently (visual gap, below). | **imperfection** (`image`) |
| Fingers in the picture | The rendered meshes in black printed TPU (rgba 0.10, specular 0.6). A photo-sprite option exists: `finger_sprites`, from `sim_finger_sprites.py`. It is a bank of medians of still real frames in 0.03-wide opening bands, each finger shifted to the exact opening. It is off, because on held-out runs it was no better: finger-region MAE 30.4 vs 32.0 (0..255), dark-mask IoU 0.28 vs 0.31, on 75 frames. | CAD meshes; real frames | Shapes and positions line up with the real fingers within ~5 px (camera check). The real ribs and hex texture are not reproduced. | ideal |
| Visual gap (open-loop probe, old RGB checkpoint, 32 observations before real closes, same state, same noise) | Share of observations where the policy plans to close (min planned width < 50 mm), real frame vs sim render. First render: 97 % vs 34 %. Each step after that is cumulative. Light moved behind the arm: 34 %. Photo fingers: 50 %. Blur, colour, darker tape, soft shadows: 62 %. Tape moved to its real place per frame (`--refit-tape`): 69 %. Crisp black rendered fingers instead of photos, tape refit: 72 %. At the end, min planned width 28 mm (real 10 mm), lowest planned point −15 mm (real +16 mm). Diagnostic swaps on the first render: real fingers pasted in gave 66 %; the real bottom 40 % of the picture pasted in gave 81 %. Two changes made no difference: an overhead key light instead of one behind the arm gave 72 %, and a 41 mm tape instead of 36 mm gave 62 %. The remaining gap is therefore not the shadow direction or the tape height. It is most likely fine appearance: the printing on the tape, motion blur, sensor noise, the real fingers' ribs. | `sim_visual_probe.py`, `training/outputs/sim/visual_probe*.json` | — | — |
| Tape placement vs the real frames near the close | The run's measured tape position is off from where the real tape shows in the frame. Centre offset 33 px median, overlap IoU 0.40. Moving the sim tape a median 6.3 mm brings it to 16 px and IoU 0.54. Tape width in the picture: real 377 px, sim 370 px (median). Part of this is the real tape being nudged by the fingers before the close; the sim's start placement cannot know that. | `visual_probe_refit.json` | — | measured |
| Clipping planes | Near 5 mm, far 10 m for every camera (phone, depth, overview) | Chosen: the phone comes within 5 cm of the tape. Depth check unchanged after the change (5.8 mm median). | — | ideal |
| Frame age | 80 ms (30 fps grid) | Scan of render ages vs real frames: best overlap at 50–100 ms | ±30 ms | **imperfection** (`camera-latency`) |
| Depth | 256×192 metres, the same intrinsics (fx 190.2), rendered z-depth, Gaussian-smoothed (σ 2.5 px) like ARKit sceneDepth. Over 5 m reads as 5 m. | — | Against the 13 metric real depth runs (86 views): median abs difference 5.8 mm, bias +0.5 mm; tails at edges and in the bowl. Runs 225136–234059 recorded non-metric depth (scene.json). | ideal + smoothing |
| Depth age | 100 ms | `scene.json` depth lag (one step) | — | **imperfection** (`camera-latency`) |
| Not modelled | Exposure and white-balance drift, motion blur, the printing on the tape, the blue tags on the fingertips, people in view, ARKit depth failures (glossy bowl, near fingers) | — | — | — |

## Policy timing

| property | value | source | kind |
|---|---|---|---|
| Inference time | Drawn per call from the real runs' logged `chunk_infer_s` of the same kind. RGB: the old-RGB runs, median 0.414 s (p5–p95 0.398–0.468). Depth: the depth runs, median 0.375 s. Samples over 0.9 s are dropped. `--latency <s>` fixes it (0.08 for the diffusion policy); `--latency wall` uses this machine's time. | Real logs | **imperfection** (`inference-latency`) |
| IK / loop time | Drawn from the real `chunk_ik_ms`, median 22 ms | Real logs | **imperfection** (`inference-latency`) |
| Clock | Virtual. The bridge's servo loop runs in lockstep with physics; time only moves when the rollout sleeps, or when the policy or IK time above is added. | — | ideal |

## What removing imperfections did (old RGB checkpoint)

Setup: the 8 real old-RGB layouts, 1 episode each, the same seed. That means the same layout, start pose, latency draws and policy noise, so only the switch differs. `training/outputs/sim/compare_ideal.json`.

| run set | closes | median close height (mm above table) | lowest fingertip (median, mm) | tape lifted / held / in bowl |
|---|---|---|---|---|
| defaults | 5 | 49.8 | 23.4 | 1 / 0 / 0 |
| defaults, other seed (noise baseline) | 5 | 41.2 | 24.8 | 3 / 1 / 0 |
| `--ideal gravity` | 14 | 37.8 | 19.7 | 4 / 4 / 1 |
| `--ideal tracking` | 8 | 26.2 | 8.2 | 6 / 1 / 1 |

n = 8 per row, so differences of 2-3 episodes are within noise.

## Fixes after user reports (26 Nov, evening)

### The tape flew when the gripper hit it

The old `--ideal tracking` moved the arm by force to its exact target every step. A finger driven into the tape (or, with the table limit off, into the table under it) then overlapped it by up to 23 mm. The contact solver threw the tape out.

Scripted sweep through the tape, before → after:

| measure | before | after |
|---|---|---|
| peak tape speed | 2.8 m/s | 0.7 m/s |
| peak rise | 73 mm | 4 mm |
| deepest overlap | 16 mm | 0.6 mm |
| peak contact force | 1413 N | 38 N |

A rollout (`--ideal gravity,friction,tracking --no-table-limit`, seed 11, layout 234652):

| measure | before | after |
|---|---|---|
| peak tape speed while on or above the table | 9.1 m/s | 1.0 m/s |
| peak rise | 870 mm | 57 mm, while held in a grasp |

In both runs the tape later left the table: before, thrown 5.5 m; after, dropped off the edge behind the arm. The floor was not solid then, so it fell for ever; it is solid now.

The default (fitted) mode was never affected and is unchanged:

- held-out tracking error still RMS 8.9 mm, median 4.9 mm;
- grasp check unchanged: lifts at fingertip heights up to 28 mm, fails from 31 mm.

### The camera saw through the tape when close

MuJoCo sets the near clipping plane as a share of the model's size. The room's wall and floor make the model 9 m across, so the near plane sat at 92 mm. In that run the camera came within 46 mm of the tape. The near plane is now 5 mm. Before/after picture: `training/outputs/sim/camera_check/near_clip_before_after.jpg`.

Unaffected:

- Depth accuracy: still a 5.8 mm median difference against real metric depth.
- The visual-probe numbers: no object in those frames was nearer than 105 mm.

### The arm pushes the bowl

Counted over 93 sim episodes on disk (`sim_bowl_check.py`, `training/outputs/sim/bowl_check.json`):

- The bowl moved more than 5 mm in 20 episodes, and more than 20 mm in 18, by a median of 100 mm.
- 13 of the 20 happened while carrying the tape, 6 after a close with the tape left on the table, 1 before any close.
- The part touching the bowl was usually the held tape (8) or a finger (7).
- In the real runs' video notes, no robot push of the bowl is recorded. Only hands moved it.

Cause: the sim policy carries the tape lower than the real one did.

- Fingertip height when first within 12 cm of the bowl's centre while carrying: median 66 mm in the sim (n = 21) vs 100 mm on the robot (n = 12). In the robot's successful carries it was 160–210 mm.
- At fingertip heights of 60–90 mm the hanging tape is below the 61 mm rim.

Scripted carries confirm this. Carried at 60 or 90 mm the tape pushes the bowl about 15 cm; at 130 mm it clears it. A bowl twice as heavy and grippier (0.8 kg, friction 0.6 instead of 0.4 kg and 0.35) still gets pushed 13 cm.

So the bowl's mass and friction are not the cause. Its collision shape matches the drawn bowl. Placements are the measured ones. This is the policy behaving differently in the sim, consistent with the visual gap: the policy plans about 30 mm lower on sim pictures.

The one sim modelling error found on the way: anything pushed off the table fell for ever (one bowl fell 1.8 km). The floor is now solid.
