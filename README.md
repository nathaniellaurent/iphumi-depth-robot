# Robot policies from handheld iPhone demos

Teaching a robot arm to pick up a roll of tape and drop it in a bowl, using only demonstrations recorded by hand with an
iPhone mounted on a handheld gripper, then asking whether the phone's LiDAR depth helps. Three policy families were
trained on the same data and run on a YAM arm: **Evo-1**, **pi0** and **Diffusion Policy**.

<p align="center">
  <img src="docs/gifs/hero.gif" width="640" alt="pi0 grasps the tape, carries it and releases it into the bowl">
  <br><sub>pi0 on evaluation placement 20, real time, from the camera on the robot's gripper (cropped to the table).</sub>
</p>

**Headline.** pi0 trained on a mix of normal-speed and slowed-down demos put the tape in the bowl in **14 of 20**
episodes of a fixed 20-placement evaluation (70%, 95% interval 48 to 85%), checked frame by frame on video. All six
misses had the tape on the left and the bowl on the right; in four of them the arm reached the edge of its workspace
and stopped.

| | |
|---|---|
| Task | Pick up a roll of masking tape (about 107 mm across) and drop it in a bowl (rim 157 mm across, 61 mm high) |
| Demos | 218 handheld demos (224 recorded), 20 steps per second after processing |
| Robot | YAM arm (6 joints and a gripper), the same phone and fingers in the same pose as on the handheld gripper |
| Compute | Training on cloud H100 GPUs; the policy runs on a Mac (Apple M5 Pro, 48 GB) next to the arm |
| Models | Evo-1 (0.76 B parameters), pi0 (about 3.3 B), Diffusion Policy (0.26 B); Evo-1 and pi0 with and without depth |

## Contents

1. [Results](#results)
2. [Method](#method): data, model architecture, actions
3. [Rollout system](#rollout-system)
4. [What we learned](#what-we-learned)
5. [Offline scores against the robot](#offline-scores-against-the-robot)
6. [Next steps](#next-steps)
7. [Repository layout](#repository-layout)
8. [Getting started](#getting-started)
9. [Credits](#credits)

## Results

<p align="center"><img src="docs/figures/success_rates.png" width="820" alt="Robot success rate by model"></p>

Two protocols, which are not directly comparable:

- **Fixed 20-placement evaluation** (29 Nov). The same 20 tape and bowl positions for every model, drawn from 75
  recorded layouts, at least 18 cm apart, in view and in reach. One episode per placement, a 120 s limit on policy time.
  An automatic detector freezes the arm when it sees a release over the bowl and the operator
  confirms or continues.
- **Ad-hoc runs** (25 to 29 Nov). Placements chosen on the day; a run counts if any attempt put the tape in the bowl,
  with resets by hand allowed. Most of these are small samples (3 to 15 runs).

| Model | Protocol | Success | Note |
|---|---|---:|---|
| **pi0 RGB, speed mix** | 20-placement evaluation | **14 / 20** | the operator marked 17; in 3 of those the video shows the tape never released |
| pi0 + depth, speed mix | 20-placement evaluation | 2 / 3 | session stopped after 3 episodes; the third ended with no mark, tape standing in the bowl |
| Evo-1 + depth, mixed-speed fine-tune | ad hoc | 9 / 11 | best Evo-1; 5 of 6 after a gravity fix |
| Evo-1 + depth, trained at 0.33x speed | ad hoc | 6 / 15 | slow, late closes, wrist swings |
| Diffusion Policy RGB | ad hoc | 2 / 3 | smoothest motion, too few runs to rank |
| Evo-1 RGB, mixed-speed fine-tune | ad hoc | 1 / 5 | lifted every time, then dropped or never released |
| Evo-1 + depth, first version | ad hoc | 11 / 56 | about 1 run in 5 on the first test day |

The 14 video-checked successes include 4 where the tape was resting in the bowl but the detector froze the arm before
the gripper had opened. The 3 disputed episodes (marked success by the operator) and the 3 failures all had the tape on
the left: in 4 of these 6 episodes the policy kept asking to reach farther out, the joint solver could not reach any of
it (cut rows sat a median 65 cm from the base), and the arm stood still holding the tape at or short of the rim. The
other misses were a low carry that tipped the bowl and a release beside it.

### Rollouts

**Successes**

<table>
  <tr>
    <td><img src="docs/gifs/pi0_success_a.gif" width="300"></td>
    <td><img src="docs/gifs/pi0_success_b.gif" width="300"></td>
    <td><img src="docs/gifs/pi0_success_c.gif" width="300"></td>
  </tr>
  <tr>
    <td><sub>pi0, placement 7: grasp, carry, lower into the bowl.</sub></td>
    <td><sub>pi0, placement 9: tape and bowl farther apart.</sub></td>
    <td><sub>pi0, placement 8: second grasp, tape on the right.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/gifs/pi0_depth_success.gif" width="300"></td>
    <td colspan="2"><img src="docs/gifs/evo1_depth_success.gif" width="480"></td>
  </tr>
  <tr>
    <td><sub>pi0 + depth, placement 2.</sub></td>
    <td colspan="2"><sub>Evo-1 + depth (mixed-speed fine-tune): a slower, higher carry. Played at 1.5x.</sub></td>
  </tr>
</table>

**Typical failures**

<table>
  <tr>
    <td><img src="docs/gifs/fail_missed_grasp.gif" width="420"></td>
    <td><img src="docs/gifs/fail_low_carry.gif" width="420"></td>
  </tr>
  <tr>
    <td><sub><b>Missed grasp.</b> pi0 closes twice in the air above the roll and rises empty (it succeeded on the third try).</sub></td>
    <td><sub><b>Low carry.</b> pi0 carries the tape below the rim, pushes it into the side of the bowl and tips it.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/gifs/fail_reach_stall.gif" width="420"></td>
    <td><img src="docs/gifs/fail_never_released.gif" width="420"></td>
  </tr>
  <tr>
    <td><sub><b>Edge of reach.</b> pi0 stops at the near rim, still gripping: every new plan is out of reach and is cut.</sub></td>
    <td><sub><b>Never released.</b> The tape is held still above the bowl until time runs out. Played at 2x.</sub></td>
  </tr>
</table>

All clips come from the phone on the robot's gripper and are cropped to the table.

## Method

### Data

<p align="center"><img src="docs/figures/pipeline.png" width="820" alt="Data pipeline"></p>

- **Recording.** The handheld gripper carries an iPhone that records colour video and LiDAR depth at 60 frames per
  second. The iPhUMI app tracks the phone's pose and the finger opening. Recordings where the phone barely moved or its
  tracking froze were set aside.
- **Dataset.** Every third frame is kept, giving 20 steps per second. Each demo keeps its own camera focal length,
  because autofocus moves it by about 10%. 218 demos and 38,552 frames, including one deliberate session of clumsy
  grabs with several closes per demo.
- **Held-out demos.** Demos the model never trains on, used to score it offline. Early runs held out the last 22 demos
  (all from the clumsy-grab session); later runs hold out every tenth demo.
- **Speed mix.** On the robot the arm moves at about a third to a half of the demonstrators' speed near the grasp.
  Slowed copies of 44 demos each were made at 0.67x and 0.33x by keeping every second or every frame of the 60 Hz
  recording while still labelling them 20 steps per second. The final speed-mix dataset has 328 episodes and 84,542
  frames, half of the training frames at normal speed.
- **Motion noise.** The policy's state includes the gripper's last one-step motion. During training it is set to zero
  30% of the time and otherwise scaled by a random factor between 0.3x and 1.5x, so the policy cannot simply copy its
  own speed; used for the pi0 runs (see [speed copying](#speed-copying-and-slow-motion-training)).

### Model architecture

All three families see one camera (the phone on the gripper), a 10-number state (the last one-step motion of the
gripper and the finger opening) and the instruction "put the tape in the bowl". All three output the same plan: 32
future gripper poses and finger openings, 1.6 s ahead.

**Evo-1** is a vision-language-action model built on InternVL3-1B. The image becomes 256 tokens, which a language model
(the first 14 layers of InternVL3) reads with the instruction; a flow-matching action head of 8 cross-attention blocks
turns noise into a plan in 10 steps. Training has two stages: 3,000 steps with the vision encoder and language model
frozen, then 30,000 steps training everything, with an exponential moving average of the weights kept for inference.

<p align="center"><img src="docs/figures/arch_evo1.png" width="820" alt="Evo-1 with the point-map depth branch"></p>

**Point-map depth.** The LiDAR depth (256x192, in metres) is turned into a *point map*: each pixel becomes a 3D point in
the gripper's own frame, using that frame's camera numbers. A trainable full-precision copy of the vision encoder reads
the point map, and its output is **added onto the same 256 image tokens**, so the language model sees no extra tokens.
The last layer of its projector starts at zero, so at step 0 the depth model is exactly the RGB model and depth can only
be learned in as it helps.

**pi0** is PaliGemma (a SigLIP image encoder and the Gemma 2B language model) plus a 300M-parameter action expert that
produces the plan by flow matching in 10 steps. It is fine-tuned from the public pi0 base weights for 30,000 steps in
bfloat16. The depth option uses the same point-map method: a trainable copy of SigLIP reads the point map at 224x224
and its tokens are added onto the image tokens after the projector, which starts at zero.

<p align="center"><img src="docs/figures/arch_pi0.png" width="820" alt="pi0 with the point-map depth branch"></p>

**Diffusion Policy** is a small model trained only on this task: a ResNet-18 image encoder on the current and previous
frame and a 1D U-Net that denoises a plan. It has no language input and no depth.

<p align="center"><img src="docs/figures/arch_dp.png" width="820" alt="Diffusion Policy"></p>

| | Evo-1 | pi0 | Diffusion Policy |
|---|---|---|---|
| Backbone | InternVL3-1B (14 language layers) | PaliGemma (Gemma 2B) | ResNet-18 |
| Action generator | flow matching, 8 cross-attention blocks | flow matching, Gemma 300M action expert | 1D U-Net, DDIM denoising |
| Image | 448x448 | 224x224 | 212x212 crop, two frames |
| Parameters | 0.76 B (+0.31 B with depth) | about 3.3 B (+0.4 B with depth) | 0.26 B |
| Plan time on the Mac, median | 0.22 s RGB, 0.38 s with depth | 0.20 s RGB, 0.25 s with depth | 0.08 s |

### Actions

- **Relative poses.** Each of the 32 rows is the gripper's pose relative to its pose when the picture was taken:
  position (3 numbers), rotation as the first two rows of a rotation matrix (6), and the finger opening (1). Relative
  poses make the plan independent of where the arm is.
- **Per-row scaling.** A single scaling range for all 32 rows made one scaled unit 31 to 50 cm, so a typical model error
  of 0.01 to 0.03 units was 3 to 15 mm, about the size of the motion in the first rows. Each row now has its own range
  (its 1st to 99th percentile in the data): row 1 spans about 11 mm, row 31 about 20 cm. Rotation is left unscaled.
- **Averaged weights.** Together with an exponential moving average of the weights, per-row scaling cut the offline
  error by 14% for Evo-1 RGB (3.36 to 2.90 cm) and 16% for Evo-1 with depth (3.22 to 2.69 cm), and made the motion within each
  plan 2.2 to 3.4 times smoother. The two changes were made together, so their separate effects are unknown.

<p align="center"><img src="docs/figures/training_curves.png" width="820" alt="Training curves"></p>
<p align="center"><sub>Training and held-out loss for six runs, from the logs written on the training machines. Held-out loss
bottoms out early and then rises for Evo-1 with depth, Diffusion Policy and both pi0 runs (0.04 to 0.11 for pi0). Where
it was checked (Evo-1 with depth, Diffusion Policy), the offline path error kept falling, so held-out loss was not used
to pick checkpoints.</sub></p>

## Rollout system

<p align="center"><img src="docs/figures/system.png" width="820" alt="Rollout system"></p>

**The loop.** The phone streams colour (960x720) and depth (256x192) to the Mac over USB. Every 8 rows (0.4 s) the
rollout program takes the latest picture and the arm's measured joints, works out the gripper's current pose and its
last motion, and asks the model server for a new plan. The plan is smoothed, converted to joint angles, checked
against limits and sent to the bridge, which plays it at 20 rows per second.

**Real-time chunking.** The model needs time to think (0.08 to 0.38 s, or 3 to 9 rows), and the arm keeps playing the
current plan meanwhile. The new plan is therefore *guided* during denoising so that its first rows agree with the part of
the old plan that will already have played (the leftover), with full weight on the rows played while thinking and
weight fading to zero by row 16. Without it the arm would jump at every hand-over. Diffusion Policy uses a simpler
version: the leftover is blended into the plan before every denoising step.

<p align="center"><img src="docs/figures/rtc.png" width="760" alt="Real-time chunking"></p>

**Smoothing, inverse kinematics and limits.**
- Each plan is smoothed over 5 rows with a quadratic (Savitzky-Golay) filter; rows already committed are kept exact.
- Inverse kinematics is solved per row by damped least squares with joint limits as constraints, to 1 mm and 0.5°. A
  row that needs a joint to jump more than 0.25 rad (a flip to another arm configuration) is refused.
- At the first row that cannot be reached, the rows before it play and the arm holds. This is the "edge of reach"
  failure above.
- Time is stretched so no joint exceeds 95% of the bridge's speed limit. An optional table limit keeps every part of
  the arm 10 mm above the table (off for the 29 Nov evaluation).

**Bridge.** Plays plan rows at 20 Hz with a 100 Hz servo loop. Clips joint targets inside the joint limits, caps joint
speed at 1 rad/s, rejects a plan whose first row is more than 0.3 rad from the current target or that arrives too late,
disarms after 1 s without the client, and compensates gravity for the arm, the fingers and the 0.402 kg phone. It talks
to the motors over CAN directly from macOS.

**Model server.** Keeps one model loaded and warm and answers one rollout at a time over a local socket, so runs start
without reloading weights and an evaluation can go episode after episode.

**Evaluation assistant.** Draws the next placement's tape and bowl outlines on the live picture (accurate to about 9 to
11 mm), runs the episode, and detects success from the arm's log: the gripper shut for at least 0.8 s, rose 4 cm or
more, moved at least 5 cm towards the bowl, then opened within 10 cm of the bowl's centre. On 73 hand-labelled earlier
runs the detector found 21 of 24 real deliveries (recall 0.88) with 4 false alarms (precision 0.84). At a detection it
freezes the arm and pauses the clock until the operator confirms or continues, and it reports the success rate with a
95% interval.

**Simulator.** MuJoCo with the arm's CAD model, the bridge's control loop and the unchanged rollout program on a virtual
clock. The phone is replaced by rendered colour and depth with the real camera numbers. Each imperfection (gravity,
friction, tracking, delays, camera latency, image realism) is calibrated against the real arm and can be switched off.

<table>
  <tr><td><img src="docs/gifs/sim_vs_real.gif" width="640"></td></tr>
  <tr><td><sub>The same Evo-1 + depth model in the simulator (left, 2x speed) and on the robot (right, real time), coming down onto the tape and closing on its wall.</sub></td></tr>
</table>

## What we learned

### Grasp height decides success

From 268 clean grasp attempts on the first test day, each labelled from video: grasps work when the gripper
**half-closes about 41 mm or less above the table** (bootstrap range 35 to 51 mm). At or below that, 16 of 40 attempts
lifted the tape (40%); above it, 8 of 226 (4%). Over 238 failures the gripper half-closed on average 30 mm above that
line: 22 mm because the plan itself was too high and 8 mm because the arm stopped short of the plan.

pi0 closes lowest: median 28 mm, with 72% of closes low enough, and the tape came up in 29 of those 34. The Evo-1 depth
fine-tune closes at a median 46 mm (34% low enough).

<p align="center"><img src="docs/figures/grasp_height.png" width="820" alt="Grasp height"></p>

### The demo phone's depth is too noisy to teach height

The point that matters is not whether depth reads the right distance but whether it changes consistently with
distance. Near the table, the demo phone's depth tracks the true distance only weakly (correlation 0.55, scatter 130
mm, frame-to-frame noise about 99 mm, and an offset that moves about 0.5 m between demos). The first robot phone
behaves the same. The second robot phone is accurate (correlation 0.97, scatter 8 mm).

So the depth models are effectively RGB models with a weak extra input: replacing depth with a constant moved Evo-1's
plans by 13 mm and never changed when it closed. Depth still helped offline (Evo-1 with depth beat RGB on 21 and on 19
of 22 held-out demos in two comparisons), but 218 demos with this depth cannot teach the policy how high it is.

<p align="center"><img src="docs/figures/depth_quality.png" width="820" alt="Depth quality"></p>

### Speed copying and slow-motion training

The idea: the robot moves slower than the demonstrators, so training on slowed demos should let the policy decide on
its grasp when it is lower. Fine-tuning on a **mix** of speeds worked (Evo-1 with depth, 9 of 11). Training **only** on
0.33x demos did not (6 of 15 with depth, 0 of 3 RGB): with the motion input now scaled properly, those models learned
to copy their own speed. Starting still, they plan half the distance; their closes sit late in the plan, near row 24 of
32, while re-planning happens near row 19, so 53 to 81% of planned closes were never reached.

The final recipe, a speed mix plus motion noise, gives pi0 a pace of 1.06 on normal-speed held-out demos.

<p align="center"><img src="docs/figures/speed_copying.png" width="820" alt="Speed copying"></p>

### Wrist oscillation comes from inference delay

The 0.33x Evo-1 depth model swung the wrist back and forth at about 1.1 Hz (median 2.2°, worst cases 6 to 10°). Each new
plan undid about 85% of the turn the previous plan made while it was being computed: the model needs about 9 rows to
think and a new plan is requested every 8, so each plan is based on a picture taken before the previous one started
playing. Real-time chunking prevents the snap at the hand-over (0.4° instead of 7.9°) but not the reversal after it.
Faster models swing less; pi0 (5 rows of delay) has a median swing of 0.7° and no rhythm near 1 Hz.

<p align="center"><img src="docs/figures/oscillation.png" width="820" alt="Oscillation"></p>

<table>
  <tr><td><img src="docs/gifs/oscillation_compare.gif" width="640"></td></tr>
  <tr><td><sub>Left: Evo-1 + depth trained at 0.33x, lowering the tape over the bowl with the wrist swinging. Right: pi0 grasping and carrying. Both real time; the two clips show different phases of the task.</sub></td></tr>
</table>

### Gravity and friction

A 48-pose gravity calibration in front of the arm cut the gravity part of the position error from up to 7.9 mm to at
most 4.2 mm. Near the table, though, most of the arm's shortfall is friction: coming down to 5 cm it stops 9.5 mm high,
2.3 mm from gravity and 7.1 mm from friction, which gravity factors cannot remove. The refit also lowered the wrist's
gravity factor, and the wrist then drooped while carrying: 3 of 4 carries hit the bowl. Restoring it (gravity version
2) cut the carrying shortfall from 14.5 mm to 5.8 mm and no carry hit the bowl in 8.

<p align="center"><img src="docs/figures/gravity.png" width="820" alt="Gravity and friction"></p>

### The simulator checks the system, not the policy

Tracking matches the real arm closely (fingertip error 8.9 mm RMS, median 4.9 mm on held-out runs) and the old RGB model
closes at the same median height in simulation and reality (44.5 against 44.3 mm). But the policy reacts to rendered
pictures differently: it plans a close in 72% of frames against 97% on real pictures, carries the tape lower, and the
simulator predicted the 0.33x models would close high when on the robot they closed lower than before. It is
trustworthy for testing the pipeline, controller and physics, not for ranking policies.

<p align="center"><img src="docs/figures/sim_fidelity.png" width="820" alt="Simulator fidelity"></p>

### Smaller findings

- **Start-of-run stall.** The arm paused once after every start because the second plan arrived 1.4 to 4.3 s late and
  was rejected. The console was rebuilding its index of every saved run on the first save, starving the model thread
  through Python's global interpreter lock; the delay grew with the number of saved runs. Updating only the current
  run's entry fixed it: the second plan now arrives in 0.20 to 0.34 s, with no rejections in 28 runs.
- **Held-out loss is a poor checkpoint guide.** For Diffusion Policy and the Evo-1 depth models, held-out loss rose
  for most of training while the plans kept getting more accurate.

<p align="center"><img src="docs/figures/heldout_loss_vs_error.png" width="560" alt="Held-out loss against offline error"></p>

## Offline scores against the robot

Offline, each model plans from held-out demos and the plan is compared with what the hand did over the 16 rows the robot
would play (0.8 s). The best offline models were not the best on the robot. Diffusion Policy had the lowest error
(2.36 cm against 4.59 cm for a gripper that stays still) but only 3 robot runs. The 0.33x models drew the best-shaped
paths (about 1.0 cm from the demonstrated path) and did poorly on the robot. pi0 scored 2.62 cm with a pace of 1.06
on a different held-out set (every tenth demo, where staying still scores 6.07 cm).

<p align="center"><img src="docs/figures/offline_vs_robot.png" width="820" alt="Offline error against robot success"></p>

Decisions now rest on robot runs with the fixed 20-placement protocol.

## Next steps

- Run the 20-placement evaluation for pi0 with depth, Evo-1 with depth and Diffusion Policy, so all models share one
  protocol.
- Find out why pi0 over-reaches on left-to-right carries (plans about 65 cm out, past what the arm can reach) and fix
  that edge-of-reach failure.
- Change the success detector so it waits for the gripper to open before freezing the arm.
- Record new demos with an accurate-depth phone, and use the same phone on the robot, so the depth branch has something
  to learn from.
- Cut inference delay for depth models (the depth encoder in half precision), or train the policy to continue a given
  plan start, to remove the wrist oscillation at its cause.
- Compensate friction near the table, either in the bridge or by aiming lower in the rollout program.
- Test a second, wide-angle camera offline: it sees the bowl before release in 182 demos against 86 for the main camera.

## Repository layout

```
iphumi-depth-robot/
├── training/          data processing, the Evo-1 and pi0 policies (with and without depth), training, offline evaluation
├── diffusion_policy/  the Diffusion Policy: its LeRobot plugin, training, offline evaluation and deploy client
├── robot/             everything on the robot side: the arm bridge, rollout program, model server, evaluation
│                      assistant, MuJoCo simulator and the YAM console (a web app for the arm)
├── docs/              how to run each part, the simulator's property register, and the figures and GIFs above
└── third_party/       git submodules: iPhUMI (recording and processing the handheld demos) and i2rt (the YAM arm)
```

| Folder | Read first |
|---|---|
| `training/` | [docs/training.md](docs/training.md) |
| `diffusion_policy/` | [diffusion_policy/README.md](diffusion_policy/README.md) |
| `robot/` | [docs/robot.md](docs/robot.md), [robot/bridge/README.md](robot/bridge/README.md), [robot/yam_console/README.md](robot/yam_console/README.md) |
| evaluation | [docs/evaluation.md](docs/evaluation.md) |
| simulator | [docs/simulator.md](docs/simulator.md) |

This repository holds code only. The demonstrations, the processed datasets, the trained checkpoints, the robot's
recorded runs and the printed parts' meshes are not included; [docs/data.md](docs/data.md) lists what each part
expects and where it goes.

## Getting started

```bash
git clone --recurse-submodules https://github.com/nathaniellaurent/iphumi-depth-robot.git
cd iphumi-depth-robot
```

**Training** (Python 3.12 or 3.13; a GPU for training, cloud H100s through [Modal](https://modal.com) here):

```bash
conda create -n vla python=3.12 && conda activate vla
pip install -e "training[dev,modal]" -e diffusion_policy
cd training && pytest            # unit tests; the ones that need data or checkpoints skip themselves
```

Processing raw iPhUMI recordings needs a second environment for iPhUMI's own scripts (Python 3.10, named `iphumi`);
see [docs/training.md](docs/training.md).

**Robot** (macOS on Apple silicon, the YAM arm on candleLight USB-CAN adapters, an iPhone on the gripper):

```bash
cd robot
uv venv .venv-i2rt --python 3.11
uv pip install --python .venv-i2rt/bin/python -e ../third_party/i2rt fastapi uvicorn websockets httpx trimesh scipy \
    mujoco mink portal python-can pyusb gs-usb pytest
cd yam_console/web && npm install && npm run build && cd ../..
.venv-i2rt/bin/python -m yam_console.server --end-effector umi_phone_plate_20deg --connect
```

Then open http://localhost:8090. Running a policy on the arm, the model server and the simulator are in
[docs/robot.md](docs/robot.md).

## Credits

- **Matthew Musson** ([matthewmusson](https://github.com/matthewmusson)) built the YAM robot stack that `robot/`
  runs on: the bridge and its macOS CAN driver, the YAM console (server and web app), the arm, gripper and phone-mount
  models, the gravity model, the phone camera scripts and the tools.
- **[iPhUMI](https://github.com/real-stanford/iPhUMI)** records the handheld demonstrations and processes them
  (camera poses, finger opening, depth). The submodule points at a fork with two processing fixes and a
  main-camera-only and ARKit capture mode.
- **[i2rt](https://github.com/i2rt-robotics/i2rt)** (I2RT Robotics) drives the YAM arm and provides its models; the
  arm's stock meshes in `robot/yam_umi/meshes/` link into it.
- **[LeRobot](https://github.com/huggingface/lerobot)** (Hugging Face) provides the datasets, the training loop and
  the Evo-1, pi0 and Diffusion Policy implementations that the policies here extend as plugins.
- The models build on **Evo-1** (InternVL3-1B), **pi0** (Physical Intelligence; PaliGemma) and **Diffusion Policy**
  (Chi et al.); the simulator on **[MuJoCo](https://mujoco.org)** and inverse kinematics on
  **[mink](https://github.com/kevinzakka/mink)**.
- `robot/bridge/portal_fix.py` contains a modified copy of one function from
  **[portal](https://github.com/danijar/portal)** (MIT licence; the notice is in the file).

## Licence

MIT (see [LICENSE](LICENSE)). The submodules in `third_party/` keep their own licences, and `robot/bridge/portal_fix.py` carries portal's MIT notice.
