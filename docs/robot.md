# Running a policy on the robot

Everything here runs from `robot/` on the Mac next to the arm. Set the environments up first:
[robot/README.md](../robot/README.md#setup). The design of the loop (real-time chunking, smoothing, inverse kinematics,
limits) is in the main [README](../README.md#rollout-system).

```
phone (iPhUMI app, USB) ──colour + depth──▶ iphumi_rollout.py ◀──plans── policy_server.py (one model, warm)
                                                │  joints (IK), limits
                                                ▼
YAM arm ◀── CAN over USB ── yam_bridge_server.py (20 Hz rows, 100 Hz servo, safety limits) ◀── YAM console
```

## 1. Start the bridge

From the console's **Bridge** tab, or in a terminal:

```bash
.venv-i2rt/bin/python bridge/macctl.py status          # the bridge, and the adapters this Mac sees
.venv-i2rt/bin/python bridge/macctl.py start           # the follower arm, plus the leader if its adapter is plugged in
.venv-i2rt/bin/python bridge/macctl.py start --sim     # MuJoCo instead of the arm
.venv-i2rt/bin/python bridge/macctl.py stop
```

The bridge starts disarmed and nothing moves until a client arms it. It disarms after 1 s without its client.
Gravity compensation for the phone and fingers is set with `--phone-kg` and `--gravity-factor` (the console's Arm tab
saves calibrations and passes the current one on start). Details: [robot/bridge/README.md](../robot/bridge/README.md).

## 2. Start the model server

In its own terminal, in the training environment, with a checkpoint from [training](training.md):

```bash
python bridge/policy_server.py --checkpoint ../training/outputs/<run>/pretrained_model --denoise-steps 10
python bridge/policy_server.py --status
```

`--deploy-client` picks the policy's client: `training/scripts/06_deploy_client.py` for Evo-1 and pi0 (the default),
`diffusion_policy/scripts/dp_deploy_client.py` for the Diffusion Policy. The server answers one rollout at a time; a
rollout that asks for different settings is refused.

## 3. Run a rollout

Start the iPhUMI app's Deployment screen on the phone (USB cable to the Mac), then:

```bash
python bridge/iphumi_rollout.py --policy scripted --camera synthetic                     # no model: 5 cm out and back
python bridge/iphumi_rollout.py --policy-server --camera iphumi --dry-run                # the model, the arm never armed
python bridge/iphumi_rollout.py --policy-server --camera iphumi --duration 60 \
    --iphumi-meta ../training/data/lerobot/<dataset>/meta/iphumi.json --start-q=0,0.445,0.14,0.096,0,0 \
    --start-gripper 0.92 --hand-gap-open 0.092 --table-z=-0.022
```

Without `--policy-server` the rollout loads the model itself (`--checkpoint`). `--iphumi-meta` gives the training
data's gripper calibration and camera numbers. `--step-mode` plays a chosen number of rows at a time, typed in the
terminal. Ctrl-C ends the run with the arm holding; the log (`--out`), the video (`--record`) and a copy of each under
`runs/` are saved first. Every run also appears in the console's Rollouts list (`runs/rollouts/`). The docstring of
`bridge/iphumi_rollout.py` has every option and the exact conversions between the policy's frame and the arm's.

## 4. The console

```bash
.venv-i2rt/bin/python -m yam_console.server --end-effector umi_phone_plate_20deg --connect
```

Open http://localhost:8090: the arm in 3D (forward and inverse kinematics, Jacobian, holding torques), teleop with the
leader arm, recording and replaying demonstrations, gravity calibration, and each policy run's plans, limits and
camera frames live. See [robot/yam_console/README.md](../robot/yam_console/README.md).

## Evaluation and simulation

- The fixed 20-placement evaluation with automatic success detection: [evaluation.md](evaluation.md).
- The MuJoCo simulator, which runs the same rollout program and bridge control loop without the arm:
  [simulator.md](simulator.md).

## Tests

```bash
cd robot && python -m pytest bridge yam_console
```

No test touches the arm: the bridge tests use fakes, and the ones that need a bridge start their own `--sim` bridge on
a free port. Tests need the arm's meshes ([robot/README.md](../robot/README.md#meshes)); some also need the training
data's `meta/iphumi.json` under `training/data/lerobot/`, `.venv-i2rt`, or the `viser` package for the old console.
