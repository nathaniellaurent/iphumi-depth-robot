# robot/

Everything that runs next to the YAM arm on the Mac: the bridge that drives the arm, the program that runs a policy
on it, the model server, the evaluation assistant, the MuJoCo simulator and the YAM console. The CAN adapters are
driven over libusb, the phone streams over USB, the model runs on Apple's GPU. How to run it:
[docs/robot.md](../docs/robot.md).

| Path | What |
|---|---|
| `bridge/` | The arm side. `yam_bridge_server.py` plays plan rows at 20 Hz with a 100 Hz servo loop and its safety limits; `macctl.py` starts and stops it; `mac_can.py` and `mac_i2rt.py` run i2rt over the Mac's own USB. See [bridge/README.md](bridge/README.md). |
| `bridge/iphumi_rollout.py` | Runs a trained policy on the arm: picture and joints in, plan out, smoothing, inverse kinematics, limits, real-time chunking. |
| `bridge/policy_server.py` | Keeps one model loaded and warm and serves one rollout at a time over a local socket. |
| `bridge/eval_assist*.py`, `eval_placements.json` | The fixed 20-placement evaluation: placement outlines on the live picture, success detection, results. |
| `bridge/sim_*.py`, `sim_params.json`, `sim_scene/` | The MuJoCo simulator: the unchanged rollout program and bridge control loop on a virtual clock, with rendered camera and depth. |
| `bridge/gravity_*.py` | The gravity model of the arm with the phone, and the checks that measure the arm's sag and fit its factors. |
| `bridge/iphumi_usb_camera.py`, `depth_check.py` | The phone's colour and depth from the iPhUMI app's Deployment screen over USB, and a check of that stream. |
| `bridge/camera_stream.py`, `telemetry_client.py` | A camera stream and the rollout's live telemetry for the console. |
| `yam_console/` | The YAM console: a FastAPI server and a React app (`web/`) for the arm, teleop, recording, demonstrations, replay, gravity calibration and policy runs. See [yam_console/README.md](yam_console/README.md). |
| `yam_umi/`, `fastumi/` | URDFs of the arm with the UMI fingers and phone mounts, and of the handheld gripper. Most of their meshes are not in this repository: see below. |
| `scripts/` | Opening the iPhone as a camera by its device ID, model download and an MPS benchmark for LeRobot policies. |
| `tools/` | The handheld gripper's frames (`umi_frames.py`), printed part masses from slicer files, and an Apple M5 roofline benchmark. |

## Meshes

The arm model (`yam_console/umi_model.py`) is i2rt's YAM model with the UMI fingers, the phone mount and the phone
added from `yam_umi/*.urdf`. Those URDFs load their meshes from `yam_umi/meshes/`, and the handheld's from
`fastumi/meshes/`:

- the stock YAM parts (`base`, `link1` to `link5`, `gripper`) are links into the i2rt submodule, so they work as soon
  as the submodules are checked out;
- the printed parts (UMI fingers and adapters, the cut-down I2RT rack sliders, the phone mounts and holder, the iPhone
  body, the RealSense mount) and the whole handheld gripper are this project's own designs and are not published
  here. Put their STL files in `yam_umi/meshes/` and `fastumi/meshes/` under the names the URDFs use.

Without them the console, the rollout program, the simulator and the tests that build the arm model stop with
`string is not a file: .../meshes/<part>.stl`.

## Setup

Python 3.11 for the bridge and the console, with i2rt from the submodule
([uv](https://docs.astral.sh/uv/) shown; any virtual environment works):

```bash
cd robot
uv venv .venv-i2rt --python 3.11
uv pip install --python .venv-i2rt/bin/python -e ../third_party/i2rt fastapi uvicorn websockets httpx trimesh scipy \
    mujoco mink portal python-can pyusb gs-usb pytest
brew install libusb
cd yam_console/web && npm install && npm run build && cd ../..
```

The policies run in the training environment (`vla`, see [docs/training.md](../docs/training.md)), which also needs
`mujoco`, `mink` and `portal` for the rollout program and the simulator. `ruckig` (an i2rt dependency) builds from
source on macOS and needs `--build-constraints` with `scikit-build-core<0.10`.

Set the USB serials of the two candleLight adapters (`.venv-i2rt/bin/python bridge/mac_can.py list` shows them):

```bash
export YAM_FOLLOWER_SERIAL=<serial> YAM_LEADER_SERIAL=<serial>
```

## Not in git

- `runs/`: recorded demonstrations, rollouts, camera frames, evaluation sessions.
- `logs/`: bridge and console logs.
- `calibration/`: gravity calibrations saved by the console.
- `models/`: checkpoints for `scripts/download_models.py` and `scripts/policy_mps_bench.py`.
- `CAD_Files/`: the slicer files `tools/bgcode_part_masses.py` reads part masses from (the masses themselves are
  written into `yam_console/umi_model.py`).
- `bridge/sim_scene/textures/`: the simulator's textures, cut from real camera frames.
