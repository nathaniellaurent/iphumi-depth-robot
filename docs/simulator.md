# Simulator

A MuJoCo copy of the tape-in-bowl cell that runs the real rollout program (`robot/bridge/iphumi_rollout.py`) and the
real bridge control loop (`yam_bridge_server.ChunkExecutor`), both unchanged, on a virtual clock. It never talks to
the arm, the bridge, the phone or a CAN bus, and refuses to start while a real bridge is running on the machine.

It is trustworthy for testing the pipeline, the controller and the physics, not for ranking policies: the policy
reacts to rendered pictures differently from real ones (see the main [README](../README.md#the-simulator-checks-the-system-not-the-policy)).

| Part | Where it comes from |
|---|---|
| Arm | The console's model of the YAM with the UMI fingers, the 20° plate mount and the phone (needs the meshes: [robot/README.md](../robot/README.md#meshes)). |
| Motors | i2rt's PD control with the bridge's gravity feed-forward; rotor inertia, friction, gravity mismatch and CAN delays fitted to real rollout logs by `sim_fit_tracking.py` into `sim_params.json`. |
| Gripper | Stiff position control with i2rt's force limit; the TPU fingers on sprung slides so they close around the tape as the real ones do. |
| Scene | Table, tape roll and bowl measured from the real runs' frames and depth (`sim_scene/scene.json`). Textures cut from real frames go in `sim_scene/textures/` (not in git); without them the scene is drawn in plain colours. |
| Camera | The phone's main camera at 960x720 with the dataset's intrinsics, JPEG-compressed and delayed like the stream, and ARKit-like depth at 256x192. |

## Run

From `robot/`, in the training environment:

```bash
python bridge/sim_rollout.py --policy scripted --episodes 1 --duration 6
python bridge/sim_rollout.py --checkpoint ../training/outputs/<run>/pretrained_model --episodes 5 --seed 0
python bridge/sim_rollout.py --checkpoint <...> --episodes 1 --placement run:<real run id> -- --hand-gap-open 0.092
python bridge/sim_panel.py          # a browser panel at http://127.0.0.1:8765: set up, start, watch and compare runs
```

Everything after `--` goes to the rollout program as it is. Each episode writes what a real run writes (the log and a
video) plus the simulator's truth (where the tape and bowl were, success, grasp attempts, fingertip heights) to
`training/outputs/sim/rollouts/`.

`--ideal <name>` switches off one of the fitted imperfections (`gravity`, `friction`, `tracking`, `delays`,
`camera-latency`, `inference-latency`, `image`, or `all`). [simulator_properties.md](simulator_properties.md) is the register of every property the simulator
puts into a rollout, with its source and whether it can be switched off.

The other `sim_*.py` scripts check the simulator against the real arm: tracking (`sim_fit_tracking.py`,
`sim_compare.py`), contacts and grasps (`sim_contact_check.py`, `sim_grasp_check.py`, `sim_bowl_check.py`), the camera
(`sim_validate_camera.py`, `sim_visual_probe.py`) and the finger images (`sim_finger_sprites.py`).
