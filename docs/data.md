# What is not in this repository, and where it goes

The repository holds code only. Every folder below is ignored by git; the code expects it at this place, relative to
the repository.

| Path | What | Made by |
|---|---|---|
| `training/data/raw/<task>/` | Raw recordings exported from the iPhUMI app: the demos and the gripper calibration recordings they point to. | the iPhUMI app |
| `training/data/iphumi/`, `training/data/zarr/` | iPhUMI's processed demos and sessions, and the replay-buffer zarr. | `scripts/01_process_iphumi.sh` |
| `training/data/lerobot/<dataset>/` | LeRobot datasets (videos, parquet, `meta/stats.json`, and `meta/iphumi.json` with the camera numbers and the gripper's TCP calibration, which the robot side reads too). | `scripts/02_convert.py`, `03_compute_stats.py`, `convert_*.py` |
| `training/outputs/` | Checkpoints (`<run>/pretrained_model`, `pretrained_model_ema`), offline results (`eval/`), logs, the simulator's results (`sim/`). | training, evaluation, the simulator |
| `diffusion_policy/data` | A link to `../training/data` (`ln -s ../training/data diffusion_policy/data`). | you |
| `diffusion_policy/outputs/` | The Diffusion Policy's statistics, checkpoints and results. | `diffusion_policy/scripts/` |
| `robot/runs/` | Everything recorded on the robot: rollouts (`rollouts/`, `frames/`, `iphumi_rollout-*.npz`), evaluation sessions (`eval/`), teleop demonstrations and imported handheld recordings. | the rollout program, the console |
| `robot/logs/`, `robot/calibration/` | Bridge and console logs; saved gravity calibrations. | the bridge, the console |
| `robot/yam_umi/meshes/`, `robot/fastumi/meshes/` | The printed parts' meshes (see [robot/README.md](../robot/README.md#meshes)). | the hardware design |
| `robot/bridge/sim_scene/textures/` | The simulator's table, tape and background textures, cut from real frames. | the scene fit, `sim_finger_sprites.py` |
| Modal volume `iphumi` | Datasets uploaded for training (`/data/lerobot/<dataset>`) and the training runs (`/runs/...`). | `modal volume put`, `infra/modal_train.py` |

Small configuration files the code needs are in git: `training/configs/gripper_calibration.yaml` (the handheld
gripper's TCP), `robot/bridge/sim_params.json` and `robot/bridge/sim_scene/` (the simulator's fitted numbers and
measured scene), `robot/bridge/eval_placements.json` and `eval_layouts_27nov.json` (the evaluation's placements).
