# training/

From handheld iPhUMI recordings to trained Evo-1 and pi0 policies (with or without depth), and their offline
evaluation. How to run it: [docs/training.md](../docs/training.md).

```
training/
├── pyproject.toml                  package "lerobot_policy_evo1_depth": iphumi_vla and the two policy plugins; pins LeRobot
├── configs/gripper_calibration.yaml   the handheld gripper's TCP in the phone's ARKit frame (from 00_calibrate_tcp.py)
├── src/
│   ├── iphumi_vla/                 shared library, no policy code
│   │   ├── geometry.py             10-number poses <-> 4x4 transforms; the 6D rotation is the first two ROWS
│   │   ├── relative_pose.py        relative <-> absolute poses
│   │   ├── depth.py                depth map -> point map in the TCP frame (back-projected with the frame's own intrinsics)
│   │   ├── steps.py                LeRobot processor steps: relative actions, per-row action scaling, state scaling, motion noise
│   │   ├── encoders.py             point-map depth encoders: a trainable copy of Evo-1's or pi0's vision encoder
│   │   ├── data/convert.py         iPhUMI zarr -> LeRobot dataset
│   │   ├── data/stats.py           scaling statistics of the relative actions -> meta/stats.json
│   │   └── eval/open_loop.py       offline scores (cm, degrees, mm)
│   ├── lerobot_policy_evo1_depth/  LeRobot plugin "evo1_depth": Evo-1 with the point-map depth branch
│   └── lerobot_policy_pi0_iphumi/  LeRobot plugin "pi0_iphumi": pi0 with the same depth branch and the same actions
├── scripts/                        command-line steps, numbered in pipeline order (see below)
├── infra/modal_train.py            training on a Modal H100, with a cost cap
└── tests/                          unit tests; the ones that need data or checkpoints skip themselves
```

The plugin file names (`configuration_*.py`, `modeling_*.py`, `processor_*.py`) are the ones LeRobot's plugin loader
looks for: keep them.

## Scripts

| Script | What |
|---|---|
| `00_calibrate_tcp.py` | The gripper's TCP in the phone's ARKit frame, from two short recordings. |
| `01_process_iphumi.sh` | Raw recordings -> iPhUMI zarr, with iPhUMI's own processing (in its `iphumi` conda env). |
| `02_convert.py`, `03_compute_stats.py` | zarr -> LeRobot dataset; scaling statistics. |
| `04_train.sh` | Evo-1 (two stages) or pi0 (one stage) with LeRobot's trainer; every option is an environment variable. |
| `05_eval_open_loop.py` | Offline scores of a checkpoint on held-out demos. |
| `06_deploy_client.py` | The policy side of a robot rollout (`PolicyClient`), with real-time chunking; loaded by `robot/bridge/iphumi_rollout.py` and the model server. |
| `tape_bowl_v2.sh`, `tape_bowl_v3.sh` | The whole pipeline for the tape-in-bowl datasets: process, convert, statistics, a smoke test, then training on Modal. |
| `convert_slow_mix.py`, `convert_slow033.py`, `convert_speedmix.py` | The slowed-down and speed-mix datasets, made from the 60 Hz recordings; `verify_*.py` check them. |
| `label_raw_demos.py`, `check_stream_rates.py` | Task labels for raw recordings; how often each recorded stream really updates. |
| `07_eval_state_speed.py` ... `14b_depth_consistency_plots.py` | The analyses behind the findings in the README: speed copying (07), the gripper-width checks (08-08e), smoothness (09), replaying robot runs (10), grasp height (11, 13), depth quality (14). |
| `after_*_run.sh`, `show_train_curve.py`, `show_training_curves.sh` | Follow-up steps after a Modal run (download, evaluate), and its loss curve. |
| `v2_prepare.py`, `v2_train.py` | Run buttons for `tape_bowl_v2.sh`. |
