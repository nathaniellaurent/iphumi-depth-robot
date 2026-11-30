# diffusion_policy/

The Diffusion Policy for the tape-in-bowl task: a ResNet-18 image encoder on the current and previous wrist frame and
a 1D U-Net that denoises a 31-row plan of relative gripper poses and finger openings. It is LeRobot's Diffusion
Policy with this project's relative-pose actions, as a LeRobot plugin (`dp_iphumi`). It uses `iphumi_vla` from
`training/` for the pose maths and the open-loop scores, and trains on the same LeRobot datasets.

| Path | What |
|---|---|
| `src/lerobot_policy_dp_iphumi/` | The plugin: config, policy, pre/post-processing (actions relative to the current pose) and the DDIM noise scheduler. |
| `scripts/dp_compute_stats.py` | Scaling statistics for the relative actions and state, written to their own file (the dataset's `meta/stats.json` is left alone). |
| `scripts/dp_train.py` | A short sanity and timing run: builds the policy, trains a few steps, saves and reloads it. |
| `scripts/dp_train_full.py` | The real training run (60,000 steps, averaged weights, resumable, held-out loss). |
| `scripts/dp_eval_open_loop.py` | Offline scores on held-out demos, computed exactly like `training/scripts/05_eval_open_loop.py`. |
| `scripts/dp_compare_evals.py` | Compares those scores with Evo-1's on the same held-out demos. |
| `scripts/dp_smoothness.py` | How smooth the plans are, measured like `training/scripts/09_eval_smoothness.py`. |
| `scripts/dp_deploy_client.py` | The policy side of a robot rollout, with the same interface as `training/scripts/06_deploy_client.py`, so `robot/bridge/iphumi_rollout.py` and the model server run it unchanged. Real-time chunking by inpainting. |
| `scripts/dp_deploy_check.py`, `dp_infer_timing.py` | Offline checks of the deploy client, and inference timing. |
| `scripts/dp_rollout_replay.py` | Replays the robot runs' observations through the policy (the Diffusion Policy side of `training/scripts/10_rollout_close_height.py`). |
| `scripts/dp_check_scheduler.py` | Checks the built-in DDIM scheduler against diffusers'. |
| `infra/modal_dp_train.py` | The full training run on a Modal H100, in two legs, with a cost cap. |
| `infra/modal_dp_test.py` | Timing runs on Modal (H100 and L4). |
| `tests/` | The deploy client against the training and evaluation paths, and a full rollout on a fake and a simulated arm. Both skip without the checkpoint and dataset. |

## Setup

From the repository root, in the training environment:

```bash
pip install -e training -e "diffusion_policy[diffusers]"
```

The scripts run from this folder and read `data/lerobot/<dataset>` and `outputs/` relative to it. The datasets are
made by `training/` (see [docs/training.md](../docs/training.md)); link them here once:

```bash
cd diffusion_policy
ln -s ../training/data data
```

## Train and evaluate

```bash
python scripts/dp_compute_stats.py --root data/lerobot/tape-bowl-v3 --out outputs/dp_stats/tape-bowl-v3_h32_obs2.json
modal run --detach infra/modal_dp_train.py --leg measure --tag run1    # a few minutes; proves resume
modal run --detach infra/modal_dp_train.py --leg main --tag run1       # the rest, to 60,000 steps
mkdir -p outputs/dp_run1/060000
modal volume get iphumi /runs/dp_tape-bowl-v3_run1/checkpoints/060000/pretrained_model outputs/dp_run1/060000/
python scripts/dp_eval_open_loop.py --checkpoint outputs/dp_run1/060000/pretrained_model --root data/lerobot/tape-bowl-v3 \
    --out outputs/eval_dp/dp_run1_060000.csv
python -m pytest -q
```

Each script's own docstring lists its options. The Modal runs expect the dataset on a Modal volume named `iphumi`
(`/data/lerobot/tape-bowl-v3`), as `training/infra/modal_train.py` sets it up.

## On the robot

```bash
cd robot
python bridge/policy_server.py --checkpoint <.../pretrained_model> \
    --deploy-client ../diffusion_policy/scripts/dp_deploy_client.py
python bridge/iphumi_rollout.py --policy-server ...the usual rollout flags...
```

See [docs/robot.md](../docs/robot.md).
