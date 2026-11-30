# Training

From handheld recordings to a trained policy. Everything here runs from `training/` unless it says otherwise. The
file map is in [training/README.md](../training/README.md).

## Environments

Two conda environments:

- **`vla`** (Python 3.12): LeRobot (pinned in `training/pyproject.toml`), the policies and every script here.

  ```bash
  conda create -n vla python=3.12 && conda activate vla
  pip install -e "training[dev,modal]" -e "diffusion_policy[diffusers]"
  ```

- **`iphumi`** (Python 3.10): iPhUMI's own processing, which `scripts/01_process_iphumi.sh` calls with
  `conda run -n iphumi`. Install it from `third_party/iPhUMI/python_package` as its README describes.

The iPhUMI submodule is a fork of [real-stanford/iPhUMI](https://github.com/real-stanford/iPhUMI) with two processing
fixes (ArUco tags at the image border are kept; poses are resampled with slerp) and the app's main-camera-only and
ARKit capture modes. Nothing has to be patched after cloning.

## 1. Recordings to a LeRobot dataset

Record demos with the iPhUMI app on the handheld gripper, then copy the export (the demos and the gripper
calibration recordings they point to) to `training/data/raw/<task>/`.

```bash
scripts/00_calibrate_tcp.py ...                    # once per gripper: its TCP in the phone's ARKit frame -> configs/
scripts/01_process_iphumi.sh data/raw/tape-bowl data/zarr <session id>[,<session id>...] <dataset name>
python scripts/02_convert.py --zarr data/zarr/replay_buffer_<dataset name>.zarr.zip --out data/lerobot/<dataset name> \
    --repo-id local/iphumi-<dataset name> --demos-dir data/iphumi/sessions/<dataset name>/demos
python scripts/03_compute_stats.py --root data/lerobot/<dataset name> --chunk-size 32
```

- `01` runs iPhUMI's three processing steps (demos, session, zarr). The session IDs are the ones set in the app.
- `02` keeps every third 60 Hz frame (20 steps per second): the main camera image, the LiDAR depth (256x192, metres),
  the state (the gripper's last one-step motion and the finger opening) and the absolute gripper pose as the action.
  Each demo's own depth intrinsics and the gripper's TCP calibration go to `meta/iphumi.json`.
- `03` writes the scaling statistics of the *relative* actions (each plan row relative to the pose at the picture)
  into `meta/stats.json`; LeRobot's own statistics move to `meta/stats_absolute.json`.

`scripts/tape_bowl_v3.sh prepare` does all four for the tape-in-bowl data and ends with a six-step training smoke
test (`SESSIONS=<id>,<id>,...` names the sessions).

**Speed mix.** `scripts/convert_speedmix.py` builds the final dataset: every training demo at real speed, slowed
copies of some at 0.67x and 0.33x (made by keeping every second or every 60 Hz frame, still labelled 20 Hz), and every
tenth demo held out at 1x and 0.33x. `scripts/verify_speedmix.py` checks it against its source.

## 2. Training

Training runs in LeRobot's trainer through `scripts/04_train.sh`; every option is an environment variable listed at
the top of that file. On a cloud GPU it runs through `infra/modal_train.py`, which uploads the code, runs `04_train.sh`
on a Modal H100 against a dataset on a Modal volume, and refuses to start a run whose worst-case cost is above
`--max-cost`.

```bash
pip install modal && modal setup
modal volume create iphumi
modal volume put iphumi data/lerobot/<dataset> /data/lerobot/<dataset>

# Evo-1 with point-map depth: 3,000 steps with the backbone frozen, then 30,000 training everything
modal run --detach infra/modal_train.py --repo-id local/iphumi-<dataset> --dataset <dataset> --depth-mode pointmap \
    --ema-type warmup --action-scaling per_row_q01_q99 --state-scaling q01_q99

# pi0 (from lerobot/pi0_base), one stage; add --depth-mode pointmap for depth
modal run --detach infra/modal_train.py --policy pi0_iphumi --repo-id local/iphumi-<dataset> --dataset <dataset> \
    --steps 30000 --batch-size 32 --motion-noise

# download a checkpoint (and pretrained_model_ema beside it, for averaged weights)
modal volume get iphumi /runs/<dataset>_pointmap/stage2/checkpoints/last/pretrained_model outputs/<name>/pretrained_model
```

The `--repo-id` is only a name for the local dataset: nothing is pushed to the Hugging Face Hub. pi0's tokenizer
(PaliGemma) is gated, so the Modal secret `huggingface` must hold a token whose account accepted its licence.
`infra/modal_train.py`'s docstring has every option (fine-tuning from a checkpoint, held-out evaluation, cost cap);
`scripts/show_train_curve.py` plots a run's loss.

The Diffusion Policy trains with its own scripts: [diffusion_policy/README.md](../diffusion_policy/README.md).

## 3. Offline evaluation

```bash
python scripts/05_eval_open_loop.py --checkpoint outputs/<name>/pretrained_model --repo-id local/iphumi-<dataset> \
    --root data/lerobot/<dataset> --episodes <held-out episodes> --out outputs/eval/<name>.csv
```

Each model plans from held-out demos and the plan is compared with what the hand did over the rows the robot would
play. The other analyses (smoothness, speed copying, grasp height, depth quality) are listed in
[docs/evaluation.md](evaluation.md).

## Tests

```bash
cd training && pytest
```

Tests that need a dataset under `data/lerobot/` or a checkpoint under `outputs/` skip themselves when it is absent.
