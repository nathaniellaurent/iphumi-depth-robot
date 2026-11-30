#!/usr/bin/env bash
# Train Evo-1 (+ optional depth) or pi0 on a LeRobot dataset made by 02_convert.py + 03_compute_stats.py.
#
# Usage:
#   scripts/04_train.sh <repo_id> <dataset_root> [extra lerobot-train flags...]
#
# Examples:
#   scripts/04_train.sh local/iphumi-test-task-1 data/lerobot/test-task-1
#   STEPS=20000 BATCH_SIZE=16 LOG_FREQ=100 scripts/04_train.sh local/iphumi-task1 data/lerobot/task1
#   STAGE=stage2 INIT_FROM=outputs/task1_none_stage1/checkpoints/last/pretrained_model scripts/04_train.sh ...
#   resume a stopped run: add  --resume=true --config_path=<OUTPUT_DIR>/checkpoints/last/pretrained_model/train_config.json
#   EMA_TYPE=warmup ACTION_SCALING=per_row_q01_q99 scripts/04_train.sh ...   (averaged weights, per-row action scaling)
#   STATE_SCALING=q01_q99 scripts/04_train.sh ...   (state scaled by its 1st / 99th percentiles, clipped)
#   POLICY=pi0_iphumi STEPS=30000 BATCH_SIZE=32 scripts/04_train.sh ...   (pi0 from its base weights, one stage; DEPTH_MODE=pointmap works too)
#   MOTION_NOISE=true scripts/04_train.sh ...   (training only: the state's one-step motion zeroed or rescaled;
#       Evo-1 and pi0; its settings: --policy.motion_noise_p_zero / _scale_min / _scale_max)
#
# Any CAPS variable below can be overridden from the environment (e.g. DEVICE=cpu).
# Extra flags after <dataset_root> are passed straight to lerobot-train.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  sed -n '2,19p' "$0"; exit 1
fi
REPO_ID=$1
DATASET_ROOT=$2
shift 2

# Mac -> mps without flash-attn; Linux GPU box (Modal) -> cuda with flash-attn
if [[ "$(uname)" == "Darwin" ]]; then DEFAULT_DEVICE=mps; DEFAULT_FLASH=false
else DEFAULT_DEVICE=cuda; DEFAULT_FLASH=true; fi

# model / experiment
POLICY=${POLICY:-evo1_depth}            # evo1_depth | pi0_iphumi (its own block below; ignores STAGE)
DEPTH_MODE=${DEPTH_MODE:-none}          # none (RGB only) | pointmap
STAGE=${STAGE:-stage1}                  # stage1 (VLM frozen) | stage2 (full fine-tune)
INIT_FROM=${INIT_FROM:-}                # checkpoint to start from (stage 2 = stage 1's last/pretrained_model)
DEVICE=${DEVICE:-$DEFAULT_DEVICE}
USE_FLASH_ATTN=${USE_FLASH_ATTN:-$DEFAULT_FLASH}
# average of the weights over training (lerobot's --ema.type): warmup | constant | power; empty = off.
# Checkpoints then hold the averaged weights in pretrained_model_ema/ next to pretrained_model/ (live weights).
EMA_TYPE=${EMA_TYPE:-}
ACTION_SCALING=${ACTION_SCALING:-}      # pooled_minmax | per_row_q01_q99; empty = the config's default
STATE_SCALING=${STATE_SCALING:-}        # min_max | q01_q99; empty = the config's default
MOTION_NOISE=${MOTION_NOISE:-}          # true = training-only motion noise on the state; empty = off
NOISE_ARGS=()
if [[ -n "$MOTION_NOISE" ]]; then NOISE_ARGS=(--policy.motion_noise="$MOTION_NOISE"); fi

# action format (matches the converter: 10-D pose, 20 Hz)
CHUNK_SIZE=${CHUNK_SIZE:-32}
N_ACTION_STEPS=${N_ACTION_STEPS:-16}
STATE_DIM=${STATE_DIM:-10}
ACTION_DIM=${ACTION_DIM:-10}

# training loop (defaults = smoke test; override for real runs)
BATCH_SIZE=${BATCH_SIZE:-2}
STEPS=${STEPS:-10}
LOG_FREQ=${LOG_FREQ:-1}
if [[ "$POLICY" == pi0_iphumi ]]; then
  PI0_RUN=_pi0; if [[ "$DEPTH_MODE" != none ]]; then PI0_RUN=_pi0_$DEPTH_MODE; fi
  OUTPUT_DIR=${OUTPUT_DIR:-outputs/$(basename "$DATASET_ROOT")$PI0_RUN}
fi
OUTPUT_DIR=${OUTPUT_DIR:-outputs/$(basename "$DATASET_ROOT")_${DEPTH_MODE}_${STAGE}}
SAVE_FREQ=${SAVE_FREQ:-5000}            # checkpoint every N steps (+ always at the end)

# depth modes need the camera calibration that 02_convert.py saved next to the dataset
DEPTH_ARGS=()
if [[ "$DEPTH_MODE" != "none" ]]; then
  # line 1: median fx,fy,cx,cy   line 2: tcp_pose_in_arkit_frame   line 3: fx,fy,cx,cy of every episode's recording
  CALIB=$(python - "$DATASET_ROOT/meta/iphumi.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
if "demo_by_episode" not in s:
    sys.exit(f"{sys.argv[1]} has no demo_by_episode: rewrite it with 02_convert.py --sidecar-only (same options as the conversion)")
fxfycxcy = lambda K: [K[0][0], K[1][1], K[0][2], K[1][2]]
d = lambda v: json.dumps(v).replace(" ", "")
print(d(fxfycxcy(s["K_depth"])))
print(d([x for r in s["tcp_pose_in_arkit_frame"] for x in r]))
print(d([fxfycxcy(s["K_depth_by_demo"][n]) for n in s["demo_by_episode"]]))
PY
)
  DEPTH_ARGS=(--policy.depth_intrinsics="$(sed -n 1p <<< "$CALIB")" --policy.tcp_pose_in_arkit_frame="$(sed -n 2p <<< "$CALIB")"
              --policy.depth_intrinsics_by_episode="$(sed -n 3p <<< "$CALIB")")
fi

# pi0: every weight trained, in bfloat16 with gradient checkpointing, from the pi0 base; pi0's own optimizer and
# learning-rate schedule (AdamW, 2.5e-5 after a warm-up, cosine down to 2.5e-6, gradients clipped to 1).
# State and action dims stay padded to pi0's 32. Images get colour changes only: the camera rides on the gripper,
# so shifting or rotating the picture would show a gripper motion the actions do not have.
# DEPTH_MODE=pointmap: the depth as Evo-1 uses it (src/lerobot_policy_pi0_iphumi/modeling_pi0_iphumi.py).
if [[ "$POLICY" == pi0_iphumi ]]; then
  if [[ -n "$EMA_TYPE$ACTION_SCALING$STATE_SCALING" ]]; then
    echo "POLICY=pi0_iphumi takes no EMA_TYPE, ACTION_SCALING or STATE_SCALING (it always scales per row / by q01-q99)" >&2
    exit 1
  fi
  PI0_BASE=${PI0_BASE:-lerobot/pi0_base}
  NUM_WORKERS=${NUM_WORKERS:-8}
  if [[ -n "$INIT_FROM" ]]; then PI0_SRC=(--policy.path="$INIT_FROM")
  else PI0_SRC=(--policy.type=pi0_iphumi --policy.pretrained_path="$PI0_BASE"); fi
  PI0_DEPTH_ARGS=()
  if [[ "$DEPTH_MODE" != none ]]; then PI0_DEPTH_ARGS=(--policy.depth_mode="$DEPTH_MODE" "${DEPTH_ARGS[@]}"); fi
  IMAGE_TRANSFORMS='{"brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.8, 1.2]}},
    "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.2]}},
    "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.5, 1.5]}},
    "hue": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"hue": [-0.05, 0.05]}},
    "sharpness": {"weight": 1.0, "type": "SharpnessJitter", "kwargs": {"sharpness": [0.5, 1.5]}}}'
  exec lerobot-train \
    "${PI0_SRC[@]}" \
    --policy.dtype=bfloat16 \
    --policy.gradient_checkpointing=true \
    --policy.chunk_size="$CHUNK_SIZE" \
    --policy.n_action_steps="$N_ACTION_STEPS" \
    --policy.push_to_hub=false \
    --policy.device="$DEVICE" \
    --dataset.repo_id="$REPO_ID" \
    --dataset.root="$DATASET_ROOT" \
    --dataset.depth_output_unit=m \
    --dataset.image_transforms.enable=true \
    --dataset.image_transforms.tfs="$IMAGE_TRANSFORMS" \
    --num_workers="$NUM_WORKERS" \
    --batch_size="$BATCH_SIZE" \
    --steps="$STEPS" \
    --log_freq="$LOG_FREQ" \
    --save_freq="$SAVE_FREQ" \
    --output_dir="$OUTPUT_DIR" \
    ${PI0_DEPTH_ARGS[@]+"${PI0_DEPTH_ARGS[@]}"} \
    ${NOISE_ARGS[@]+"${NOISE_ARGS[@]}"} \
    "$@"
fi

# LeRobot refuses --policy.type and --policy.path together: fresh model -> type, from a checkpoint -> path
if [[ -n "$INIT_FROM" ]]; then POLICY_SRC=(--policy.path="$INIT_FROM")
else POLICY_SRC=(--policy.type=evo1_depth); fi

OPTIONAL_ARGS=()
if [[ -n "$EMA_TYPE" ]]; then OPTIONAL_ARGS+=(--ema.type="$EMA_TYPE"); fi
if [[ -n "$ACTION_SCALING" ]]; then OPTIONAL_ARGS+=(--policy.action_scaling="$ACTION_SCALING"); fi
if [[ -n "$STATE_SCALING" ]]; then OPTIONAL_ARGS+=(--policy.state_scaling="$STATE_SCALING"); fi

lerobot-train \
  "${POLICY_SRC[@]}" \
  --policy.depth_mode="$DEPTH_MODE" \
  --policy.training_stage="$STAGE" \
  --policy.chunk_size="$CHUNK_SIZE" \
  --policy.n_action_steps="$N_ACTION_STEPS" \
  --policy.max_state_dim="$STATE_DIM" \
  --policy.max_action_dim="$ACTION_DIM" \
  --policy.use_flash_attn="$USE_FLASH_ATTN" \
  --policy.push_to_hub=false \
  --policy.device="$DEVICE" \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.depth_output_unit=m \
  --batch_size="$BATCH_SIZE" \
  --steps="$STEPS" \
  --log_freq="$LOG_FREQ" \
  --save_freq="$SAVE_FREQ" \
  --output_dir="$OUTPUT_DIR" \
  ${DEPTH_ARGS[@]+"${DEPTH_ARGS[@]}"} \
  ${OPTIONAL_ARGS[@]+"${OPTIONAL_ARGS[@]}"} \
  ${NOISE_ARGS[@]+"${NOISE_ARGS[@]}"} \
  "$@"