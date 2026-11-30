#!/usr/bin/env bash
# Stages 1-3: raw iPhUMI recordings -> replay_buffer_<dataset>.zarr.zip (the input of 02_convert.py).
# Runs iPhUMI's three processing scripts in the "iphumi" conda env (Python 3.10), so it works from any env.
#
# Usage:  scripts/01_process_iphumi.sh <export_dir> <out_dir> <session_id> [dataset_name]
#   export_dir    folder with the raw recordings: demos AND the gripper-cal recordings they point to
#   out_dir       folder the finished zarr is copied to (created if missing), e.g. data/zarr
#   session_id    Session ID set in the app, e.g. 11-4---test
#   dataset_name  name of the output dataset session (default: session_id)
# Redo all three steps (demos, session, zarr) from scratch:  OVERWRITE=true scripts/01_process_iphumi.sh ...
set -euo pipefail

if [ $# -lt 3 ]; then sed -n '2,10p' "$0"; exit 1; fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXPORT_DIR="$(cd "$1" && pwd)"
mkdir -p "$2"
OUT_DIR="$(cd "$2" && pwd)"
SESSIONS="$3"
DATASET="${4:-$3}"
case "$DATASET" in *,*) echo "Several sessions given: pass a dataset_name as the 4th argument."; exit 1;; esac
SESSION_LIST="['$(printf '%s' "$SESSIONS" | sed "s/,/','/g")']"
OVERWRITE="${OVERWRITE:-false}"
DP="$REPO/../third_party/iPhUMI/python_package/iphumi/demonstration_processing"
PY="conda run -n iphumi --no-capture-output python"
DEMOS_DIR="$REPO/data/iphumi/demonstrations"   # processed demos (iPhUMI's default: tmp_demonstrations/)
SESSIONS_DIR="$REPO/data/iphumi/sessions"      # dataset sessions + zarr (iPhUMI's default: tmp_sessions/)
mkdir -p "$DEMOS_DIR" "$SESSIONS_DIR"

cd "$DP"   # iPhUMI's configs point to calibration/ and config/ relative to this folder

# 1. copy recordings, attach our gripper calibration, detect tags, gripper width, align to 60 Hz, label, visualize
$PY process_demos_iphone.py \
    filters.session_name="$SESSION_LIST" \
    group.iphone_dir="$EXPORT_DIR" \
    demonstrations_dir="$DEMOS_DIR" \
    group.gripper_calibration="$REPO/configs/gripper_calibration.yaml" \
    'skip_stages=[visualize]' \
    label.task_extraction.visualize=false \
    overwrite="$OVERWRITE"

# 2. collect the processed demos into one dataset session (symlinks in sessions/<dataset>/demos)
$PY create_session_iphone.py \
    demonstrations_dir="$DEMOS_DIR" \
    sessions_dir="$SESSIONS_DIR" \
    input_session_filters="$SESSION_LIST" \
    output_session_name="$DATASET" \
    overwrite="$OVERWRITE"

# 3. build the zarr: with depth, RGB at 448x448
$PY build_umi_dataset_iphone.py \
    session_dir="$SESSIONS_DIR/$DATASET" \
    replay_buffer.include_depth=true \
    +replay_buffer.out_res_rgb=448 \
    overwrite="$OVERWRITE"

# link (not copy) the zarr into out_dir, so a large dataset isn't stored twice
ln -sf "$SESSIONS_DIR/$DATASET/replay_buffer_$DATASET.zarr.zip" "$OUT_DIR/"
echo
echo "zarr:      $OUT_DIR/replay_buffer_$DATASET.zarr.zip"
echo "demos dir: $SESSIONS_DIR/$DATASET/demos"
