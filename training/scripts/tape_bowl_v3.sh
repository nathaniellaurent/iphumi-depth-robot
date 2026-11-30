#!/usr/bin/env bash
# Tape-bowl v2 (115 demos, four sessions): from raw recordings to a running Modal job.
#
#   scripts/tape_bowl_v3.sh prepare   process -> convert -> stats -> 6-step smoke test (with held-out eval)
#   scripts/tape_bowl_v3.sh train     upload the dataset to the Modal volume and start training, cost-capped
#
# Run from the vla conda env (the VS Code tasks in .vscode/tasks.json do that). Everything printed is also
# written to outputs/logs/tape_bowl_v3_<step>.log. Override the cap with MAX_COST=<dollars>.
set -euo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
cd "$(dirname "$SELF")/.."

# Modal runs under your active profile (set MODAL_PROFILE=<name> to pick another).
command -v conda >/dev/null || export PATH="$PATH:$HOME/miniconda3/condabin"  # 01_process_iphumi.sh calls conda

NAME=tape-bowl-v3
REPO_ID=local/iphumi-$NAME
SESSIONS="${SESSIONS:-}"  # the 6 recording sessions, comma-separated: the Session IDs set in the iPhUMI app
MAX_COST=${MAX_COST:-33}

step=${1:-}
case "$step" in prepare|train) ;; *) sed -n '2,8p' "$SELF"; exit 1;; esac
mkdir -p outputs/logs
exec > >(tee "outputs/logs/tape_bowl_v3_$step.log") 2>&1
echo "[$(date '+%H:%M:%S')] tape_bowl_v3.sh $step  (python: $(command -v python))"

if [[ "$step" == prepare ]]; then
  [[ -n "$SESSIONS" ]] || { echo "Set SESSIONS=<id>,<id>,... (the Session IDs of the recordings in data/raw/tape-bowl)"; exit 1; }
  echo "[$(date '+%H:%M:%S')] == 1/4 iPhUMI processing: $SESSIONS =="
  OVERWRITE=true scripts/01_process_iphumi.sh data/raw/tape-bowl data/zarr "$SESSIONS" "$NAME"

  echo "[$(date '+%H:%M:%S')] == 2/4 convert to a LeRobot dataset =="
  python scripts/02_convert.py --zarr "data/zarr/replay_buffer_$NAME.zarr.zip" --out "data/lerobot/$NAME" \
      --repo-id "$REPO_ID" --demos-dir "data/iphumi/sessions/$NAME/demos" --overwrite

  echo "[$(date '+%H:%M:%S')] == 3/4 relative-action statistics =="
  python scripts/03_compute_stats.py --root "data/lerobot/$NAME" --chunk-size 32

  echo "[$(date '+%H:%M:%S')] == 4/4 smoke test: 6 training steps, eval loss at steps 3 and 6 =="
  STEPS=6 OUTPUT_DIR="outputs/smoke_${NAME}_$(date +%m%d_%H%M%S)" scripts/04_train.sh "$REPO_ID" "data/lerobot/$NAME" \
      --dataset.eval_split=0.1 --eval_steps=3 --max_eval_samples=8 --save_checkpoint=false

  echo "[$(date '+%H:%M:%S')] PREPARE DONE"
else
  echo "[$(date '+%H:%M:%S')] == upload data/lerobot/$NAME to the Modal volume (profile ${MODAL_PROFILE:-active}) =="
  modal volume put --force iphumi "data/lerobot/$NAME" "/data/lerobot/$NAME"
  echo "[$(date '+%H:%M:%S')] UPLOAD DONE"

  echo "[$(date '+%H:%M:%S')] == start training, cost cap \$$MAX_COST =="
  modal run --detach infra/modal_train.py --repo-id "$REPO_ID" --dataset "$NAME" \
      --stage1-steps 3000 --stage2-steps 15000 --batch-size 32 --save-freq 2500 --log-freq 50 --eval-steps 1000 \
      --max-cost "$MAX_COST"
fi
