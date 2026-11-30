#!/usr/bin/env bash
# When a slow-mix fine-tune (tape-bowl-v3-slow_<mode>_finetune) finishes on Modal: download its final checkpoint and
# run the open-loop eval on the held-out episodes 196-217 (the same eval as the base runs).
#
#   scripts/after_slowft_run.sh <none|pointmap> [--dry-run]
#
# Run from the repo root. Reads the fine-tune's app id from outputs/logs/slowft_<mode>_train.log (waiting for that
# log to appear if the fine-tune has not been launched yet), then polls every 5 min until the app is stopped.
set -uo pipefail
MODE=$1 DRY=${2:-}
# Modal runs under your active profile (set MODAL_PROFILE=<name> to pick another).
M="conda run -n vla --no-capture-output modal"
CK=/runs/tape-bowl-v3-slow_${MODE}_finetune/stage2/checkpoints/008000
LOCAL=outputs/ckpt_slowft_${MODE}_008000
OUT=outputs/eval/unseen_slowft_${MODE}_008000.csv
EVAL_LOG=outputs/logs/open_loop_unseen_slowft_${MODE}_008000.log
FT_LOG=outputs/logs/slowft_${MODE}_train.log
EPISODES=$(seq 196 217)
say() { echo "[$(date +%H:%M:%S)] $*"; }

for f in "$OUT" "$EVAL_LOG"; do
  [ -e "$f" ] && { say "$f already exists: not overwriting, stopping"; exit 3; }
done

deadline=$(( $(date +%s) + 24 * 3600 ))
APP=""
while :; do
  [ -z "$APP" ] && [ -f "$FT_LOG" ] && APP=$(grep -o 'ap-[A-Za-z0-9]\{22\}' "$FT_LOG" | head -1)
  if [ -z "$APP" ]; then
    say "no fine-tune app id in $FT_LOG yet"
  else
    state=$($M app list --json 2>/dev/null | python -c "import json,sys; print(next((a['state'] for a in json.load(sys.stdin) if a['app_id']=='$APP'), 'missing'))" 2>/dev/null || echo unknown)
    say "fine-tune app $APP: $state"
    [ "$state" = stopped ] && break
  fi
  [ -n "$DRY" ] && { say "dry run: would keep waiting"; break; }
  [ $(date +%s) -gt $deadline ] && { say "waited 24 h, stopping"; exit 5; }
  sleep 300
done

for d in pretrained_model_ema pretrained_model; do
  if ! $M volume ls iphumi "$CK/$d" 2>/dev/null | grep -q model.safetensors; then
    say "no $CK/$d/model.safetensors on the volume (cost cap hit before step 8000?): no eval"
    [ -n "$DRY" ] && break || exit 2
  fi
done
if [ -n "$DRY" ]; then
  say "dry run: would download $CK/{pretrained_model,pretrained_model_ema} to $LOCAL/ and eval to $OUT"
  exit 0
fi

mkdir -p "$LOCAL"
for d in pretrained_model pretrained_model_ema; do
  [ -e "$LOCAL/$d" ] || $M volume get iphumi "$CK/$d" "$LOCAL/" || { say "download of $d failed"; exit 6; }
  [ -f "$LOCAL/$d/model.safetensors" ] || { say "$LOCAL/$d/model.safetensors missing after download"; exit 6; }
done
say "downloaded to $LOCAL ($(du -sh "$LOCAL" | cut -f1))"

say "eval start"
conda run -n vla --no-capture-output python scripts/05_eval_open_loop.py --checkpoint "$LOCAL/pretrained_model" \
  --repo-id local/iphumi-tape-bowl-v3 --root data/lerobot/tape-bowl-v3 --episodes $EPISODES --seed 0 \
  --out "$OUT" > "$EVAL_LOG" 2>&1
rc=$?
say "eval exit $rc; summary from $EVAL_LOG:"
grep -A14 "^956 anchors" "$EVAL_LOG" | head -16
exit $rc
