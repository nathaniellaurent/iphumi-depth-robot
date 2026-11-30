#!/usr/bin/env bash
# When a per-row + EMA base run (tape-bowl-v3-rowema) finishes on Modal: launch its slow-mix fine-tune, download
# the final checkpoint and run the open-loop eval on the held-out episodes 196-217.
#
#   scripts/after_rowema_run.sh <none|pointmap> <base app id> <fine-tune max cost $> [--dry-run]
#
# Run from the repo root. Waits (polling every 5 min) until the base app is stopped. Launches nothing if the run's
# 030000 checkpoint is missing (a cost-capped run). --dry-run checks everything it can and launches/downloads nothing.
set -uo pipefail
MODE=$1 APP=$2 CAP=$3 DRY=${4:-}
# Modal runs under your active profile (set MODAL_PROFILE=<name> to pick another).
M="conda run -n vla --no-capture-output modal"
CK=/runs/tape-bowl-v3-rowema_${MODE}/stage2/checkpoints/030000
LOCAL=outputs/ckpt_rowema_${MODE}_030000
OUT=outputs/eval/unseen_rowema_${MODE}_030000.csv
EVAL_LOG=outputs/logs/open_loop_unseen_rowema_${MODE}_030000.log
FT_LOG=outputs/logs/slowft_${MODE}_train.log
EPISODES=$(seq 196 217)
say() { echo "[$(date +%H:%M:%S)] $*"; }

for f in "$OUT" "$EVAL_LOG" "$FT_LOG"; do
  [ -e "$f" ] && { say "$f already exists: not overwriting, stopping"; exit 3; }
done

# 1. wait for the base run's app to stop
deadline=$(( $(date +%s) + 20 * 3600 ))
while :; do
  state=$($M app list --json 2>/dev/null | python -c "import json,sys; print(next((a['state'] for a in json.load(sys.stdin) if a['app_id']=='$APP'), 'missing'))")
  say "base app $APP: $state"
  [ "$state" = stopped ] && break
  [ "$state" = missing ] && { say "app not listed, stopping"; exit 4; }
  [ -n "$DRY" ] && { say "dry run: would keep waiting"; break; }
  [ $(date +%s) -gt $deadline ] && { say "waited 20 h, stopping"; exit 5; }
  sleep 300
done

# 2. the final checkpoint must exist (averaged and live weights)
for d in pretrained_model_ema pretrained_model; do
  if ! $M volume ls iphumi "$CK/$d" 2>/dev/null | grep -q model.safetensors; then
    say "no $CK/$d/model.safetensors on the volume: fine-tune NOT launched, no eval"
    [ -n "$DRY" ] && break || exit 2
  fi
done

# 3. launch the slow-mix fine-tune (detached on Modal; its log streams to $FT_LOG)
FT_CMD="$M run --detach infra/modal_train.py --repo-id local/iphumi-tape-bowl-v3-slow --dataset tape-bowl-v3-slow \
--depth-mode $MODE --init-from /vol$CK/pretrained_model_ema --stage2-steps 8000 --batch-size 32 --save-freq 2000 \
--log-freq 50 --eval-split 0.07 --eval-steps 1000 --ema-type warmup --action-scaling per_row_q01_q99 --max-cost $CAP"
if [ -n "$DRY" ]; then
  say "dry run: would launch: $FT_CMD"
else
  nohup caffeinate -i $FT_CMD > "$FT_LOG" 2>&1 &
  say "fine-tune launched (local pid $!), log $FT_LOG"
fi

# 4. download the final checkpoint: pretrained_model and pretrained_model_ema side by side
if [ -n "$DRY" ]; then
  say "dry run: would download $CK/{pretrained_model,pretrained_model_ema} to $LOCAL/"
  say "dry run: would run: python scripts/05_eval_open_loop.py --checkpoint $LOCAL/pretrained_model ... --out $OUT"
  exit 0
fi
mkdir -p "$LOCAL"
for d in pretrained_model pretrained_model_ema; do
  [ -e "$LOCAL/$d" ] || $M volume get iphumi "$CK/$d" "$LOCAL/" || { say "download of $d failed"; exit 6; }
  [ -f "$LOCAL/$d/model.safetensors" ] || { say "$LOCAL/$d/model.safetensors missing after download"; exit 6; }
done
say "downloaded to $LOCAL ($(du -sh "$LOCAL" | cut -f1))"

# 5. open-loop eval (the averaged weights: from_pretrained picks pretrained_model_ema beside pretrained_model)
say "eval start"
conda run -n vla --no-capture-output python scripts/05_eval_open_loop.py --checkpoint "$LOCAL/pretrained_model" \
  --repo-id local/iphumi-tape-bowl-v3 --root data/lerobot/tape-bowl-v3 --episodes $EPISODES --seed 0 \
  --out "$OUT" > "$EVAL_LOG" 2>&1
rc=$?
say "eval exit $rc; last lines of $EVAL_LOG:"
tail -25 "$EVAL_LOG"
grep -o 'ap-[A-Za-z0-9]*' "$FT_LOG" | head -1 | sed 's/^/fine-tune app: /'
exit $rc
