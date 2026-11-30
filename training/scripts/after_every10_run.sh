#!/usr/bin/env bash
# When the tape-bowl-v3-slow033-every10 runs finish on Modal: download each final checkpoint and evaluate it open loop
# on the held-out demos (every 10th recording), at real speed (episodes 218-239) and at 0.33x (episodes 196-217),
# then check the smoothness of its chunks at real speed.
#
#   scripts/after_every10_run.sh <none|pointmap>:<app id> [<none|pointmap>:<app id> ...] [--dry-run]
#
# Run from the repo root. Handles the runs one after the other: waits (polling every 5 min) until a run's app is
# stopped, then downloads and evaluates it. A run without its step-30000 checkpoint (stopped at the cost cap) is
# skipped. --dry-run checks everything it can and downloads/evaluates nothing.
set -uo pipefail
DRY=
RUNS=()
for x in "$@"; do
  if [ "$x" = --dry-run ]; then DRY=1; else RUNS+=("$x"); fi
done
[ ${#RUNS[@]} -gt 0 ] || { sed -n '2,10p' "$0"; exit 1; }
# Modal runs under your active profile (set MODAL_PROFILE=<name> to pick another).
M="conda run -n vla --no-capture-output modal"
PY="conda run -n vla --no-capture-output python"
DATASET=tape-bowl-v3-slow033-every10
ROOT=data/lerobot/$DATASET
REPO=local/iphumi-$DATASET
EP_1X=$(seq 218 239)
EP_SLOW=$(seq 196 217)
say() { echo "[$(date +%H:%M:%S)] $*"; }

for run in "${RUNS[@]}"; do
  MODE=${run%%:*} APP=${run#*:}
  [[ "$MODE" == none || "$MODE" == pointmap ]] && [[ "$APP" == ap-* ]] || { say "bad argument $run"; exit 1; }
  for f in outputs/eval/every10_${MODE}_030000_heldout_1x.csv outputs/eval/every10_${MODE}_030000_heldout_033x.csv \
           outputs/eval/every10_${MODE}_030000_smoothness_1x.csv; do
    [ -e "$f" ] && { say "$f already exists: not overwriting, stopping"; exit 3; }
  done
done

status=0
start=$(date +%s)
for run in "${RUNS[@]}"; do
  MODE=${run%%:*} APP=${run#*:}
  CK=/runs/${DATASET}_${MODE}/stage2/checkpoints/030000
  LOCAL=outputs/ckpt_every10_${MODE}_030000
  NAME=every10_${MODE}_030000

  # 1. wait for the run's app to stop
  while :; do
    state=$($M app list --json 2>/dev/null | python3 -c "import json,sys; print(next((a['state'] for a in json.load(sys.stdin) if a['app_id']=='$APP'), 'missing'))")
    say "$MODE app $APP: $state"
    [ "$state" = stopped ] && break
    [ -n "$DRY" ] && { say "dry run: would keep waiting (or skip $MODE if the app is missing)"; break; }
    # Modal drops finished apps from its list (and the list can come back empty when the network drops): when the
    # app is not listed, the run is done only if its final checkpoint is on the volume; otherwise keep waiting.
    if [ "$state" = missing ] || [ -z "$state" ]; then
      if $M volume ls iphumi "$CK/pretrained_model_ema" 2>/dev/null | grep -q model.safetensors; then
        say "$MODE app not listed but its step-30000 checkpoint is on the volume: treating it as finished"; break
      fi
    fi
    [ $(( $(date +%s) - start )) -gt $(( 30 * 3600 )) ] && { say "waited 30 h, stopping"; exit 5; }
    sleep 300
  done

  # 2. the final checkpoint must exist (averaged and live weights)
  missing=
  for d in pretrained_model_ema pretrained_model; do
    $M volume ls iphumi "$CK/$d" 2>/dev/null | grep -q model.safetensors || missing="$missing $d"
  done
  if [ -n "$missing" ]; then
    say "no$missing in $CK on the volume (cost cap?): $MODE not evaluated. Checkpoints there:"
    $M volume ls iphumi /runs/${DATASET}_${MODE}/stage2/checkpoints 2>/dev/null
    status=2
    [ -n "$DRY" ] || continue
  fi

  EVAL_1X="$PY scripts/05_eval_open_loop.py --checkpoint $LOCAL/pretrained_model --repo-id $REPO --root $ROOT --episodes $(echo $EP_1X) --seed 0 --out outputs/eval/${NAME}_heldout_1x.csv"
  EVAL_SLOW="$PY scripts/05_eval_open_loop.py --checkpoint $LOCAL/pretrained_model --repo-id $REPO --root $ROOT --episodes $(echo $EP_SLOW) --seed 0 --out outputs/eval/${NAME}_heldout_033x.csv"
  SMOOTH="$PY scripts/09_eval_smoothness.py --checkpoint $NAME $LOCAL/pretrained_model --repo-id $REPO --root $ROOT --episodes $(echo $EP_1X) --denoise-steps 10 32 --seed 0 --out outputs/eval/${NAME}_smoothness_1x.csv"
  if [ -n "$DRY" ]; then
    say "dry run: would download $CK/{pretrained_model,pretrained_model_ema} to $LOCAL/"
    say "dry run: would run: $EVAL_1X"
    say "dry run: would run: $EVAL_SLOW"
    say "dry run: would run: $SMOOTH"
    continue
  fi

  # 3. download the final checkpoint: pretrained_model and pretrained_model_ema side by side
  mkdir -p "$LOCAL"
  for d in pretrained_model pretrained_model_ema; do
    [ -e "$LOCAL/$d" ] || $M volume get iphumi "$CK/$d" "$LOCAL/" || { say "download of $d failed"; status=6; continue 2; }
    [ -f "$LOCAL/$d/model.safetensors" ] || { say "$LOCAL/$d/model.safetensors missing after download"; status=6; continue 2; }
  done
  say "downloaded to $LOCAL ($(du -sh "$LOCAL" | cut -f1))"

  # 4. open-loop evals and smoothness (the averaged weights: from_pretrained picks pretrained_model_ema beside it)
  for job in "heldout_1x:$EVAL_1X" "heldout_033x:$EVAL_SLOW" "smoothness_1x:$SMOOTH"; do
    tag=${job%%:*} cmd=${job#*:}
    log=outputs/logs/${NAME}_${tag}.log
    say "$MODE $tag start, log $log"
    $cmd > "$log" 2>&1
    rc=$?
    say "$MODE $tag exit $rc; last lines:"
    tail -20 "$log"
    [ $rc -eq 0 ] || status=7
  done
done
exit $status
