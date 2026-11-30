#!/usr/bin/env bash
# Replays the policies that were missing from the rollout replay (scripts/10_rollout_close_height.py), on the same
# saved robot observations, one pass at a time on one GPU. Writes pred_*.npz next to the inputs in OUT.
#   rgb32     late RGB runs (23:45-23:52) at the 32 denoise steps they ran with: old RGB 30k with the logged guidance
#             (validation), and old RGB 30k / new RGB 30k / RGB slow fine-tune without guidance (comparison)
#   depthval  depth 15k with the logged guidance at each run's own denoise steps (validation)
#   depthcmp  depth 15k, new depth 30k and, if present, the depth slow fine-tune, without guidance, 10 steps
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=outputs/eval/grasp_height/replay
S10=scripts/10_rollout_close_height.py
LATE_RGB="234558 234652 234740 234819 234858 234931 235016 235208"
DEPTH10_SECOND="204412 204455 204547 204624 204705 204939 205031 205129 205152 205240 205255 205341 205440 205507 205538 205634"
DEPTH10_FIRST="225136 225230 225311 230013 230133 230231 230340 230419 230545 230714 230910 231238 231319 231353 231439 231536 231652 231813"
DEPTH32="232017 232116 232250 232345 232437 232535 232644 232815 232936 233026 233106 233218 233332 233516 233543 233651 234059"
DEPTH64="233750 233840"
SEEDS=${SEEDS:-0 1 2}

evo1() { "$PY" "$S10" evo1 --out "$OUT" "$@"; }

case "${1:-all}" in
  rgb32)
    evo1 --checkpoint outputs/ckpt_v3_none_030000/pretrained_model --name old30k32 --runs $LATE_RGB --rtc logged off --denoise-steps 32 --seeds $SEEDS
    evo1 --checkpoint outputs/ckpt_rowema_none_030000/pretrained_model --name new32 --runs $LATE_RGB --rtc off --denoise-steps 32 --seeds $SEEDS
    evo1 --checkpoint outputs/ckpt_slowft_none_008000/pretrained_model --name slowft32 --runs $LATE_RGB --rtc off --denoise-steps 32 --seeds $SEEDS
    ;;
  depthval)  # every second-phone run; a sample of the first-phone runs at 10 and 32 steps; both 64-step runs
    D=outputs/ckpt_v3_pointmap_015000/pretrained_model
    evo1 --checkpoint $D --name depth15k --runs $DEPTH10_SECOND 225136 230231 230545 231238 231536 --rtc logged --denoise-steps 10 --seeds $SEEDS
    evo1 --checkpoint $D --name depth15k32 --runs 232116 232250 233218 233516 --rtc logged --denoise-steps 32 --seeds $SEEDS
    evo1 --checkpoint $D --name depth15k64 --runs $DEPTH64 --rtc logged --denoise-steps 64 --seeds $SEEDS
    ;;
  depthcmp)
    ALL="$DEPTH10_SECOND $DEPTH10_FIRST $DEPTH32 $DEPTH64"
    evo1 --checkpoint outputs/ckpt_v3_pointmap_015000/pretrained_model --name depth15k --runs $ALL --rtc off --denoise-steps 10 --seeds $SEEDS
    evo1 --checkpoint outputs/ckpt_rowema_pointmap_030000/pretrained_model --name newdepth --runs $ALL --rtc off --denoise-steps 10 --seeds $SEEDS
    if [ -d outputs/ckpt_slowft_pointmap_008000/pretrained_model ]; then
      evo1 --checkpoint outputs/ckpt_slowft_pointmap_008000/pretrained_model --name slowftdepth --runs $ALL --rtc off --denoise-steps 10 --seeds $SEEDS
    fi
    ;;
  all)
    "$0" rgb32
    "$0" depthval
    "$0" depthcmp
    ;;
esac
