#!/usr/bin/env bash
# Runs the analyze stage of scripts/10_rollout_close_height.py once per run group, each with the policy that actually
# ran as "what ran" (validation against the logged chunks) and as the reference of the paired comparison. Each group
# gets its own folder of links to the saved inputs and predictions (the analyze stage reads and writes in one folder).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
R=outputs/eval/grasp_height/replay
S10=scripts/10_rollout_close_height.py
EARLY="170659 170814 170934 171123 171219"
LATE="234558 234652 234740 234819 234858 234931 235016 235208"
DEPTH="204412 204455 204547 204624 204705 204939 205031 205129 205152 205240 205255 205341 205440 205507 205538 205634 225136 225230 225311 230013 230133 230231 230340 230419 230545 230714 230910 231238 231319 231353 231439 231536 231652 231813 232017 232116 232250 232345 232437 232535 232644 232815 232936 233026 233106 233218 233332 233516 233543 233651 233750 233840 234059"

link_group() {  # folder, runs...
  local d=$R/$1; shift
  mkdir -p "$d"
  ln -sf ../../../rollout_close_height/table_height_from_depth.csv "$d/"
  for s in "$@"; do
    for f in "$R"/inputs_"$s".npz "$R"/pred_*_"$s".npz; do
      [ -e "$f" ] && ln -sf "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$d/"
    done
  done
}

link_group an_early $EARLY
"$PY" $S10 analyze --out $R/an_early --runs $EARLY --reference old15k --validate old15k_logged old30k_logged \
  --models old15k=old15k_off old30k=old30k_off new=new_off slowft=slowft_off dp=dp_dup_off

link_group an_late $LATE
"$PY" $S10 analyze --out $R/an_late --runs $LATE --reference old30k32 --validate old30k32_logged old30k_logged \
  --models old30k32=old30k32_off new32=new32_off slowft32=slowft32_off old30k=old30k_off new=new_off slowft=slowft_off dp=dp_dup_off

link_group an_depth $DEPTH
MODELS="depth15k=depth15k_off newdepth=newdepth_off"
[ -n "$(ls $R/pred_slowftdepth_off_*.npz 2>/dev/null)" ] && MODELS="$MODELS slowftdepth=slowftdepth_off"
"$PY" $S10 analyze --out $R/an_depth --runs $DEPTH --reference depth15k --validate depth15k_logged depth15k32_logged depth15k64_logged \
  --models $MODELS
