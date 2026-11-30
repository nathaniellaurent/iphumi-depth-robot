#!/usr/bin/env bash
# Regenerates the portfolio GIFs and MP4 clips from the raw rollout recordings.
# Every crop keeps only the table region: the phone camera on the gripper also sees
# the room and the people sitting at the desk, which must never appear in the clips.
set -euo pipefail

FF=${FFMPEG:-ffmpeg}
REPO=$(cd "$(dirname "$0")/../../training" && pwd)
REC=$REPO/outputs/recordings_page/v
SIM=$REPO/outputs/eval/every10_sim_diag/videos
OUT=$(cd "$(dirname "$0")/.." && pwd)  # docs/: gifs/ (in git) and clips/ (mp4, not in git)
mkdir -p "$OUT/gifs" "$OUT/clips"

# Robot camera frames are 640x496; the bottom 14 px are a status line.
# STRIP: lower band of the picture (table, tape, bowl, fingers only).
STRIP="crop=640:192:0:290"
# NARROW: same band without the left third, for the small grid and the side-by-side clip.
NARROW="crop=480:192:160:290"

PAL="split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
X264=(-c:v libx264 -crf 26 -pix_fmt yuv420p -an -movflags +faststart)

# clip NAME SOURCE START DURATION CROP GIF_WIDTH SPEED
clip() {
  local name=$1 src=$2 ss=$3 dur=$4 crop=$5 w=$6 speed=${7:-1}
  "$FF" -v error -y -ss "$ss" -t "$dur" -i "$src" \
    -vf "$crop,setpts=PTS/$speed" "${X264[@]}" "$OUT/clips/$name.mp4"
  "$FF" -v error -y -ss "$ss" -t "$dur" -i "$src" \
    -vf "$crop,setpts=PTS/$speed,fps=10,scale=$w:-1:flags=lanczos,$PAL" \
    -loop 0 "$OUT/gifs/$name.gif"
}

clip hero                "$REC/200417.mp4" 1.5  7.5  "$STRIP"  480
clip pi0_success_a       "$REC/194916.mp4" 1.5  7.25 "$NARROW" 320
clip pi0_success_b       "$REC/195108.mp4" 3.6  6.0  "$NARROW" 320
clip pi0_success_c       "$REC/195010.mp4" 5.0  6.5  "$NARROW" 320
clip pi0_depth_success   "$REC/211044.mp4" 2.0  7.5  "$NARROW" 320
clip evo1_depth_success  "$REC/182118.mp4" 17.0 12.0 "$STRIP"  480 1.5
clip fail_low_carry      "$REC/194707.mp4" 1.5  7.75 "$STRIP"  480
clip fail_reach_stall    "$REC/195447.mp4" 2.0  7.5  "crop=420:192:220:290" 420
clip fail_missed_grasp   "$REC/194822.mp4" 2.0  6.5  "$STRIP"  480
clip fail_never_released "$REC/195757.mp4" 30.0 12.0 "crop=640:156:0:326" 480 2

# Side by side: Evo-1 depth model trained on 0.33x-speed data (left) vs pi0 (right), 7 s each.
"$FF" -v error -y -ss 51.0 -t 7 -i "$REC/173120.mp4" -ss 2.5 -t 7 -i "$REC/195301.mp4" \
  -filter_complex "[0:v]$NARROW,setpts=PTS-STARTPTS[l];[1:v]$NARROW,setpts=PTS-STARTPTS[r];[l][r]hstack" \
  "${X264[@]}" "$OUT/clips/oscillation_compare.mp4"
"$FF" -v error -y -ss 51.0 -t 7 -i "$REC/173120.mp4" -ss 2.5 -t 7 -i "$REC/195301.mp4" \
  -filter_complex "[0:v]$NARROW,setpts=PTS-STARTPTS,fps=10,scale=320:-2:flags=lanczos[l];[1:v]$NARROW,setpts=PTS-STARTPTS,fps=10,scale=320:-2:flags=lanczos[r];[l][r]hstack,$PAL" \
  -loop 0 "$OUT/gifs/oscillation_compare.gif"

# Side by side: simulator overview (left, 2x speed) vs the real robot (right, real time),
# same Evo-1 depth slow-motion model, descending onto the tape and closing.
SIMV="$SIM/3_reference_depth_slow_finetune_lifts_231238.mp4"
SIMCROP="crop=638:478:0:0"
REALCROP="crop=640:282:0:200"
"$FF" -v error -y -ss 3.0 -t 10.6 -i "$SIMV" -ss 17.0 -t 5.3 -i "$REC/150859.mp4" \
  -filter_complex "[0:v]$SIMCROP,setpts=(PTS-STARTPTS)/2,scale=-2:282[l];[1:v]$REALCROP,setpts=PTS-STARTPTS[r];[l][r]hstack" \
  "${X264[@]}" "$OUT/clips/sim_vs_real.mp4"
"$FF" -v error -y -ss 3.0 -t 10.6 -i "$SIMV" -ss 17.0 -t 5.3 -i "$REC/150859.mp4" \
  -filter_complex "[0:v]$SIMCROP,setpts=(PTS-STARTPTS)/2,fps=10,scale=-2:176:flags=lanczos[l];[1:v]$REALCROP,setpts=PTS-STARTPTS,fps=10,scale=-2:176:flags=lanczos[r];[l][r]hstack,$PAL" \
  -loop 0 "$OUT/gifs/sim_vs_real.gif"
