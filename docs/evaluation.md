# Evaluation

Two kinds: offline (a model plans from recorded demos and is compared with what the hand did) and on the robot. The
main [README](../README.md#offline-scores-against-the-robot) explains why decisions rest on robot runs.

## On the robot: the 20-placement evaluation

`robot/bridge/eval_assist.py` runs a fixed list of tape and bowl placements, one episode each, with a time limit on
policy time and automatic success detection. Run from `robot/`, with the bridge and (optionally) the model server
running as in [robot.md](robot.md):

```bash
python bridge/eval_assist.py placements --n 20 --seed 0 --out bridge/eval_placements.json    # the list (in git)
python bridge/eval_assist.py preview --placements bridge/eval_placements.json --camera iphumi
python bridge/eval_assist.py run --placements bridge/eval_placements.json --episodes 1-20 --max-time 120 \
    -- --policy-server --camera iphumi --start-q=0,0.445,0.14,0.096,0,0 ...
python bridge/eval_assist.py summary runs/eval/<session>
```

Everything after `--` goes to `bridge/iphumi_rollout.py` unchanged. Per episode:

1. The arm stands disarmed at the start pose; a window shows the live picture with the outlines of where the tape and
   bowl go. Place both and press `r`: only then is the arm armed and the policy started.
2. When the gripper opens near the bowl after carrying something, the arm freezes and the clock stops. `c` continues
   (a wrong call), `s` ends the episode as a success, `f` as a failure. Space freezes by hand.
3. At the time limit the episode is a failure. The arm opens, moves slowly back to the start pose and disarms.

Results go to `runs/eval/<session>/`: one row per episode (`episodes.csv`, `episodes.jsonl`), each episode's rollout
log and video, and `summary.json` with the success rate and its 95% interval. `--session <name>` resumes a session.

Checks of the assistant itself: `eval_detector_check.py` scores the success detector against hand-labelled runs,
`eval_overlay_check.py` checks the placement outlines against measured object positions, and
`eval_assist_sim.py` runs whole sessions in the simulator, where the truth is known. `eval_placements.json` and
`eval_layouts_27nov.json` hold the placement list and the measured real layouts it was drawn from.

## Offline

All from `training/` (Diffusion Policy versions from `diffusion_policy/`):

| Script | Question |
|---|---|
| `05_eval_open_loop.py` (`dp_eval_open_loop.py`) | How far is the plan from what the hand did, over the rows the robot would play? Position error in cm, rotation in degrees, finger opening in mm, against a gripper that stays still. |
| `09_eval_smoothness.py` (`dp_smoothness.py`) | How smooth is the motion within each plan, and how much do consecutive plans disagree? |
| `07_eval_state_speed.py` | Does a slow motion in the state alone make the policy plan slower motion (speed copying)? |
| `08_validate_relabel_freeze.py` to `08e_summarize_t1.py` | Does the policy use the finger opening in its state, where do demos close, and how does the robot's gripper behave? |
| `10_rollout_close_height.py` (`dp_rollout_replay.py`) | Replaying the robot runs' observations: would a policy close at the right height? |
| `11_grasp_height.py`, `13_grasp_report_page.py` | What gripper height above the table does a grasp need, measured from the robot's closes? |
| `14_depth_consistency.py`, `14b_depth_consistency_plots.py` | Does the phone's depth follow the true distance to the table, in the demos and on the robot? |

Each script's docstring lists its inputs (datasets, checkpoints, robot runs) and outputs (under `outputs/eval/`).

## The README's figures

`docs/figure_scripts/` makes the figures in `docs/figures/` (`make_charts.py` from the results under
`training/outputs/` and `diffusion_policy/outputs/`, `make_diagrams.py` for the architecture diagrams) and the GIFs in
`docs/gifs/` (`make_clips.sh`, from the robot's recorded videos).
