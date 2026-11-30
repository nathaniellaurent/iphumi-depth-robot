"""
Stage 4: iPhUMI replay-buffer zarr (.zarr.zip) -> LeRobot v3.0 dataset.

INPUT (written by iPhUMI's build_umi_dataset_iphone.py; build with save_depth=true)
  data/gripper_{side}_eef_pos            (N, 3)             float32  TCP position, ARKit world, m
  data/gripper_{side}_eef_rot_axis_angle (N, 3)             float32  TCP rotation, axis-angle
  data/gripper_{side}_gripper_width      (N, 1)             float32  opening from fully closed: tag gap minus the
                                                                  closed gap of the gripper-calibration recording,
                                                                  in the tags' measured metres (not lens-corrected)
  data/camera_{side}_main_rgb            (N, R, R, 3)       uint8    letterboxed to out_res_rgb
  data/camera_{side}_depth               (N, 192, 256, 1)   float16  m
  meta/episode_ends (E,)  meta/episode_names (E,)
  meta/task_names, meta/task_lengths, meta/task_data_ends (S,)   labelled segments
  N = every 60 Hz frame of every demo, concatenated.
  Calibration (outside the zarr): <demos_dir>/<episode_name>/<side>_calibration.yaml

OUTPUT (<out_root>/)
  LeRobot v3.0 dataset at 60/stride Hz, one LeRobot episode per labelled task segment:
    observation.images.wrist  (R, R, 3)       video
    observation.depth.wrist   (192, 256, 1)   depth video, metres
    observation.state         (10,)  [pose9(T_t^-1 T_{t-1}), w_t]   previous pose seen from now
    action                    (10,)  [pose9(T_t), w_t]              ABSOLUTE; made relative per chunk later
  meta/iphumi.json  K_depth (3x3), tcp_pose_in_arkit_frame (4x4), provenance

Run:  python scripts/02_convert.py --zarr <session>/dataset.zarr.zip --out data/lerobot/task1 \
          --repo-id you/iphumi_task1 --demos-dir <session>/demos
"""
from iphumi_vla.data.convert import main

if __name__ == "__main__":
    main()
