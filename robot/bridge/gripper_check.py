"""Does the gripper open as far as its command says? Steps the gripper through a list of commands with the arm
held where it is, and photographs the fingers through the phone at each one.

    python bridge/gripper_check.py --camera iphumi

The policy asks for a gripper WIDTH (the dataset's own measure). bridge/iphumi_rollout.py turns it into a finger gap
and then into the bridge's gripper command, 0 closed .. 1 open, with two numbers nobody has measured: the gap the
arm's fingers have at command 0 and 1 (from the model's meshes) and the dataset width per millimetre of gap. The
motor's own reading only says the motor went where it was told. Whether the FINGERS are then as far apart as the
demonstrator's were is checked here, two ways:

  * gripper_check.jpg: one photograph per command, labelled with the gap and the dataset width that command is
    meant to be. In the demonstrations the fingers frame the picture the same way at the same width, so these can
    be laid next to the training frames.
  * --pause: stops at every command so the gap between the finger faces can be measured with a ruler.

The arm does not move: only the 7th number of the target changes. The bridge must be running; the console's camera
must be stopped (the phone sends to one program at a time). Saves gripper_check.jpg and gripper_check_frames.npz.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import iphumi_rollout as ir  # noqa: E402
from yam_bridge_client import DEFAULT_PORT, YamBridge  # noqa: E402
from yam_console import decode as dc  # noqa: E402
from yam_console import kinematics_core as kc  # noqa: E402


def sheet(frames: list, labels: list, cols: int = 3) -> np.ndarray:
    """The frames (BGR, one size) in a grid, each with its label in a strip above it (nothing drawn on the picture)."""
    import cv2

    tiles = []
    for bgr, text in zip(frames, labels):
        strip = np.zeros((34, bgr.shape[1], 3), np.uint8)
        for k, line in enumerate(text.split("\n")):
            cv2.putText(strip, line, (4, 13 + 15 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([strip, bgr]))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--camera", default="iphumi", choices=["iphone", "iphumi", "synthetic"])
    p.add_argument("--end-effector", default="umi_phone_plate_20deg")
    p.add_argument("--commands", default="0.8,1.0,0.8,0.6,0.4,0.2,0.11,0.0,0.8",
                   help="gripper commands to visit, 0 closed .. 1 open (0.8 and 0.11 are what the demonstrations' "
                        "start and holding widths become)")
    p.add_argument("--dwell", type=float, default=1.5, help="s to wait at each command before the photograph")
    p.add_argument("--pause", action="store_true", help="wait for Enter at each command (to measure with a ruler)")
    p.add_argument("--width-open", type=float, default=0.1027, help="as in iphumi_rollout.py")
    p.add_argument("--width-closed", type=float, default=0.0)
    p.add_argument("--hand-gap-open", type=float, default=0.080)
    p.add_argument("--out", default="gripper_check")
    args = p.parse_args()

    arm = kc.load_arm(end_effector=args.end_effector)
    gap_range = dc.arm_gap_range(arm)
    wm = ir.WidthMap(scale=(args.width_open - args.width_closed) / args.hand_gap_open, offset=args.width_closed,
                     gap_range=gap_range)
    commands = [float(v) for v in args.commands.split(",")]
    if any(not 0.0 <= c <= 1.0 for c in commands):
        sys.exit("--commands are between 0 (closed) and 1 (open)")

    bridge = YamBridge(args.host, args.port)
    info = bridge.info()
    hz, gi = info["hz"], info["gripper_index"]
    cam = ir.open_camera(args.camera)
    res = bridge.arm()
    if res.get("refused"):
        sys.exit(f"The bridge refused to arm: {res['refused']}")
    print(f"Gripper model: gap {gap_range[0] * 1000:.1f} mm at command 0, {gap_range[1] * 1000:.1f} mm at command 1. "
          f"The arm stays where it is.")
    print(" command   gap meant   dataset width   motor reads   motor - command")
    frames, labels, rows = [], [], []
    try:
        for c in commands:
            ir.move_to(bridge, np.array([]), hz, gripper=c)
            if args.pause:
                input(f"   command {c:.2f}: the gap between the finger faces should be "
                      f"{float(wm.gap(wm.width(c))) * 1000:.0f} mm. Measure it, then press Enter ")
            else:
                time.sleep(args.dwell)
            st = bridge.state()
            if not st["armed"]:
                sys.exit("The bridge was disarmed. " + ir.DISARMED_BY_OTHER)
            read = float(np.asarray(st["joint_pos"], dtype=float)[gi])
            ok, bgr = False, None
            for _ in range(3):  # the newest frame, not one from before the fingers stopped
                ok, bgr = cam.read()
            if not ok:
                sys.exit("the camera returned no frame")
            gap, width = float(wm.gap(wm.width(c))) * 1000, float(wm.width(c)) * 1000
            print(f"   {c:.2f}     {gap:5.1f} mm      {width:5.1f} mm        {read:.3f}        {read - c:+.3f}")
            frames.append(np.ascontiguousarray(bgr))
            labels.append(f"command {c:.2f} (motor {read:.2f})\ngap {gap:.0f} mm = dataset width {width:.0f} mm")
            rows.append((c, gap, width, read))
    finally:
        bridge.disarm()  # the arm holds where it is
        cam.release()
        bridge.close()
    if frames:
        import cv2

        cv2.imwrite(args.out + ".jpg", sheet(frames, labels), [cv2.IMWRITE_JPEG_QUALITY, 95])
        np.savez_compressed(args.out + "_frames.npz", frames=np.stack(frames), rows=np.array(rows),
                            gap_range=np.array(gap_range))
        print(f"Saved {args.out}.jpg (the photographs) and {args.out}_frames.npz")
    worst = max(abs(r[3] - r[0]) for r in rows) if rows else 0.0
    print(f"The motor went where it was told to within {worst:.3f} of its travel"
          + ("." if worst < 0.02 else ": more than 0.02, so something stopped or limited it.")
          + " Whether the fingers are then the right distance apart is in the photographs and on the ruler.")


if __name__ == "__main__":
    main()
