"""Check the iPhUMI app's depth stream the way a depth policy's rollout reads it. No arm, no bridge, no policy.

    python bridge/depth_check.py                 # 10 s of RGB (port 5555) and depth (port 5557) over USB
    python bridge/depth_check.py --seconds 30 --out depth_check.jpg

On the phone: plugged in by USB, unlocked, the iPhUMI app on its Deployment screen with Connection Type USB, depth
ON in its Deployment Settings and Capture Source "ARKit" (go Home and reopen Deployment after changing them), High.
Close every other iPhUMI app (an older build in the background takes the ports), and stop anything else reading the
phone (the console's camera, a rollout).

Prints, once a second: each stream's size and frame rate, how old the newest depth map is when an RGB frame is
taken (the rollout pairs them by arrival time: the app sends no timestamps), the share of depth pixels a policy
would use (0.05 to 3.0 m, finite), and the median depth. Saves the last RGB frame beside its depth map, and the
depth resized to the policy's 256 x 192 with nearest neighbour as the rollout does.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iphumi_usb_camera import IphumiUsbCamera, IphumiUsbDepth  # noqa: E402

POLICY_HW = (192, 256)  # the depth size the policy was trained on (ARKit sceneDepth)
RANGE = (0.05, 3.0)  # m: what the policy counts as valid depth


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--out", default="depth_check.jpg")
    a = p.parse_args()
    import cv2

    rgb_cam = IphumiUsbCamera()
    depth_cam = IphumiUsbDepth()
    t_end, last_print = time.monotonic() + a.seconds, 0.0
    ages, valid, medians = [], [], []
    bgr = depth = None
    try:
        while time.monotonic() < t_end:
            ok, bgr = rgb_cam.read()
            if not ok:
                sys.exit("The RGB stream stopped (port 5555).")
            age = depth_cam.age()
            ok, depth = depth_cam.read()
            if not ok:
                sys.exit("The depth stream stopped (port 5557): is depth on in the app's Deployment Settings?")
            ok_px = np.isfinite(depth) & (depth > RANGE[0]) & (depth < RANGE[1])
            ages.append(age * 1000)
            valid.append(ok_px.mean())
            medians.append(float(np.median(depth[ok_px])) if ok_px.any() else float("nan"))
            now = time.monotonic()
            if now - last_print >= 1.0:
                last_print = now
                print(f"RGB {bgr.shape[1]} x {bgr.shape[0]} at {rgb_cam.get(cv2.CAP_PROP_FPS):.0f} fps | depth "
                      f"{depth.shape[1]} x {depth.shape[0]} at {depth_cam.get(cv2.CAP_PROP_FPS):.0f} fps, "
                      f"{ages[-1]:.0f} ms old | usable {valid[-1] * 100:.0f}% | median {medians[-1]:.2f} m "
                      f"| min {np.nanmin(depth):.2f} max {np.nanmax(depth):.2f} m"
                      + (f" | ARKit fx {depth_cam.intrinsics_at(POLICY_HW[1], POLICY_HW[0])[0]:.1f} px at 256 wide, "
                         f"tracking {('not available', 'limited', 'normal')[min(depth_cam.frame.tracking_state, 2)]}"
                         if depth_cam.frame is not None else " | Camera (AVFoundation) depth, no intrinsics"))
            time.sleep(0.05)
    finally:
        rgb_cam.release()
        depth_cam.release()

    print(f"\nOver {len(ages)} samples: depth age {np.median(ages):.0f} ms median, {np.max(ages):.0f} max; "
          f"usable {np.median(valid) * 100:.0f}% median; median depth {np.nanmedian(medians):.2f} m")
    if depth_cam.frame is not None:
        K = depth_cam.intrinsics_at(POLICY_HW[1], POLICY_HW[0])
        print(f"Capture Source ARKit: intrinsics at 256 x 192 fx {K[0]:.1f} fy {K[1]:.1f} cx {K[2]:.1f} cy {K[3]:.1f} px "
              "(the training data's median fx was 190.2)")
    else:
        print("Capture Source Camera (AVFoundation): not the depth the policy was trained on. Set ARKit in the app.")
    if depth.shape != POLICY_HW:
        print(f"The rollout resizes {depth.shape[1]} x {depth.shape[0]} to {POLICY_HW[1]} x {POLICY_HW[0]} (nearest).")
    if depth.shape[0] * 4 != depth.shape[1] * 3:
        print("warning: the depth map is not 4:3, so it does not cover the same view as the training data")
    # The picture: the RGB frame and the depth map (near = bright, 0.05..1.5 m), side by side at the RGB's height.
    small = cv2.resize(depth, (POLICY_HW[1], POLICY_HW[0]), interpolation=cv2.INTER_NEAREST)
    shade = np.clip(1.0 - (np.nan_to_num(small, nan=0.0) - RANGE[0]) / 1.5, 0, 1)
    shade[~(np.isfinite(small) & (small > RANGE[0]) & (small < RANGE[1]))] = 0
    vis = cv2.applyColorMap((shade * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    h = bgr.shape[0]
    vis = cv2.resize(vis, (int(round(vis.shape[1] * h / vis.shape[0])), h), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(a.out, np.hstack([bgr, vis]))
    print(f"Saved the last RGB frame and its depth map (as the policy gets it; near = bright, black = unusable "
          f"or farther than 1.55 m) to {a.out}")


if __name__ == "__main__":
    main()
