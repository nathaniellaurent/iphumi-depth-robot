"""Compute iPhUMI's tcp_pose_in_arkit_frame (I_T_TCP) for your own gripper from two short recordings.

Recordings (normal "Demonstration" recordings in the iPhUMI app, same Gripper ID):
  level : gripper resting on a flat table, fingers pointing straight ahead and level, ~5 s, don't touch it.
  pivot : close the gripper, put the fingertips in a small fixed dent (e.g. a nut taped to the table),
          then rotate the gripper around that point for ~20 s (tilt and twist +-30 deg in every direction)
          without letting the fingertips move.

Math (ARKit camera frame I: x right, y up, z toward you; TCP frame: x right, y down, z forward):
  I_T_TCP = [[R, t], [0, 1]],  R = Rx(theta) @ diag(1, -1, -1)       (same form as iPhUMI's 15 Pro script)
  theta : mount tilt. With the gripper level, the camera looks down by theta:  theta = -asin(d_y),
          d = -z_camera in the gravity-aligned ARKit world (y up).
  t     : TCP position in frame I. In the pivot recording the fingertip point q is fixed, so for every
          frame i with camera pose (R_i, p_i):  R_i t + p_i = q  ->  least squares for (t, q).

Usage:
  python scripts/00_calibrate_tcp.py --level <level_demo>.json --pivot <pivot_demo>.json \
      --artag-z 0.10 --out configs/gripper_calibration.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def load_poses(path: str, skip_s: float = 0.5, hz: float = 60.0) -> tuple[np.ndarray, dict]:
    """World-from-camera poses W_T_I (n, 4, 4) from a raw iPhUMI demonstration JSON."""
    d = json.loads(Path(path).read_text())
    T = np.asarray(d["poseTransforms"], dtype=np.float64)  # stored row by row, translation in column 3
    assert T.shape[1:] == (4, 4) and np.allclose(T[:, 3], [0, 0, 0, 1]), "unexpected poseTransforms layout"
    return T[int(skip_s * hz) :], d  # drop the first frames while ARKit tracking settles


def mount_tilt(T: np.ndarray) -> tuple[float, float, float]:
    """theta (deg), its std over frames, and camera roll (deg) from the level recording."""
    d = -T[:, :3, 2]  # camera viewing direction in the world
    pitch = np.degrees(np.arcsin(np.clip(d[:, 1], -1, 1)))  # + = looking up
    roll = np.degrees(np.arcsin(np.clip(T[:, 1, 0], -1, 1)))  # camera x axis should stay horizontal
    return float(-np.median(pitch)), float(np.std(pitch)), float(np.median(roll))


def pivot_offset(T: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Least-squares t (TCP in camera frame) and q (pivot point in world); residuals (m); rotation spread (deg)."""
    R, p = T[:, :3, :3], T[:, :3, 3]
    n = len(T)
    A = np.concatenate([R, -np.broadcast_to(np.eye(3), (n, 3, 3))], axis=2).reshape(3 * n, 6)
    x, *_ = np.linalg.lstsq(A, -p.reshape(-1), rcond=None)
    t, q = x[:3], x[3:]
    resid = np.linalg.norm(np.einsum("nij,j->ni", R, t) + p - q, axis=1)
    # how much the orientation varied: angle of each frame's rotation from the mean viewing direction
    z = T[:, :3, 2]
    zm = z.mean(0) / np.linalg.norm(z.mean(0))
    spread = float(np.degrees(np.arccos(np.clip(z @ zm, -1, 1))).max())
    return t, q, resid, spread


def compose(theta_deg: float, t: np.ndarray) -> np.ndarray:
    c, s = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    T = np.eye(4)
    T[:3, :3] = Rx @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = t
    return T


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", required=True, help="level recording .json")
    ap.add_argument("--pivot", required=True, help="pivot recording .json")
    ap.add_argument("--artag-z", type=float, required=True,
                    help="m, ultrawide lens -> finger AR tags along the ultrawide's view axis (ruler is fine)")
    ap.add_argument("--out", default="configs/gripper_calibration.yaml")
    a = ap.parse_args(argv)

    T_level, meta = load_poses(a.level)
    T_pivot, meta_p = load_poses(a.pivot)
    gid, dev = meta["gripperID"], meta["deviceIdentifier"]
    assert (gid, dev) == (meta_p["gripperID"], meta_p["deviceIdentifier"]), "recordings from different gripper/phone"

    theta, theta_std, roll = mount_tilt(T_level)
    t, q, resid, spread = pivot_offset(T_pivot)
    I_T_TCP = compose(theta, t)
    off = I_T_TCP[:3, :3].T @ t  # the same offset in gripper axes: right, down, forward

    print(f"gripper {gid}, phone {dev}")
    print(f"mount tilt theta = {theta:.2f} deg (std over frames {theta_std:.2f}); camera roll {roll:.2f} deg (want ~0)")
    print(f"pivot: {len(T_pivot)} frames, orientation spread {spread:.1f} deg (want > 25), "
          f"residual RMS {1000 * np.sqrt(np.mean(resid**2)):.1f} mm, max {1000 * resid.max():.1f} mm (want < 5)")
    print(f"TCP relative to the main camera, gripper axes: {100*off[0]:+.1f} cm right, "
          f"{100*off[1]:+.1f} cm down, {100*off[2]:+.1f} cm forward   <- check with a ruler")
    if spread < 25:
        print("WARNING: rotate more during the pivot recording; t is poorly determined.")
    if abs(roll) > 3:
        print("WARNING: camera is rolled in the mount; this model assumes no roll.")

    out = Path(a.out)
    cal = yaml.safe_load(out.read_text()) if out.exists() else {}
    cal = cal or {}
    cal.setdefault(gid, {})[dev] = {
        "gripper_transform": {
            "tcp_pose_in_arkit_frame": np.round(I_T_TCP, 6).tolist(),
            "artag_z_distance_from_ultrawide": float(a.artag_z),
        }
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cal, default_flow_style=None, sort_keys=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
