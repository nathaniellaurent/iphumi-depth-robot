"""Shared FastUMI geometry: where the parts sit in the FastUMI assembly frame, the gripper kinematics, and the two
reference frames used to compare phone placement across the FastUMI and the YAM mounts.

FastUMI assembly frame (mm): the frame the STEP parts were exported in. +x across the gripper towards the right
finger, +y forward along the fingers, +z up (the phone stands on top).
"""
import numpy as np

# Gripper Top Cover Redesigned.stl is in its own print frame; its 4 screw holes land on the bottom plate's 4 bosses
# (x = +-76, y = 36.4 and x = +-13.3, y = -18.1) and it rests on their tops at z = 17.4.
COVER_TO_ASM = np.array([[0, 1, 0, -86.0],
                         [-1, 0, 0, 67.4],
                         [0, 0, 1, 17.4],
                         [0, 0, 0, 1]])

# TPU finger mesh (Soft Gripper Finger.step) -> left finger holder = assembly frame, from its 3 pin holes
FINGER_TO_ASM_LEFT = np.array([[-1, 0, 0, -40.0],
                               [0, 0, -1, 77.8],
                               [0, -1, 0, -15.3],
                               [0, 0, 0, 1]])
MIRROR_X = np.diag([-1.0, 1, 1, 1])

# Grip frame: on the centre plane between the fingers, at the fingers' root face (where they leave the holders),
# halfway up their 25.8 mm width. Axes = assembly axes: +x towards the right finger, +y along the fingers, +z up.
GRIP_FRAME_ASM = np.eye(4)
GRIP_FRAME_ASM[:3, 3] = [0.0, 77.8, -15.3 + 25.8 / 2]

# iPhone main (wide) camera, in the assembly frame: centre of the lens glass. Optical frame (ROS): +z out of the lens
# (forward, +y), +x to the image right (+x), +y image down (-z).
PHONE_CAMERA_ASM = np.array([[1, 0, 0, 0.0],
                             [0, 0, 1, 45.16],
                             [0, -1, 0, 117.14],
                             [0, 0, 0, 1]])

# The holder's hinge: M5 bolt axis along the cover's y, through this point (cover frame, mm)
HOLDER_HINGE_COVER = np.array([29.469, 105.76, 22.1])
PHONE_TILT_DEG = 20.0


def phone_tilt_cover(deg=PHONE_TILT_DEG):
    """Rigid transform in the cover frame that turns the holder and phone about the hinge axis so the camera pitches
    deg downwards (towards the fingers). The fixed mounts in CAD_Files/Fixed_phone_mounts_20deg are built with it."""
    a = np.radians(-deg)   # about cover +y; the cover's -x points along the fingers
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = HOLDER_HINGE_COVER - R @ HOLDER_HINGE_COVER
    return T


PHONE_CAMERA_ASM_TILTED = COVER_TO_ASM @ phone_tilt_cover() @ np.linalg.inv(COVER_TO_ASM) @ PHONE_CAMERA_ASM

# FastUMI assembly frame -> I2RT tip_left mesh frame (mm), the placement build_yam_umi_adapter.py gives the left
# finger holder clamp: gripping face onto I2RT's (y = 46.92), finger centred on the fingertip (x = 14), clamp back wall
# on the finger base (z = -160.6 + 0.5 + 71.8).
ASM_TO_YAM_TIP_LEFT = np.array([[0, 0, -1, 14.0 - 2.4],
                                [1, 0, 0, 46.92 + 40.0],
                                [0, -1, 0, -160.6 + 0.5 + 71.8],
                                [0, 0, 0, 1]])

# The real arm has a ring around the bottom of the gripper's motor cylinder, where it meets link5, that I2RT's
# meshes leave out. Estimated from a photo (its length against the 44 mm of cylinder above it), rounded up:
# YAM gripper link frame, mm. The cylinder itself is r 28.5 from z = -10.5 to the plate underside at 45.
YAM_WRIST_RING = {'r_in': 28.5, 'r_out': 32.0, 'z0': -11.0, 'z1': 4.0}

# ---- gripper kinematics. s = closing travel of each finger holder (mm): 0 = CAD state, fully open, finger faces
# 80 mm apart; 40 = faces touching. Rack and pinion (module 2, 26 teeth) plus a slider-crank to the trigger.
OPEN_GAP = 80.0
TRAVEL = 40.0
PIVOT = np.array([-42.0, 20.0])        # left gear axis
GEAR_PIN0 = np.array([-21.0, 20.0])    # linkage pin in the gear
HANDLE_PIN0 = np.array([-21.0, 42.0])  # linkage pin in the trigger (Gripper Handle)
R_PITCH, ARM, LINK = 26.0, 21.0, 22.0


def kinematics(s):
    """Left-side joint values for closing travel s (mm): gear angle, linkage angle relative to the gear, trigger slide."""
    th = -s / R_PITCH                                         # clockwise (seen from above) closes
    G = PIVOT + ARM * np.array([np.cos(th), np.sin(th)])
    hy = G[1] + np.sqrt(LINK ** 2 - (HANDLE_PIN0[0] - G[0]) ** 2)
    psi = np.arctan2(hy - G[1], HANDLE_PIN0[0] - G[0]) - np.pi / 2   # linkage angle, 0 in the CAD state
    return {'gear': th, 'linkage_rel': psi - th, 'handle': hy - HANDLE_PIN0[1]}
