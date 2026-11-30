"""The leader arm for teleop: a YAM with i2rt's teaching handle on its own CAN bus, read next to the follower.

The bridge reads it here, in its own process, so leader readings never cross a network (PRD T1). The leader runs in
i2rt's zero-gravity mode, so a hand moves it freely; a thread keeps the newest reading, and the bridge's control
loop takes that each servo tick.

A reading is seven numbers, the follower's layout: six joint angles (rad) and the gripper command (0..1), which is
the teaching handle's trigger, ``1 - encoder position`` as in i2rt's examples/minimum_gello. The handle's buttons
come with it: button 0 toggles teleop, as in i2rt.

``SimLeader`` stands in for the arm on the sim bridge: its pose is set over RPC (``set_sim_leader``), so the
console can drive it from its own sliders and IK goal and the whole teleop path runs without hardware.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

READ_HZ = 200.0  # how often the reader thread asks i2rt for the leader's state


@dataclass
class LeaderReading:
    q: np.ndarray  # [7] six joints (rad), then the gripper command 0..1 from the handle's trigger
    buttons: np.ndarray  # the handle's buttons, 1 = pressed
    t: float  # time.monotonic() of the reading


class Leader:
    """A YAM with the teaching handle on ``channel``, in zero-gravity mode, read at READ_HZ."""

    def __init__(self, channel: str = "can1", arm: str = "yam") -> None:
        from i2rt.robots.get_robot import get_yam_robot
        from i2rt.robots.utils import ArmType, GripperType

        self.channel = channel
        self.robot = get_yam_robot(channel=channel, arm_type=ArmType.from_string_name(arm),
                                   gripper_type=GripperType.YAM_TEACHING_HANDLE, zero_gravity_mode=True)
        self._chain = self.robot.motor_chain
        self._latest: Optional[LeaderReading] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.error = ""
        self._thread = threading.Thread(target=self._run, name="leader-reader", daemon=True)
        self._thread.start()

    def _read(self) -> Optional[LeaderReading]:
        q = np.asarray(self.robot.get_observations()["joint_pos"], dtype=float)[:6]
        enc = self._chain.get_same_bus_device_states()
        if enc is None:  # populated only after the first CAN read
            return None
        grip = float(np.clip(1.0 - enc[0].position, 0.0, 1.0))
        return LeaderReading(np.concatenate([q, [grip]]), np.asarray(enc[0].io_inputs, dtype=float), time.monotonic())

    def _run(self) -> None:
        period = 1.0 / READ_HZ
        while not self._stop.is_set():
            try:
                r = self._read()
                if r is not None:
                    with self._lock:
                        self._latest = r
                    self.error = ""
            except Exception as exc:  # keep reading: a stale reading is how the bridge notices
                if not self.error:
                    logging.warning("leader read failed: %s", exc)
                self.error = str(exc)
            self._stop.wait(period)

    def latest(self) -> Optional[LeaderReading]:
        with self._lock:
            return self._latest

    def describe(self) -> dict:
        return {"channel": self.channel, "sim": False, "error": self.error or None}

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        if hasattr(self.robot, "close"):
            self.robot.close()


class SimLeader:
    """A leader whose pose (``set``) and buttons (``set_buttons``) are set from outside: always fresh."""

    def __init__(self, q0) -> None:
        self._q = np.asarray(q0, dtype=float).copy()
        self._lock = threading.Lock()
        self.channel = None

    def set(self, q) -> None:
        q = np.asarray(q, dtype=float)
        with self._lock:
            self._q[: len(q)] = q[: len(self._q)]

    def set_buttons(self, buttons) -> None:
        with self._lock:
            self._buttons = np.asarray(buttons, dtype=float)[:2].copy()

    def latest(self) -> LeaderReading:
        with self._lock:
            return LeaderReading(self._q.copy(), getattr(self, "_buttons", np.zeros(2)).copy(), time.monotonic())

    def describe(self) -> dict:
        return {"channel": None, "sim": True, "error": None}

    def close(self) -> None:
        pass
