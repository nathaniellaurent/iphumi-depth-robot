"""YAM action-chunk bridge: runs on the Mac next to the arms and plays action chunks at a fixed rate.

    # usually started by the console's Bridge tab or bridge/macctl.py start; by hand:
    .venv-i2rt/bin/python bridge/yam_bridge_server.py --can-channel mac_can:follower --leader-channel mac_can:leader
    # MuJoCo sim instead of hardware (for testing the pipeline)
    .venv-i2rt/bin/python bridge/yam_bridge_server.py --sim

The policy (on the Mac) sends whole action chunks over the network; this server owns
the control clock. Every 1/hz seconds (--hz, the action rate: 20 Hz, one action per 50 ms)
it advances a step counter k; the current chunk's action for step k is where the arm should be
at that moment. Between steps the server commands the motors at --servo-hz (100 Hz), moving the
target in a straight line from action k to action k+1 with that segment's slope as the velocity
feedforward, so a 20 Hz chunk plays as a smooth path instead of 50 ms jumps. A chunk is submitted together with the
step its first action belongs to (the step at which its observation was taken). When
it arrives the server is already some d steps further on; those first d actions are
in the past and dropped, and the chunk takes over from the next step. That is real-time
chunking's handover, done next to the robot so network jitter can't move it.

Safety, applied on every step before anything reaches the motors:
  * joint targets clipped to the arm's joint limits (minus --limit-margin), gripper to [0, 1]
  * the target's speed limited to --max-joint-speed / --max-gripper-speed (checked every servo tick)
  * a chunk whose first live action is more than --max-jump away from the current target is rejected
  * nothing moves until a client calls arm(); a client that goes quiet for --client-timeout disarms it
  * when a chunk runs out, the arm holds the last target

If i2rt's motor loop dies (a motor stops answering, say), the server keeps running so clients can
see why: state() reports robot_ok False with the fault, arm() returns {"refused": ...} and every
chunk is rejected with "robot_stopped". RPC methods never raise: portal kills the server on an
exception in a method. Restart the server once the cause is fixed.

Debugging and guards (bridge_health.py): every run logs to --log-dir (macctl starts each run in its own
logs/bridge-<UTC time>.log). A health line every 5 s gives the CAN link state and error counters, missed
motor replies per motor, servo-loop stalls, tracking error, and motor voltage, temperature and error codes.
The log is fsynced twice a second, so a crash loses at most half a second of it. The last 10 s of servo
ticks (commanded vs measured) are saved to <run>-blackbox-NN-<reason>.npz when the motor loop dies, a guard
trips, or the bridge exits. Guards: arm() is refused while the CAN link is gone, down, ERROR-PASSIVE or
BUS-OFF. An armed bridge disarms and holds still when the link goes bad, or when the motors miss 5 replies
within a second, which is the burst that comes before i2rt gives up and the arm drops.

Gravity model: i2rt adds a gravity feedforward from a MuJoCo model that ends in the stock gripper. With
--end-effector (default umi_phone_plate_20deg) the bridge swaps in our UMI model (bridge/mjcf/, see
gravity_model.py), which adds the UMI fingers, phone mount and phone, so the PD no longer holds them up by
sagging. --no-phone starts with the phone off the mount; set_payload() switches the phone, its mass and a held
object's mass while running. --end-effector stock keeps i2rt's model. Hardware only: the sim's physics is the
stock model, so its gravity model stays stock too.

Teleop (leader.py): with --leader-channel can1 the bridge also reads a leader YAM with the teaching handle. teleop(on)
ramps the follower from where it is to the leader (minimum jerk, 3 s or longer), then takes the leader's pose as
the target every servo tick, through the same joint clip and its own rate limit (--teleop-max-joint-speed, above the
chunk limit so the follower keeps up with a hand). It needs no console heartbeat. It turns off, and the follower holds
where it is, on teleop(off), holding either handle button (0.8 s), a disarm, the leader going quiet for --leader-timeout, or the
follower trailing the leader by more than --teleop-trail for 0.2 s. Chunks are refused ("teleop") while it drives.
--sim-leader replaces the arm with one whose pose is set over RPC (set_sim_leader), for testing on --sim.

CAN (mac_i2rt.py): a channel named mac_can:follower, mac_can:leader or mac_can:<USB serial> runs i2rt over the
Mac's own USB (mac_can.MacGsUsbBus) in place of Linux socketcan, with i2rt's startup checks unchanged. The health
line's CAN link comes from the adapter's error frames (a Linux canN channel still reads `ip link`).

RPC methods (portal): info, state, arm, disarm, submit_chunk, stats, log, set_payload, teleop, set_sim_leader.
"""

import argparse
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import portal

import bridge_health as bh
import gravity_model as gm

DEFAULT_PORT = 11400
DEFAULT_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
STALL_S = 0.05  # a servo-loop gap this long means the Mac starved the bridge (or i2rt held its lock)

# The first fault from i2rt's own threads (its motor loop raises and dies there, out of our reach).
FAULT = {"msg": "", "time": None}


def _note_fault(msg):
    if not FAULT["msg"]:
        FAULT["msg"], FAULT["time"] = str(msg)[:300], time.time()


def _thread_excepthook(args):
    _note_fault(f"{args.exc_type.__name__} in thread {args.thread.name if args.thread else '?'}: {args.exc_value}")
    threading.__excepthook__(args)


class _FaultLogHandler(logging.Handler):
    """i2rt logs the motor that failed (e.g. "failed with info [3, 'DM4340']") just before its thread dies."""

    def emit(self, record):
        if record.levelno >= logging.ERROR:
            _note_fault(record.getMessage())


class ChunkExecutor:
    def __init__(self, robot, hz, max_joint_speed, max_gripper_speed, max_jump, limit_margin, client_timeout,
                 velocity_ff=1.0, servo_hz=None):
        self.robot = robot
        self.sim = None  # set by main(): True for MuJoCo, False for hardware; reported by info()
        self.channel = None
        # Scale on the velocity feedforward sent with each target (0 = position only, as before).
        # Without it the motors' kd term pulls every joint towards zero velocity, so the arm trails
        # its target by about kd/kp (60 ms base, 150 ms wrist on a YAM).
        self.velocity_ff = velocity_ff
        self._sent_moving = False
        self.hz = hz  # action rate: the step counter k, and one chunk action per step
        self.dt = 1.0 / hz
        # Servo ticks per action step: commands go to the motors this many times per step, interpolated.
        self.sub = max(1, int(round((servo_hz or hz) / hz)))
        self.servo_hz = hz * self.sub
        self.servo_dt = self.dt / self.sub
        self.n = robot.num_dofs()
        info = robot.get_robot_info() if hasattr(robot, "get_robot_info") else {}
        gi = info.get("gripper_index")
        # i2rt reports gripper_index relative to its own chain; a 7-DOF arm+gripper has the gripper last.
        self.gripper_index = self.n - 1 if gi is not None and self.n > 1 else gi
        limits = info.get("joint_limits")
        self.joint_limits = None if limits is None else np.asarray(limits, dtype=float)
        self.limit_margin = limit_margin
        self.max_jump = max_jump
        self.client_timeout = client_timeout

        self.step_limit = np.full(self.n, max_joint_speed * self.dt)  # per action step (reported by info)
        if self.gripper_index is not None:
            self.step_limit[self.gripper_index] = max_gripper_speed * self.dt
        self.servo_limit = self.step_limit / self.sub  # the same speed, per servo tick

        self.lock = threading.Lock()
        self.armed = False
        self.target = np.asarray(robot.get_joint_pos(), dtype=float).copy()
        self.last_sent = self.target.copy()
        self.plan = None
        self.plan_start = 0
        self.t0 = time.monotonic()
        self.step = 0
        self.last_contact = time.monotonic()
        self.log = deque(maxlen=int(hz * 120))  # per action step: (step, desired, target, measured, velocity sent)
        self.reset_stats()
        self.gains = {k: np.asarray(info[k], dtype=float).tolist() for k in ("kp", "kd", "gravity_comp_factor")
                      if info.get(k) is not None}
        self._fault_logged = False
        # Flight recorder and guards (bridge_health.py). main() sets log_dir/run; tests leave them None.
        self.log_dir, self.run = None, "bridge"
        self.blackbox = bh.BlackBox(10.0, self.servo_hz)
        self.link_problem = None  # set by the HealthMonitor: why the CAN link can't drive the arm, or None
        self.no_arm = False  # --no-arm: arm() is always refused (a read-only bridge, for a first run on new wiring)
        self.trips = []  # (step, reason) of every guard that disarmed the arm
        self._last_tick_t = None
        self._last_stall_log = 0.0
        self.gravity = None  # GravitySwitch once main() installs the UMI model; None = i2rt's own model
        # Teleop (leader.py): while on, the follower's target is the leader's pose, not a chunk.
        self.leader = None  # a leader.Leader or leader.SimLeader; None = no leader arm on this bridge
        self.teleop_on = False
        self.teleop_reason = ""  # why teleop last stopped, for the console
        self.teleop_servo_limit = self.servo_limit.copy()
        self.teleop_trail = 0.3  # rad the follower may trail the leader ...
        self.trail_time = 0.2  # ... for this long before teleop disengages
        self.leader_timeout = 0.1  # s without a fresh leader reading before teleop disengages
        self.handle_button = True  # the handle's buttons engage (button 0) and disengage (hold either) teleop
        # The handle's buttons, counted for clients (the console records demonstrations with them): a short press
        # counts on release, a hold (HOLD_S or longer) counts once when it gets that long. Clients watch the counters.
        self.hold_s = 0.8
        self.button_presses = [0, 0]
        self.teleop_presses = [0, 0]  # short presses made while teleop was already on: the recording controls
        self.button_holds = [0, 0]
        self._btn_down = [None, None]  # monotonic time each button went down, or None
        self._btn_held = [False, False]
        self._engage = None  # (t0, duration, target at engage): the ramp from the follower to the leader
        self._trail_since = None
        self._button_was = False
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="yam-bridge-control", daemon=True)

    # ---- safety helpers ----------------------------------------------------------------------
    def _clip(self, q):
        q = np.array(q, dtype=float)
        if self.joint_limits is not None:
            arm = slice(0, len(self.joint_limits))
            q[arm] = np.clip(q[arm], self.joint_limits[:, 0] + self.limit_margin,
                             self.joint_limits[:, 1] - self.limit_margin)
        if self.gripper_index is not None:
            q[self.gripper_index] = np.clip(q[self.gripper_index], 0.0, 1.0)
        return q

    def robot_ok(self):
        """False once i2rt's motor loop has stopped (hardware only; the sim never stops)."""
        chain = getattr(self.robot, "motor_chain", None)
        return chain is None or bool(getattr(chain, "running", True))

    def reset_stats(self):
        self.stats = {
            "ticks": 0, "armed_ticks": 0, "skipped_ticks": 0, "dry_ticks": 0, "rate_limited_ticks": 0,
            "chunks_accepted": 0, "chunks_rejected": 0, "reject_reasons": {},
            "delays": [], "err_sq": np.zeros(self.n), "err_max": np.zeros(self.n),
            "stalls": 0, "max_gap_ms": 0.0,
        }

    # ---- control loop --------------------------------------------------------------------------
    def _loop(self):
        last = -1  # last servo tick
        while not self._stop.is_set():
            now = time.monotonic()
            m = int((now - self.t0) / self.servo_dt)  # servo tick
            if m == last:
                time.sleep(max(0.0, self.t0 + (m + 1) * self.servo_dt - time.monotonic()))
                continue
            k, j = divmod(m, self.sub)  # action step, and the servo tick within it
            frac = j / self.sub
            self._note_gap(now)
            if not self.robot_ok():
                first = False
                with self.lock:
                    if self.armed or not self._fault_logged:
                        logging.error("robot stopped (%s): disarmed; restart the bridge once fixed",
                                      FAULT["msg"] or "motor loop not running")
                        first = not self._fault_logged
                        self.armed, self.plan, self._fault_logged = False, None, True
                if first:
                    self.dump_blackbox("motor loop died")
                time.sleep(0.05)
                self._last_tick_t = None  # not a stall: nothing to command
                continue
            measured = np.asarray(self.robot.get_joint_pos(), dtype=float)
            self.blackbox.record(now, k, self.armed, self.last_sent, measured)
            self._handle_button()
            with self.lock:
                if last >= 0 and m > last + 1:
                    self.stats["skipped_ticks"] += m - last - 1
                last, self.step = m, k
                self.stats["ticks"] += 1
                # Teleop needs no console heartbeat: the leader is the live input, and its own timeout guards it.
                if self.armed and not self.teleop_on and now - self.last_contact > self.client_timeout:
                    logging.warning("client silent for %.1f s: disarming and holding position", self.client_timeout)
                    self.armed = False
                    self.plan = None
                if not self.armed:
                    # Not driving the arm: track it so arming starts from where it really is.
                    self.target = measured.copy()
                    if self._sent_moving:
                        # Last command carried a velocity; replace it with a still hold so the
                        # motors don't keep a velocity target after a disarm or watchdog stop.
                        hold = self.last_sent.copy()
                        self._sent_moving = False
                    else:
                        continue
                if not self.armed:
                    self.robot.command_joint_state({"pos": hold, "vel": np.zeros(self.n)})
                    continue
                self.stats["armed_ticks"] += 1
                lead = self._teleop_desired(now) if self.teleop_on else None
                i = k - self.plan_start
                in_plan = not self.teleop_on and self.plan is not None and 0 <= i < len(self.plan)
                slope = None
                if lead is not None:
                    desired = lead
                elif in_plan:
                    # On the straight line from action i (reached at step k) to action i+1 (at step k+1).
                    a = self._clip(self.plan[i])
                    b = self._clip(self.plan[i + 1]) if i + 1 < len(self.plan) else a
                    desired = a + frac * (b - a)
                    slope = (b - a) * self.hz
                else:
                    desired = self.target
                    if not self.teleop_on:
                        self.stats["dry_ticks"] += 1
                delta = desired - self.target
                limit = self.teleop_servo_limit if self.teleop_on else self.servo_limit
                limited = np.clip(delta, -limit, limit)
                rate_limited = np.any(np.abs(limited - delta) > 1e-9)
                if rate_limited:
                    self.stats["rate_limited_ticks"] += 1
                self.target = self.target + limited
                target = self.target.copy()
                if self.teleop_on and self._engage is None:
                    self._check_trail(now, desired)
                # Velocity feedforward: the slope of the segment being played (forward difference, so it
                # isn't a step late). While catching up under the rate limit, the slope of the limited
                # path instead. Capped at the speed limit; gripper gets none.
                if slope is not None and not rate_limited:
                    vel = slope
                else:
                    vel = limited * self.servo_hz
                vel = np.clip(vel, -self.step_limit * self.hz, self.step_limit * self.hz) * self.velocity_ff
                if self.gripper_index is not None:
                    vel[self.gripper_index] = 0.0
                err = np.abs(target - measured)  # previous command vs where the arm is now
                self.stats["err_sq"] += err ** 2
                self.stats["err_max"] = np.maximum(self.stats["err_max"], err)
                if j == 0:  # the log keeps one row per action step (with the leader's pose, for demonstrations)
                    lr = self.leader.latest() if self.leader is not None else None
                    self.log.append((k, desired.copy(), target, measured, vel.copy(), self.teleop_on,
                                     None if lr is None else lr.q.copy()))
                self.last_sent = target
                self._sent_moving = bool(np.any(vel != 0.0))
            self.robot.command_joint_state({"pos": target, "vel": vel})

    # ---- teleop ----------------------------------------------------------------------------------
    def _teleop_desired(self, now):
        """The follower's desired pose from the leader this tick (call with the lock held), or None after stopping
        teleop because the leader went quiet. While engaging, a minimum-jerk blend from where the follower was."""
        r = self.leader.latest() if self.leader is not None else None
        if r is None or now - r.t > self.leader_timeout:
            self._stop_teleop("the leader stopped answering")
            return None
        q = self._clip(r.q[: self.n])
        if self._engage is not None:
            t0, duration, q_from = self._engage
            tau = min((now - t0) / duration, 1.0)
            s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
            q = q_from + s * (q - q_from)
            if tau >= 1.0:
                self._engage = None
        return q

    def _check_trail(self, now, desired):
        """Disengage if the follower trails the leader by more than teleop_trail for trail_time (lock held)."""
        err = np.abs(desired - self.target)
        if self.gripper_index is not None:
            err[self.gripper_index] = 0.0
        if err.max() <= self.teleop_trail:
            self._trail_since = None
        elif self._trail_since is None:
            self._trail_since = now
        elif now - self._trail_since > self.trail_time:
            self._stop_teleop(f"the follower trailed the leader by {err.max():.2f} rad on J{int(err.argmax()) + 1}")

    def _stop_teleop(self, reason):
        """Teleop off; the follower holds its last target and stays armed (lock held)."""
        if self.teleop_on:
            logging.warning("teleop off at step %d: %s. Holding", self.step, reason)
        self.teleop_on, self._engage, self._trail_since, self.teleop_reason = False, None, None, reason
        self.plan = None

    def _handle_button(self):
        """The handle's two buttons (i2rt: [SYNC, RECORD]). Every short press and every hold is counted for clients.
        With teleop off, a short press of button 0 engages it, as i2rt's top button does. With teleop on, short presses
        are left to clients (the console's recording controls) and holding either button disengages."""
        if self.leader is None:
            return
        r = self.leader.latest()
        if r is None:
            return
        now = time.monotonic()
        for i in range(min(2, len(r.buttons))):
            down = r.buttons[i] > 0.5
            if down and self._btn_down[i] is None:
                self._btn_down[i], self._btn_held[i] = now, False
            elif down and not self._btn_held[i] and now - self._btn_down[i] >= self.hold_s:
                self._btn_held[i] = True
                self.button_holds[i] += 1
                if self.teleop_on and self.handle_button:
                    with self.lock:
                        self._stop_teleop(f"handle button {i} held")
            elif not down and self._btn_down[i] is not None:
                short = not self._btn_held[i]
                self._btn_down[i] = None
                if short:
                    self.button_presses[i] += 1
                    if self.teleop_on:
                        self.teleop_presses[i] += 1
                    elif i == 0 and self.handle_button:
                        res = self.teleop(True)
                        if res.get("refused"):
                            logging.info("handle button: %s", res["refused"])

    def teleop(self, on, ramp_s=3.0):
        """Put the follower under the leader (on) or back to holding still (off). Engaging ramps from where the
        follower is to the leader along a minimum-jerk path of at least ``ramp_s`` (longer for a far leader)."""
        on = bool(on)
        now = time.monotonic()
        with self.lock:
            self.last_contact = now
            if not on:
                self._stop_teleop("turned off")
                return {"teleop": False, "step": self.step}
            if self.leader is None:
                return {"teleop": False, "refused": "no leader arm on this bridge (start it with --leader-channel)"}
            if not self.robot_ok():
                return {"teleop": False, "refused": "robot stopped; restart the bridge"}
            if not self.armed:
                return {"teleop": False, "refused": "arm first"}
            if self.teleop_on:
                return {"teleop": True, "step": self.step}
            r = self.leader.latest()
            if r is None or now - r.t > self.leader_timeout:
                return {"teleop": False, "refused": "the leader is not answering"}
            q_from = self.target.copy()
            gap = np.abs(self._clip(r.q[: self.n]) - q_from)
            if self.gripper_index is not None:
                gap[self.gripper_index] = 0.0
            # Peak speed of the ramp stays under half the chunk speed limit: 1.875 x distance / duration.
            duration = max(float(ramp_s), 1.875 * float(gap.max()) / (0.5 * float(self.step_limit[0] * self.hz)))
            self.plan = None
            self.teleop_on, self.teleop_reason = True, ""
            self._engage, self._trail_since = (now, duration, q_from), None
        logging.info("teleop on at step %d: %.1f s ramp to the leader (largest gap %.2f rad)", self.step, duration,
                     float(gap.max()))
        return {"teleop": True, "step": self.step, "ramp_s": duration}

    def set_sim_leader(self, q, buttons=None):
        """Set the simulated leader's pose, and optionally its buttons (sim leader only)."""
        if self.leader is None or not hasattr(self.leader, "set"):
            return {"refused": "no simulated leader on this bridge (start it with --sim-leader)"}
        self.leader.set(np.asarray(q, dtype=float))
        if buttons is not None and hasattr(self.leader, "set_buttons"):
            self.leader.set_buttons(np.asarray(buttons, dtype=float))
        return {"ok": True}

    def _note_gap(self, now):
        """Count servo-loop gaps over STALL_S (the Mac starved us); warn at most once a second."""
        last, self._last_tick_t = self._last_tick_t, now
        if last is None:
            return
        gap = now - last
        if gap > STALL_S:
            self.stats["stalls"] += 1
            self.stats["max_gap_ms"] = max(self.stats["max_gap_ms"], gap * 1e3)
            if now - self._last_stall_log > 1.0:
                self._last_stall_log = now
                # Either the OS didn't run us, or i2rt held its command lock while retrying a silent motor
                # (command_joint_state waits for it): the missed-reply lines around this one tell which.
                logging.warning("servo loop stalled %.0f ms%s (process starved, or i2rt busy retrying a motor)",
                                gap * 1e3, " while ARMED" if self.armed else "")

    def trip(self, reason):
        """A guard fired: disarm (the arm holds where it is), log why, and save the black box. Once per arming."""
        with self.lock:
            if not self.armed:
                return False
            self.armed, self.plan = False, None
            self.trips.append((self.step, reason))
        # WARNING, not ERROR: _FaultLogHandler takes the first ERROR as the robot's fault, and a guard tripping
        # is not one (the motor that then fails should be what state() reports).
        logging.warning("SAFETY STOP at step %d: %s. Disarmed, holding position", self.step, reason)
        self.dump_blackbox(reason)
        return True

    def dump_blackbox(self, reason):
        try:
            path = self.blackbox.dump(self.log_dir, self.run, reason, fault=FAULT["msg"] or None, step=self.step,
                                      link_problem=self.link_problem, trips=self.trips[-5:])
            if path is not None:
                logging.info("black box (last %.0f s of servo ticks) saved: %s", 10.0, path)
            return path
        except Exception as exc:
            logging.warning("could not save the black box: %s", exc)
            return None

    def health_fields(self):
        """The executor's part of the periodic health line (then resets the gap maximum)."""
        with self.lock:
            s = self.stats
            out = (f"{'ARMED' if self.armed else 'idle'} step {self.step} robot {'ok' if self.robot_ok() else 'STOPPED'}"
                   f" | stalls {s['stalls']} (max gap {s['max_gap_ms']:.0f} ms) | track err max "
                   f"{float(np.max(s['err_max'])) if self.n else 0.0:.3f} rad")
            s["max_gap_ms"] = 0.0
        return out + self._load_fields()

    def _load_fields(self):
        """' | motor loop 412 Hz | cpu 18%': i2rt's motor-loop rate (its own counter, averaged since i2rt last reset
        it, every 30 s) and this process's CPU since the last health line, in % of one core."""
        import resource

        out = ""
        rec = getattr(getattr(getattr(self.robot, "motor_chain", None), "_rate_recorder", None), "iteration_count", None)
        if rec is not None:
            r = self.robot.motor_chain._rate_recorder
            dt = time.time() - (r.last_report_time or time.time())
            if dt > 0.5:
                out += f" | motor loop {r.iteration_count / dt:.0f} Hz"
        ru = resource.getrusage(resource.RUSAGE_SELF)
        now, cpu = time.monotonic(), ru.ru_utime + ru.ru_stime
        last = getattr(self, "_cpu_mark", None)
        self._cpu_mark = (now, cpu)
        if last is not None and now > last[0]:
            out += f" | cpu {100.0 * (cpu - last[1]) / (now - last[0]):.0f}%"
        return out

    # ---- RPC handlers --------------------------------------------------------------------------
    def info(self):
        return {"hz": self.hz, "servo_hz": self.servo_hz, "num_dofs": self.n, "gripper_index": self.gripper_index, "velocity_ff": self.velocity_ff,
                "sim": self.sim, "channel": self.channel, "gains": self.gains,
                "joint_limits": self.joint_limits, "step_limit": self.step_limit,
                "max_jump": self.max_jump, "client_timeout": self.client_timeout,
                "gravity_model": None if self.gravity is None else self.gravity.describe(),
                "leader": None if self.leader is None else self.leader.describe(),
                "teleop_step_limit": self.teleop_servo_limit * self.sub, "teleop_trail": self.teleop_trail,
                # For status probes (macctl): unlike state(), info() is not client contact, so polling it never
                # holds off the --client-timeout disarm. None, not "": portal cannot send an empty string.
                "armed": self.armed, "robot_ok": self.robot_ok(), "fault": FAULT["msg"] or None}

    def state(self):
        with self.lock:
            self.last_contact = time.monotonic()
            plan_end = self.plan_start + len(self.plan) if self.plan is not None else None
            out = {"step": self.step, "time": time.monotonic() - self.t0, "armed": self.armed,
                   "joint_pos": np.asarray(self.robot.get_joint_pos(), dtype=float),
                   "target": self.target.copy(), "plan_start": self.plan_start, "plan_end": plan_end,
                   # None, not "": portal cannot send an empty string (and its server thread dies trying).
                   "robot_ok": self.robot_ok(), "fault": FAULT["msg"] or None,
                   "payload": None if self.gravity is None else self.gravity.payload.state.as_dict(),
                   "teleop": self.teleop_on, "engaging": self._engage is not None,
                   "teleop_reason": self.teleop_reason or None}
            r = self.leader.latest() if self.leader is not None else None
            if r is not None:
                out["leader_pos"] = r.q.copy()
                out["leader_buttons"] = r.buttons.copy()
                out["leader_age_ms"] = (time.monotonic() - r.t) * 1e3
                out["button_presses"] = list(self.button_presses)
                out["teleop_presses"] = list(self.teleop_presses)
                out["button_holds"] = list(self.button_holds)
        # Torques for the console's Control section: what the motors measure, and the gravity
        # feedforward i2rt adds (its model x gravity_comp_factor). Missing on robots without them.
        try:
            out["effort"] = np.asarray(self.robot.get_observations()["joint_eff"], dtype=float)
        except Exception:
            pass
        try:
            ff = self.robot.get_motor_torques()
            if ff is not None:
                out["gravity_ff"] = np.asarray(ff, dtype=float)
        except Exception:
            pass
        return out

    def set_payload(self, phone_on=None, phone_kg=None, object_kg=None):
        """Phone on/off the mount, the phone's mass (<= 0: nominal), a held object's mass. None leaves one as is."""
        if self.gravity is None:
            return {"refused": "this bridge uses i2rt's stock gravity model (sim, or --end-effector stock)"}
        try:
            state = self.gravity.set(None if phone_on is None else bool(phone_on),
                                     None if phone_kg is None else float(phone_kg),
                                     None if object_kg is None else float(object_kg))
        except Exception as exc:  # a refusal, never an exception: portal would kill the server
            return {"refused": str(exc)}
        logging.info("payload: %s", state)
        return {"payload": state}

    def arm(self):
        if self.no_arm:
            return {"step": self.step, "refused": "this bridge was started with --no-arm: it only reads the arm"}
        if not self.robot_ok():
            # A refusal, not an exception: portal treats an exception in a server method as fatal and kills
            # this whole process.
            return {"step": self.step, "refused": f"robot stopped: {FAULT['msg'] or 'motor loop not running'}; "
                                                  "restart the bridge"}
        if self.link_problem:
            logging.warning("arm refused: %s", self.link_problem)
            return {"step": self.step, "refused": f"CAN link not usable: {self.link_problem}"}
        with self.lock:
            self.last_contact = time.monotonic()
            self.target = np.asarray(self.robot.get_joint_pos(), dtype=float).copy()
            self.plan = None
            self.teleop_on, self._engage = False, None
            self.log.clear()  # one log per armed session
            self.armed = True
        logging.info("armed at step %d, holding %s", self.step, np.round(self.target, 3))
        return {"step": self.step, "target": self.target.copy()}

    def disarm(self):
        with self.lock:
            self.armed = False
            self.plan = None
            if self.teleop_on:
                self._stop_teleop("disarmed")
        logging.info("disarmed at step %d (holding last target)", self.step)
        return {"step": self.step}

    def _reject(self, reason, **extra):
        self.stats["chunks_rejected"] += 1
        self.stats["reject_reasons"][reason] = self.stats["reject_reasons"].get(reason, 0) + 1
        logging.warning("chunk rejected: %s %s", reason, extra)
        return {"accepted": False, "reason": reason, "step": self.step, **extra}

    def submit_chunk(self, start_step, actions):
        actions = np.asarray(actions, dtype=float)
        start_step = int(start_step)
        with self.lock:
            self.last_contact = time.monotonic()
            k = self.step
            if not self.robot_ok():
                return self._reject("robot_stopped", fault=FAULT["msg"] or None)
            if not self.armed:
                return self._reject("not_armed")
            if self.teleop_on:
                return self._reject("teleop")
            if actions.ndim != 2 or actions.shape[1] != self.n:
                return self._reject("bad_shape", shape=list(actions.shape), expected=self.n)
            if not np.all(np.isfinite(actions)):
                return self._reject("non_finite")
            first_live = k + 1 - start_step  # index of the first action that is still in the future
            if first_live >= len(actions):
                return self._reject("stale", delay=first_live)
            jump = np.abs(self._clip(actions[max(first_live, 0)]) - self.target)
            if self.gripper_index is not None:
                jump[self.gripper_index] = 0.0  # gripper open/close jumps are expected
            if jump.max() > self.max_jump:
                return self._reject("jump", joint=int(jump.argmax()), rad=float(jump.max()))
            self.plan = actions
            self.plan_start = start_step
            self.stats["chunks_accepted"] += 1
            self.stats["delays"].append(first_live)
        return {"accepted": True, "step": k, "delay": first_live}

    def get_stats(self, reset=False):
        with self.lock:
            s = dict(self.stats)
            n = max(s["armed_ticks"], 1)
            s["err_rms"] = np.sqrt(s.pop("err_sq") / n)
            s["delays"] = np.asarray(s["delays"], dtype=int)
            if reset:
                self.reset_stats()
        return s

    def get_log(self, last_n=0):
        with self.lock:
            rows = list(self.log)[-last_n:] if last_n else list(self.log)
        if not rows:
            return {"step": np.zeros(0, int)}
        return {"step": np.array([r[0] for r in rows]), "desired": np.stack([r[1] for r in rows]),
                "target": np.stack([r[2] for r in rows]), "measured": np.stack([r[3] for r in rows]),
                "velocity": np.stack([r[4] for r in rows]),
                "teleop": np.array([bool(r[5]) if len(r) > 5 else False for r in rows]),
                **({"leader": np.stack([r[6] for r in rows])}
                   if all(len(r) > 6 and r[6] is not None for r in rows) else {})}

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()
        self.thread.join(timeout=1.0)


class GravitySwitch:
    """Our UMI gravity model, installed as i2rt's ``robot.kdl``, with its payload switchable in place."""

    def __init__(self, robot, variant, phone_on=True, phone_kg=0.0):
        self.robot, self.variant = robot, variant
        kdl = gm.load_kdl(variant)
        self.payload = gm.Payload(kdl.model)
        if not self.payload.has_phone:
            logging.warning("%s has no '%s' body: the phone switch does nothing", variant, gm.PHONE_BODY)
        self.payload.set(phone_on=phone_on, phone_kg=phone_kg)
        before = robot.kdl.compute_inverse_dynamics(*self._q0())
        with self._lock():
            robot.kdl = kdl  # i2rt's update() reads self.kdl on every tick, under _state_lock
        after = kdl.compute_inverse_dynamics(*self._q0())
        logging.info("gravity model: %s (%s); at the current pose g(q) %s -> %s N.m", variant,
                     self.payload.state, np.round(before, 2).tolist(), np.round(after, 2).tolist())

    def _lock(self):
        return getattr(self.robot, "_state_lock", None) or threading.Lock()

    def _q0(self):
        q = np.asarray(self.robot.get_joint_pos(), dtype=float)[:6]
        return q, np.zeros(6), np.zeros(6)

    def set(self, phone_on=None, phone_kg=None, object_kg=None) -> dict:
        with self._lock():
            return self.payload.set(phone_on, phone_kg, object_kg).as_dict()

    def describe(self) -> dict:
        return {"variant": self.variant, "payload": self.payload.state.as_dict(),
                "object_max_kg": gm.MAX_OBJECT_KG}


def make_robot(args):
    from i2rt.robots.get_robot import get_yam_robot
    from i2rt.robots.utils import ArmType, GripperType

    factor = None
    if getattr(args, "gravity_factor", ""):
        factor = np.array([float(x) for x in args.gravity_factor.split(",")])
        if len(factor) != 6:
            raise SystemExit("--gravity-factor takes 6 comma-separated values, one per arm joint")
    robot = get_yam_robot(
        channel=args.can_channel,
        arm_type=ArmType.from_string_name(args.arm),
        gripper_type=GripperType.from_string_name(args.gripper),
        sim=args.sim,
        gravity_comp_factor=factor,
    )
    return robot


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--can-channel", default="mac_can:follower",
                   help="follower's CAN channel: mac_can:follower (the Mac's USB, mac_i2rt.py), or a Linux socketcan canN")
    p.add_argument("--arm", default="yam")
    p.add_argument("--gripper", default="linear_4310")
    p.add_argument("--sim", action="store_true", help="MuJoCo SimRobot instead of hardware")
    p.add_argument("--hz", type=float, default=20.0, help="action rate: chunk actions and the step counter, per s")
    p.add_argument("--servo-hz", type=float, default=100.0,
                   help="rate the motors are commanded at, interpolating between actions (rounded to a multiple of --hz)")
    p.add_argument("--max-joint-speed", type=float, default=1.0, help="rad/s per joint")
    p.add_argument("--max-gripper-speed", type=float, default=2.0, help="gripper range (0..1) per second")
    p.add_argument("--max-jump", type=float, default=0.3, help="rad; reject chunks that start this far away")
    p.add_argument("--limit-margin", type=float, default=0.05, help="rad kept clear of each joint limit")
    p.add_argument("--client-timeout", type=float, default=1.0, help="s of client silence before disarming")
    p.add_argument("--end-effector", default=gm.DEFAULT_VARIANT,
                   help="gravity model: a bridge/mjcf/yam_<name>.xml export, or 'stock' for i2rt's own")
    p.add_argument("--no-phone", action="store_true", help="start with the phone off the mount")
    p.add_argument("--phone-kg", type=float, default=0.0, help="the phone's weighed mass (0: the model's)")
    p.add_argument("--gravity-factor", default="",
                   help="6 comma-separated multipliers on the gravity feedforward (default: i2rt's, 1,1.1,1.1,1.2,1,1)")
    p.add_argument("--velocity-ff", type=float, default=1.0,
                   help="scale on the velocity sent with each target (0 = position only, the old behaviour)")
    p.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR), help="where black-box dumps go ('' for none)")
    p.add_argument("--run-name", default="", help="prefix for this run's files (default bridge-<UTC time>)")
    p.add_argument("--leader-channel", default="",
                   help="CAN channel of the leader arm (teaching handle) for teleop, e.g. mac_can:leader")
    p.add_argument("--sim-leader", action="store_true", help="a simulated leader whose pose is set over RPC")
    p.add_argument("--teleop-max-joint-speed", type=float, default=3.0,
                   help="rad/s per joint while teleop drives (above the chunk limit, so the follower keeps up)")
    p.add_argument("--teleop-trail", type=float, default=0.3, help="rad the follower may trail the leader ...")
    p.add_argument("--leader-timeout", type=float, default=0.1, help="s without a leader reading before teleop stops")
    p.add_argument("--no-handle-button", action="store_true", help="the handle's button does not toggle teleop")
    p.add_argument("--no-arm", action="store_true",
                   help="refuse every arm() and teleop: the bridge only reads and mirrors the arm (first runs on new wiring)")
    p.add_argument("--miss-trip", type=int, default=5,
                   help="disarm when the motors miss this many replies within a second (0: never)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger().addHandler(_FaultLogHandler())
    missed = bh.MissedReplies()
    logging.getLogger().addHandler(missed)
    threading.excepthook = _thread_excepthook

    mac = [c for c in (args.can_channel, args.leader_channel) if not args.sim and c.startswith("mac_can:")]
    if mac:
        import mac_i2rt

        mac_i2rt.install()  # before i2rt opens anything: its "socketcan" buses on mac_can: channels go to the Mac bus
        logging.info("CAN on this Mac's USB for %s (mac_i2rt), not socketcan", ", ".join(mac))
    robot = make_robot(args)
    gravity = None
    if not args.sim and args.end_effector != "stock":
        if not hasattr(robot, "kdl"):
            raise SystemExit("this i2rt robot has no MuJoCo gravity model (robot.kdl) to replace")
        gravity = GravitySwitch(robot, args.end_effector, phone_on=not args.no_phone, phone_kg=args.phone_kg)
    ex = ChunkExecutor(robot, args.hz, args.max_joint_speed, args.max_gripper_speed, args.max_jump,
                       args.limit_margin, args.client_timeout, args.velocity_ff, args.servo_hz)
    ex.sim, ex.channel = bool(args.sim), None if args.sim else args.can_channel
    ex.gravity = gravity
    ex.no_arm = args.no_arm
    if args.no_arm:
        logging.info("--no-arm: arming is refused; this bridge only reads the arm")
    if args.sim_leader or args.leader_channel:
        import leader as ld

        ex.leader = ld.SimLeader(ex.target) if args.sim_leader else ld.Leader(args.leader_channel, args.arm)
        ex.teleop_servo_limit = np.full(ex.n, args.teleop_max_joint_speed * ex.servo_dt)
        if ex.gripper_index is not None:
            ex.teleop_servo_limit[ex.gripper_index] = ex.servo_limit[ex.gripper_index]
        ex.teleop_trail, ex.leader_timeout = args.teleop_trail, args.leader_timeout
        ex.handle_button = not args.no_handle_button
        logging.info("leader arm: %s", ex.leader.describe())
    ex.log_dir = Path(args.log_dir).expanduser() if args.log_dir else None
    ex.run = args.run_name or "bridge-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    link_reader = {}
    if ex.channel and ex.channel.startswith("mac_can:"):
        import mac_i2rt

        link_reader = {"read_link": mac_i2rt.read_link}  # the adapter's own error reports; a Mac has no `ip link`
    health = bh.HealthMonitor(ex, ex.channel, missed, miss_trip=args.miss_trip or 10**9, **link_reader)
    logging.info("robot up: %d DOF, gripper index %s, joint limits %s", ex.n, ex.gripper_index,
                 None if ex.joint_limits is None else np.round(ex.joint_limits, 2).tolist())
    ex.start()
    health.start()
    logging.info("logging: health every %.0f s; black boxes to %s as %s-blackbox-*.npz", health.report_every,
                 ex.log_dir, ex.run)

    server = portal.Server(args.port, name="YamBridge")
    server.bind("info", ex.info)
    server.bind("state", ex.state)
    server.bind("arm", ex.arm)
    server.bind("disarm", ex.disarm)
    server.bind("submit_chunk", ex.submit_chunk)
    server.bind("stats", ex.get_stats)
    server.bind("log", ex.get_log)
    server.bind("set_payload", ex.set_payload)
    server.bind("teleop", ex.teleop)
    server.bind("set_sim_leader", ex.set_sim_leader)
    logging.info("YAM bridge listening on 0.0.0.0:%d at %.0f Hz, servo %.0f Hz (%s)", args.port, args.hz,
                 ex.servo_hz, "sim" if args.sim else args.can_channel)
    try:
        server.start(block=True)
    except KeyboardInterrupt:
        pass
    finally:
        ex.disarm()
        health.stop()
        ex.dump_blackbox("exit")
        ex.stop()
        server.close()
        if hasattr(robot, "close"):
            robot.close()
        if ex.leader is not None:
            ex.leader.close()


if __name__ == "__main__":
    main()
