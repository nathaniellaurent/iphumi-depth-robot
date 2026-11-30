"""The Arm tab's gravity calibration: bridge/gravity_check.py's closed loop, run from the console on the armed arm.

The loop is gravity_check.calibrate(), unchanged: four test poses, each approached from below and from above, the
gravity shortfall and friction from the resting errors, one phone mass fitted to them and set in the bridge in steps
of at most 50 g, measured again, up to ROUNDS passes. Every move is checked against the table and for the arm
touching itself before it is sent, by the same code. What this file adds is how it runs inside the console:

  - It never arms the arm: it starts only on an arm you armed, connected, with no teleop, no rollout re-run, no
    policy run and no other console motion going. While it runs the session refuses the other motion controls.
  - Its moves go through ArmLink.submit, as Send's do: each one counts as your input and plays as the console's own
    plan, so the idle guard treats it exactly as it treats a Send.
  - Stop disarms at once: the arm holds where it is. Any other disarm (the status bar's Stop, the idle guard, a
    bridge guard) ends it too, with a message saying so.
  - Each finished run on a bridge with a phone mass is saved in calibration/ (bridge/gravity_calibrations.py). Apply
    sets a saved one's phone mass in the running bridge, also in steps of at most 50 g.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from yam_console import eventlog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bridge"))
import gravity_calibrations as store  # noqa: E402
import gravity_check as gc  # noqa: E402
import gravity_model as gm  # noqa: E402
import iphumi_rollout as ir  # noqa: E402

ROUNDS = 4  # gravity_check.py's defaults
TOLERANCE_RAD = 0.006
SPEED = 0.3
SETTLE_S = 1.2
TABLE_CLEARANCE = 0.05
STEP_KG = 0.05  # largest phone-mass change at a time
STEP_WAIT_S = 0.4  # between two such changes
POLICY_QUIET_S = 3.0  # a policy chunk this recent at the telemetry hub means a policy run is going
I2RT_WRIST_FACTOR = 1.2  # i2rt's default gravity factor on joint 4: with it the mass fit is unreliable
LOG_LINES = 400
SOURCE = "gravity"  # the event log's source


DISARMED = ("the arm was disarmed by something else: the status bar's Stop, the 5-minute idle guard, a bridge safety "
            "guard or another client. It holds where it is")


class _Stopped(gc.Stop):
    pass


class LinkBridge:
    """What gravity_check needs of a bridge, through the console's ArmLink.

    state() reads the bridge directly, and ends the run (an exception) as soon as the arm is not armed, is under
    teleop, or plays a plan this console did not send. submit_chunk goes through ArmLink.submit, so the move is the
    console's own and counts as input for the idle guard."""

    def __init__(self, link, stop: threading.Event) -> None:
        self.link, self._stop = link, stop

    def info(self) -> dict:
        return dict(self.link.snapshot().info or {})

    def state(self) -> dict:
        st = self.link._call("state")
        if self._stop.is_set():
            raise _Stopped("Stop was pressed")
        if not bool(st.get("robot_ok", True)):
            raise RuntimeError(f"the bridge's robot stopped ({st.get('fault') or 'motor loop not running'})")
        if not bool(st["armed"]):
            raise RuntimeError(DISARMED)
        if bool(st.get("teleop", False)):
            raise RuntimeError("teleop was switched on")
        end = st.get("plan_end")
        if end is not None and int(st["step"]) < int(end) and int(st["plan_start"]) not in self.link._own_starts:
            raise RuntimeError("another client sent the arm a move (a policy run?)")
        return st

    def submit_chunk(self, start_step, rows) -> dict:
        if self._stop.is_set():
            raise _Stopped("Stop was pressed")
        r = self.link.submit(int(start_step), np.asarray(rows, dtype=float), "calibration move")
        if r is None:
            r = {"accepted": False, "reason": self.link.snapshot().message}
        if not r.get("accepted") and (r.get("reason") == "not_armed" or not self.link.snapshot().armed):
            # disarmed since the last state()
            raise _Stopped("Stop was pressed") if self._stop.is_set() else RuntimeError(DISARMED)
        return r

    def set_payload(self, phone_on=None, phone_kg=None, object_kg=None) -> dict:
        self.link.touch()
        return self.link._call("set_payload", phone_on, phone_kg, object_kg)


def _plain(v):
    """portal hands back numpy scalars and arrays inside dicts; JSON wants plain values."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, np.generic):
        return v.item()
    return v


def _factors(info: dict) -> Optional[List[float]]:
    f = ((info or {}).get("gains") or {}).get("gravity_comp_factor")
    return None if f is None else [float(v) for v in list(f)[:6]]


def factors_differ(a, b, tol: float = 1e-3) -> bool:
    return a is not None and b is not None and (len(a) != len(b) or any(abs(x - y) > tol for x, y in zip(a, b)))


class GravityCalibration:
    """One calibration (or one Apply) at a time, on its own thread. The session calls intent() and view()."""

    def __init__(self, link, rerun=None, telemetry=None, end_effector: Callable[[], str] = lambda: gm.DEFAULT_VARIANT,
                 loader: Optional[Callable[[str], object]] = None, folder: Optional[Path] = None) -> None:
        self.link, self.rerun, self.telemetry = link, rerun, telemetry
        self._end_effector = end_effector
        self._load = loader
        self.folder = folder
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.kind = ""  # calibrate | measure | apply
        self.status = "idle"  # idle | running | done | stopped | failed
        self.message, self.level = "", "dim"
        self.log: List[str] = []
        self.passes: List[dict] = []
        self.pose: Optional[dict] = None  # {"pass", "pose", "side"} being measured now
        self.result: Optional[dict] = None
        self.t0 = self.t_end = 0.0

    # ---------------------------------------------------------------- state

    @property
    def moving(self) -> bool:
        """A calibration (not an Apply) is running: the console's other motion controls wait."""
        t = self._thread
        return t is not None and t.is_alive() and self.kind in ("calibrate", "measure")

    @property
    def busy(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def prefs(self) -> dict:
        return store.prefs(self.folder)

    def _say(self, text: str, level: str = "dim") -> None:
        with self._lock:
            self.message, self.level = text, level
        eventlog.log(SOURCE, text, {"fault": "error", "warn": "warn"}.get(level, "info"))

    def _line(self, text: str) -> None:
        with self._lock:
            self.log.extend(str(text).split("\n"))
            del self.log[:-LOG_LINES]

    def blocker(self, kind: str = "calibrate") -> str:
        """Why a calibration cannot start now, or "" if it can."""
        s = self.link.snapshot()
        if self.busy:
            return "a calibration or an Apply is already running"
        if not s.connected:
            return "not connected to a bridge"
        if not s.robot_ok:
            return f"the bridge's robot has stopped ({s.fault or 'motor loop not running'})"
        if not s.armed:
            return "the arm is not armed: click Arm first"
        if s.teleop or s.engaging:
            return "teleop is on"
        if self.rerun is not None and self.rerun.status in ("to_start", "playing", "stopping", "returning", "stepping"):
            return "a rollout re-run is moving the arm"
        if s.foreign_plan:
            return "another client is moving the arm (a policy run?)"
        if self._policy_running():
            return "a policy run is sending chunks"
        if s.moving:
            return "the arm is still moving: wait for the move to finish"
        gains = (s.info or {}).get("gains") or {}
        if "kp" not in gains or "gravity_comp_factor" not in gains:
            return "this bridge does not report its gains (kp, gravity factor): nothing to measure against"
        if self.prefs().get("table_z") is None:
            return "type the table height first"
        if not str(self.prefs().get("label") or "").strip():
            return "type a label for this calibration first"
        if kind == "calibrate" and s.payload is not None and not bool(s.payload.get("phone_on", True)):
            return "the phone is off in the bridge's gravity model, so there is no phone mass to adapt: Measure only"
        return ""

    def _policy_running(self) -> bool:
        hub = self.telemetry
        if hub is None:
            return False
        snap = hub.snapshot()
        return bool(snap.chunks) and time.monotonic() - snap.chunks[-1].t_recv < POLICY_QUIET_S

    # --------------------------------------------------------------- intents

    def intent(self, msg: dict) -> None:
        action = str(msg.get("action"))
        try:
            if action in ("calibrate", "measure"):
                self.start(action)
            elif action == "stop":
                self.stop()
            elif action == "apply":
                self.apply(str(msg.get("file")))
            elif action == "current":
                f = msg.get("file")
                store.mark_current(str(f) if f else None, self.folder)
                cal = store.load(str(f), self.folder) if f else None
                self._say(f"The bridge's next Start will use '{cal['label']}'." if cal else
                          "No calibration is current: the bridge's next Start uses its own defaults.", "ok")
            elif action == "start_factors":
                cal = store.load(str(msg.get("file")), self.folder)
                if cal is None or not cal.get("suggested_gravity_factor"):
                    self._say("That calibration suggests no gravity factors.", "warn")
                    return
                store.save_start_factors(cal["suggested_gravity_factor"], cal["file"], self.folder)
                self._say("Saved for the next start: --gravity-factor "
                          + ",".join(f"{v:.2f}" for v in cal["suggested_gravity_factor"])
                          + ". They take effect when you stop and start the bridge.", "ok")
            elif action == "set":
                key, value = str(msg.get("key")), msg.get("value")
                if key == "table_z":
                    v = None if value in (None, "") else float(value)
                    if v is not None and not -0.5 <= v <= 0.5:
                        self._say("The table height must be within 0.5 m of the arm's base.", "warn")
                        return
                    store.set_pref("table_z", v, self.folder)
                elif key == "label":
                    store.set_pref("label", str(value or "").strip()[:60], self.folder)
        except (ValueError, OSError) as exc:
            self._say(f"Not done: {exc}", "fault")

    def start(self, kind: str) -> bool:
        why = self.blocker(kind)
        if why:
            self._say(f"{'Calibrate' if kind == 'calibrate' else 'Measure only'} not started: {why}.", "warn")
            return False
        self._begin(kind)
        self._thread = threading.Thread(target=self._run, args=(kind,), name="gravity-calibration", daemon=True)
        self._thread.start()
        return True

    def _begin(self, kind: str) -> None:
        self._stop.clear()
        with self._lock:
            self.kind, self.status, self.passes, self.pose, self.result = kind, "running", [], None, None
            self.log = []
            self.t0, self.t_end = time.monotonic(), 0.0

    def stop(self) -> None:
        """End it now. A calibration disarms (the arm holds where it is); an Apply stops between two steps."""
        if not self.busy:
            return
        self._stop.set()
        if self.moving:
            self.link.disarm()

    # ----------------------------------------------------------- the run

    def _progress(self, event: dict) -> None:
        if event["event"] == "pass":
            self._say(f"Pass {event['pass']} of {event['rounds']}: measuring the four poses.", "dim")
        with self._lock:
            if event["event"] == "pass":
                self.passes.append({"pass": event["pass"], "rounds": event["rounds"], "phone_kg": event["phone_kg"]})
                self.pose = None
            elif event["event"] == "pose":
                self.pose = {"pass": len(self.passes), "pose": event["pose"], "side": event["side"]}
            elif event["event"] == "analysed" and self.passes:
                self.passes[-1].update({k: v for k, v in event.items() if k not in ("event", "pass")})
                self.pose = None

    def _run(self, kind: str) -> None:
        name = "Calibrate" if kind == "calibrate" else "Measure only"
        try:
            self._run_inner(kind)
        except BaseException as exc:  # noqa: BLE001  the thread must always end with a status
            with self._lock:
                self.status = "stopped" if isinstance(exc, gc.Stop) else "failed"
            self._say(f"{name} stopped: {exc}", "fault")
        finally:
            with self._lock:
                self.t_end, self.pose = time.monotonic(), None

    def _run_inner(self, kind: str) -> None:
        prefs = self.prefs()
        table_z, label = float(prefs["table_z"]), str(prefs["label"]).strip()
        bridge = LinkBridge(self.link, self._stop)
        info = bridge.info()
        hz = float(info["hz"])
        gains = info["gains"]
        kp, factor = np.asarray(gains["kp"], float)[:6], np.asarray(gains["gravity_comp_factor"], float)[:6]
        payload = _plain(bridge.state().get("payload"))
        variant = str(((info.get("gravity_model") or {}).get("variant")) or self._end_effector())
        if not gm.model_path(variant).exists():
            raise RuntimeError(f"no gravity model export for '{variant}' (bridge/mjcf/yam_{variant}.xml)")
        self._say(f"{'Calibrating' if kind == 'calibrate' else 'Measuring'}: loading the {variant} model.", "dim")
        arm = self._load(variant) if self._load is not None else gc.kc.load_arm(end_effector=variant)
        table = ir.TableGuard(arm, table_z, TABLE_CLEARANCE)
        self._line(f"Bridge gains: kp {kp.tolist()}, gravity factor {factor.tolist()}"
                   + (" (simulated arm)" if info.get("sim") else ""))
        self._line("Payload in the bridge's gravity model: "
                   + (f"phone {'on' if payload['phone_on'] else 'off'}, {payload['phone_kg'] * 1000:.0f} g "
                      f"(nominal {payload['phone_nominal_kg'] * 1000:.0f} g), held object "
                      f"{payload['object_kg'] * 1000:.0f} g" if payload else
                      "i2rt's stock model, which this script cannot change"))
        self._say("Moving to the first pose.", "dim")
        out = gc.calibrate(bridge, arm, table, hz, kp, factor, payload, variant, adapt=kind == "calibrate",
                           rounds=ROUNDS, tolerance=TOLERANCE_RAD, speed=SPEED, settle=SETTLE_S, say=self._line,
                           progress=self._progress, stop=self._stop.is_set)
        verdict = out["verdict"]
        if verdict == "stopped":
            with self._lock:
                self.status = "stopped"
            if self._stop.is_set():
                self._say("Stopped: you pressed Stop. The arm is disarmed and holds where it is; nothing more was "
                          "changed.", "warn")
            else:
                self._say(f"Stopped: {out['reason']}.", "fault")
            return
        if not out["history"]:
            with self._lock:
                self.status = "failed"
            self._say(f"Ended before a pass was measured ({verdict}).", "fault")
            return
        payload = _plain(out["payload"])
        summary = gc.summarize(out["history"], verdict, kp, factor, payload, TOLERANCE_RAD)
        gc.print_result(summary, say=self._line)
        record = {
            "label": label, "kind": kind, "verdict": verdict, "end_effector": variant,
            "phone_on": None if payload is None else bool(payload["phone_on"]),
            "phone_kg": None if payload is None else round(float(payload["phone_kg"]), 4),
            "gravity_factor": [round(float(v), 4) for v in factor],
            "table_z": table_z,
            "sag_rad": [round(float(v), 5) for v in summary["sag_rad"]],
            "tolerance_rad": TOLERANCE_RAD,
            "shortfall_nm": [round(float(v), 3) for v in summary["shortfall_nm"]],
            "friction_nm": [round(float(v), 3) for v in summary["friction_nm"]],
            "suggested_gravity_factor": None if summary["suggested_factor"] is None else
            [round(float(v), 2) for v in summary["suggested_factor"]],
            "passes": len(out["history"]),
            "sim": bool(info.get("sim")),
        }
        saved = ""
        if payload is not None:
            record["file"] = saved = store.save(record, self.folder)
        with self._lock:
            self.status, self.result = "done", record
        tail = (f" Saved as '{label}'." if saved else
                " Not saved: this bridge's gravity model has no phone mass (the sim, or the stock model).")
        self._say(f"Result: {verdict}.{tail}", "ok" if verdict in ("calibrated", "measured only") else "warn")

    # ---------------------------------------------------------------- apply

    def apply(self, name: str) -> bool:
        """Set a saved calibration's phone mass in the running bridge, in steps of at most STEP_KG."""
        cal = store.load(name, self.folder)
        s = self.link.snapshot()
        why = ("no such saved calibration" if cal is None else
               "not connected to a bridge" if not s.connected else
               "a calibration or an Apply is already running" if self.busy else
               "this bridge's gravity model has no phone mass (the sim, or the stock model)" if s.payload is None else
               "the calibration has no phone mass" if cal.get("phone_kg") is None else
               (f"it was made with the phone {'on' if cal.get('phone_on') else 'off'} and the bridge has it "
                f"{'on' if s.payload.get('phone_on') else 'off'}: switch the phone first")
               if cal.get("phone_on") is not None and bool(cal["phone_on"]) != bool(s.payload.get("phone_on")) else "")
        if why:
            self._say(f"Not applied: {why}.", "warn")
            return False
        self._begin("apply")
        self._thread = threading.Thread(target=self._apply_run, args=(cal,), name="gravity-apply", daemon=True)
        self._thread.start()
        return True

    def _apply_run(self, cal: dict) -> None:
        target = float(cal["phone_kg"])
        try:
            cur = float(self.link.snapshot().payload["phone_kg"])
            self._line(f"Apply '{cal['label']}': phone {cur * 1000:.0f} g -> {target * 1000:.0f} g")
            while abs(target - cur) > 1e-6:
                if self._stop.is_set():
                    raise gc.Stop(f"Stop was pressed; the phone mass is {cur * 1000:.0f} g")
                cur = float(np.clip(target, cur - STEP_KG, cur + STEP_KG))
                self.link.touch()
                r = self.link._call("set_payload", None, cur, None)
                if r.get("refused"):
                    raise RuntimeError(f"the bridge refused the phone mass: {r['refused']}")
                self._line(f"  phone mass {cur * 1000:.0f} g")
                if abs(target - cur) > 1e-6:
                    time.sleep(STEP_WAIT_S)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self.status = "stopped" if isinstance(exc, gc.Stop) else "failed"
            self._say(f"Apply stopped: {exc}.", "fault")
            return
        finally:
            with self._lock:
                self.t_end = time.monotonic()
        now = _factors(self.link.snapshot().info)
        made = cal.get("gravity_factor")
        text = f"Applied '{cal['label']}': the bridge's phone mass is {target * 1000:.0f} g."
        with self._lock:
            self.status = "done"
        if factors_differ(now, made):
            self._say(text + f" The bridge's gravity factors {_fmt(now)} differ from the ones this calibration was "
                      f"made with, {_fmt(made)}: the mass may not fit them. Factors change only when the bridge "
                      "starts.", "warn")
        else:
            self._say(text, "ok")

    # ----------------------------------------------------------------- view

    def view(self, st) -> dict:
        """The Arm tab's Gravity calibration panel, as data. ``st``: the link's snapshot."""
        prefs = self.prefs()
        info = (st.info or {}) if st.connected else {}
        factors = _factors(info) if st.connected else None
        payload = _plain(st.payload) if st.connected and st.payload is not None else None
        saved = store.all_saved(self.folder)
        plan = store.start_plan(self.folder)
        with self._lock:
            job = {
                "kind": self.kind, "status": self.status if not self.busy else "running", "message": self.message,
                "level": self.level, "log": list(self.log), "passes": [dict(p) for p in self.passes],
                "pose": dict(self.pose) if self.pose else None, "result": self.result,
                "elapsed_s": round((self.t_end or time.monotonic()) - self.t0, 0) if self.t0 else None,
                "rounds": ROUNDS, "tolerance_rad": TOLERANCE_RAD, "speed": SPEED,
            }
        return {
            "connected": bool(st.connected),
            "sim": bool(info.get("sim")) if st.connected else None,
            "armed": bool(st.connected and st.armed),
            "payload": payload,
            "factors": factors,
            "wrist_default": factors is not None and abs(factors[3] - I2RT_WRIST_FACTOR) < 1e-6,
            "last": None if not saved else {"label": saved[0].get("label"), "date": saved[0].get("date"),
                                            "verdict": saved[0].get("verdict")},
            "table_z": prefs.get("table_z"),
            "label": prefs.get("label") or "",
            "blocker": self.blocker("calibrate") if not self.busy else "",
            "measure_blocker": self.blocker("measure") if not self.busy else "",
            "busy": self.busy,
            "job": job,
            "saved": [{
                "file": c["file"], "label": c.get("label"), "date": c.get("date"), "verdict": c.get("verdict"),
                "kind": c.get("kind"), "end_effector": c.get("end_effector"), "phone_on": c.get("phone_on"),
                "phone_kg": c.get("phone_kg"), "gravity_factor": c.get("gravity_factor"), "table_z": c.get("table_z"),
                "sag_rad": c.get("sag_rad"), "tolerance_rad": c.get("tolerance_rad"), "friction_nm": c.get("friction_nm"),
                "suggested_gravity_factor": c.get("suggested_gravity_factor"),
                "current": c["file"] == plan["file"],
                "factors_differ": factors_differ(factors, c.get("gravity_factor")),
            } for c in saved],
            "next_start": plan,
        }


def _fmt(f) -> str:
    return "none" if f is None else ",".join(f"{v:g}" for v in f)
