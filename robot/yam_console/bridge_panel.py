"""The console's Bridge tab: the YAM bridge on this Mac (bridge/macctl.py), driving the arms over USB.

Status refreshes every few seconds on a background thread; buttons run one macctl action at a time on that thread, so
a slow call never stalls the UI. Actions that power the arm (start the bridge) or release it (stop the bridge) take a
second click within a few seconds. A started bridge is its own process: it keeps running when the console restarts,
and a bridge started by hand in a terminal shows here too (and Stop bridge stops it).

Start bridge has a progress card: the command it will run, then macctl.START_STEPS with timings and the bridge's
latest log line, then the outcome (connected, or the error) until the next start.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bridge"))
import macctl  # noqa: E402

from yam_console import eventlog  # noqa: E402

REFRESH_S = 4.0
CONFIRM_S = 5.0
SOURCE = "bridge"  # the event log's source for everything this tab does


def _motor_text(answered: dict, arm: str = "follower") -> str:
    missing = [m for m, ok in answered.items() if not ok]
    lines = [f"motor {m}: {'answers' if ok else 'NO ANSWER'}" for m, ok in answered.items()]
    head = (f"{arm}: all motors answer" if not missing
            else f"{arm}: motors {missing} do not answer: power, cable or E-stop")
    if arm == "leader":
        lines.append("(the teaching handle has no motor: its encoder board is not checked here)")
    return head + "\n" + "\n".join(lines)


START_LABELS = ("Start bridge", "Start sim bridge")


def actions(port: int) -> dict:
    """label -> (call, confirm text or None)."""
    return {
        "Refresh": (None, None),
        "Start bridge": (None, "Click Confirm start: the bridge powers the arm and holds it where it is"),
        "Start sim bridge": (None, None),
        "Stop bridge": (lambda: macctl.stop(port), "Click again: the arm goes limp, so support it first"),
        "Bridge log": (lambda: macctl.logs(40, port), None),
        "Connect Arm tab": (None, None),
        "Check motors": (lambda: _motor_text(macctl.motors("follower", port)), None),
        "Check leader motors": (lambda: _motor_text(macctl.motors("leader", port), "leader"), None),
    }


class BridgePanel:
    """The Bridge tab's logic; the console draws it from ``state()``. ``port``: the bridge's port on this Mac.
    ``on_bridge_started(addr)``: called after a start, to point the Arm tab at the new bridge."""

    def __init__(self, on_bridge_started: Callable[[str], None], port: int = macctl.BRIDGE_PORT,
                 start_thread: bool = True) -> None:
        self._on_bridge_started = on_bridge_started
        self.port = port
        self.actions = actions(port)
        self._lock = threading.Lock()
        self._status: Optional[dict] = None
        self._status_t = 0.0
        self._busy = ""  # action running now
        self._output = ""  # last action's result
        self._pending: Optional[tuple] = None  # (label, deadline) awaiting a confirming second click
        self._queue: list = []
        self._wake = threading.Event()
        # The last start: {label, t0, steps: [(t_done or None)], step, detail, cmd, outcome None|"ok"|"fail", msg}.
        self._start: Optional[dict] = None
        self._changes = eventlog.Changes()  # for the console event log: only what changed
        self._wake.set()  # first status check straight away
        if start_thread:
            self._thread = threading.Thread(target=self._run, name="bridge-panel", daemon=True)
            self._thread.start()

    # ---------------------------------------------------------------- input

    def click(self, label: str) -> None:
        if label not in self.actions:
            return
        _call, confirm = self.actions[label]
        now = time.monotonic()
        with self._lock:
            if label in START_LABELS and self._start and self._start["outcome"] is None:
                return  # already starting; the button is disabled, this is a stale click
            if confirm and not (self._pending and self._pending[0] == label and now < self._pending[1]):
                self._pending = (label, now + CONFIRM_S)
                if label not in START_LABELS:
                    self._output = f"⚠ {confirm}."
                eventlog.log(SOURCE, f"{label}: {confirm}, within {CONFIRM_S:.0f} s", "warn")
                if label == "Start bridge":
                    cmd = macctl.preview(self._status)
                    if cmd:
                        eventlog.log(SOURCE, f"will run: $ {cmd}")
                return
            self._pending = None
            if self._busy or self._queue:
                self._output = f"Busy with {self._busy or self._queue[0]}; try again when it finishes."
                eventlog.log(SOURCE, self._output, "warn")
                return
            self._queue.append(label)
        self._wake.set()

    # --------------------------------------------------------------- worker

    def _run(self) -> None:
        while True:
            self._wake.wait(timeout=REFRESH_S)
            self._wake.clear()
            try:
                self.step()
            except BaseException as exc:  # noqa: BLE001  a dead worker freezes the tab on "busy" with every button off
                eventlog.log(SOURCE, f"Bridge tab worker: {exc!r}", "error")
                with self._lock:
                    self._busy = ""

    def step(self) -> None:
        """One pass of the worker: the queued action, if any, then a status refresh (separate from _run for tests)."""
        with self._lock:
            label = self._queue.pop(0) if self._queue else None
            self._busy = label or ""
        if label in START_LABELS:
            self._run_start(label)
        elif label == "Connect Arm tab":
            addr = f"{macctl.HOST}:{self.port}"
            eventlog.log(SOURCE, f"Connect Arm tab: connecting to the bridge at {addr}")
            self._on_bridge_started(addr)
            with self._lock:
                self._output = f"The Arm tab is connecting to {addr}."
        elif label and label != "Refresh":
            call = self.actions[label][0]
            eventlog.log(SOURCE, f"$ {label} (bridge/macctl.py)")
            failed = False
            try:
                text = str(call())
            except (Exception, SystemExit) as exc:  # BridgeError, USB errors, a CLI's SystemExit: show it, keep going
                text, failed = f"{label} failed: {exc}", True
            with self._lock:
                self._output = text
            eventlog.log(SOURCE, f"{label}: {text}", "error" if failed else "info")
        try:
            st = macctl.status(self.port)
        except Exception as exc:
            st = {"port": self.port, "bridge": {"running": False}, "adapters": None,
                  "problems": [f"status failed: {exc}"]}
        log_status(st, self._changes)
        with self._lock:
            self._status, self._status_t, self._busy = st, time.monotonic(), ""

    def _run_start(self, label: str) -> None:
        n = len(macctl.START_STEPS)
        run = {"label": label, "t0": time.monotonic(), "steps": [None] * n, "step": 0, "detail": "", "cmd": "",
               "outcome": None, "msg": ""}
        with self._lock:
            self._start = run

        def progress(step: int, detail: str) -> None:
            with self._lock:
                now = time.monotonic()
                for i in range(step):
                    run["steps"][i] = run["steps"][i] or now
                run["step"] = step
                if step == 1:
                    run["cmd"] = detail
                    eventlog.log(SOURCE, f"$ {detail}")
                else:
                    run["detail"] = detail

        try:
            text = macctl.start(sim=label == "Start sim bridge", progress=progress, port=self.port)
            addr = f"{macctl.HOST}:{self.port}"
            progress(3, f"connecting to {addr}")
            self._on_bridge_started(addr)
            progress(n, "")
            outcome, msg = "ok", f"{text}. The Arm tab is connecting to {addr}."
        except Exception as exc:
            outcome, msg = "fail", str(exc)
        with self._lock:
            run["outcome"], run["msg"], run["t_end"] = outcome, msg, time.monotonic()
            self._output = msg if outcome == "ok" else f"{label} failed: {msg}"
        eventlog.log(SOURCE, self._output, "info" if outcome == "ok" else "error")

    # ----------------------------------------------------------------- view

    def state(self) -> dict:
        """Everything the Bridge tab shows, as data."""
        with self._lock:
            st, busy, out, t = self._status, self._busy, self._output, self._status_t
            run, pending = dict(self._start or {}), self._pending
            if pending and time.monotonic() > pending[1]:
                self._pending = pending = None
                if out.startswith("⚠"):
                    self._output = out = ""
        now = time.monotonic()
        steps = []
        if run:
            t_prev = run["t0"]
            for i, name in enumerate(macctl.START_STEPS):
                t_done = run["steps"][i]
                if t_done:
                    steps.append({"name": name, "state": "done", "s": round(t_done - t_prev, 1)})
                    t_prev = t_done
                elif i == run["step"] and run["outcome"] is None:
                    steps.append({"name": name, "state": "current", "s": round(now - t_prev)})
                elif i == run["step"] and run["outcome"] == "fail":
                    steps.append({"name": name, "state": "failed", "s": None})
                else:
                    steps.append({"name": name, "state": "todo", "s": None})
        return {
            "port": self.port,
            "status": st,
            "checked_s": round(now - t, 0) if t else None,
            "busy": busy,
            "output": out,
            "confirm": {"label": pending[0], "s": math.ceil(pending[1] - now), "text": self.actions[pending[0]][1]}
            if pending else None,
            "start": None if not run else {
                "label": run["label"], "outcome": run["outcome"], "msg": run["msg"], "cmd": run["cmd"],
                "detail": run["detail"], "elapsed_s": round(run.get("t_end", now) - run["t0"], 1), "steps": steps,
            },
            "preview_cmd": macctl.preview(st),
            "calibration": macctl.gravity_calibrations.start_plan(),  # the phone mass and factors Start bridge passes
            "actions": list(self.actions),
        }


# ----------------------------------------------------------------- event log


def status_summary(st: dict) -> str:
    """One line for macctl.status(): the bridge, its link, the adapters."""
    b = st.get("bridge") or {}
    if b.get("running"):
        kind = "sim" if b.get("sim") else ("follower + leader" if b.get("leader") else "follower")
        flags = [w for w, on in (("listening", b.get("listening")), ("ARMED", b.get("armed"))) if on]
        if b.get("robot_ok") is False:
            flags.append(f"ROBOT STOPPED ({b.get('fault') or 'motor loop not running'})")
        parts = [f"bridge running ({kind}, pid {b.get('pid')}) {' '.join(flags)}".strip()]
        can = (b.get("health") or {}).get("can")
        if can:
            parts.append(f"can {can.split(' ')[0]}")
    else:
        parts = ["bridge stopped"]
        if st.get("adapters") is not None:
            roles = sorted(a["role"] for a in st["adapters"])
            parts.append("adapters " + (", ".join(roles) if roles else "NONE"))
    return " | ".join(parts)


def log_status(st: dict, changes: eventlog.Changes) -> None:
    """What the status poll found, logged only when it changed."""
    summary = status_summary(st)
    if changes.changed("status", summary):
        bad = any(w in summary for w in ("ROBOT STOPPED", "NONE", "BUS-OFF", "ERROR-PASSIVE"))
        eventlog.log(SOURCE, summary, "warn" if bad else "info")
    for p in changes.new_items("problems", st.get("problems", [])):
        if p != "bridge is not running: start":
            eventlog.log(SOURCE, "problem: " + p, "warn")
