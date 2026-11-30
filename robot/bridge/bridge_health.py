"""The bridge's flight recorder: what it logs so a crash can be explained afterwards, and the guards built on it.

  * read_can_link / link_problem: the SocketCAN link's state and error counters, as `ip -json` reports them.
    A link that's gone (the adapter dropped off USB), down, ERROR-PASSIVE or BUS-OFF is a problem.
  * MissedReplies: counts i2rt's "motor id N motor timeout" warnings per motor. Every motor reply has a
    ~10 ms window. A burst of misses comes before i2rt gives up and stops its motor loop, which drops the arm.
  * BlackBox: the last few seconds of servo ticks (commanded vs measured joints), saved to an .npz in the
    log folder when the motor loop dies, a guard trips, or the bridge exits.
  * HealthMonitor: a thread that watches the link and the misses twice a second. It disarms an armed bridge
    when either goes bad, so the arm holds still instead of finishing a motion on a failing bus. Every
    few seconds it writes one health line, and it fsyncs the log so a crash can't lose the last minutes.

Nothing here talks to the motors: a disarmed bridge keeps commanding the arm to hold where it is.
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import subprocess
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Callable, Optional

import numpy as np

BAD_STATES = ("ERROR-PASSIVE", "BUS-OFF", "STOPPED")


# ------------------------------------------------------------------ CAN link


def parse_ip_link(d: dict) -> dict:
    """One entry of `ip -details -statistics -json link show <can>` -> the fields worth logging."""
    info = d.get("linkinfo", {}) or {}
    data, xs = info.get("info_data", {}) or {}, info.get("info_xstats", {}) or {}
    rx, tx = (d.get("stats64", {}) or {}).get("rx", {}), (d.get("stats64", {}) or {}).get("tx", {})
    return {
        "exists": True,
        "up": d.get("operstate") == "UP" or "UP" in (d.get("flags") or []),
        "state": data.get("state", ""),
        "bus_error": int(xs.get("bus_error", 0)), "error_passive": int(xs.get("error_passive", 0)),
        "bus_off": int(xs.get("bus_off", 0)), "restarts": int(xs.get("restarts", 0)),
        "rx_errors": int(rx.get("errors", 0)), "tx_errors": int(tx.get("errors", 0)),
        "rx_dropped": int(rx.get("dropped", 0)), "tx_dropped": int(tx.get("dropped", 0)),
    }


def read_can_link(channel: str) -> dict:
    try:
        r = subprocess.run(["ip", "-details", "-statistics", "-json", "link", "show", channel],
                           capture_output=True, text=True, timeout=1.0)
    except Exception as exc:  # no `ip` (a Mac running --sim), or it hung
        return {"exists": None, "error": str(exc)}
    if r.returncode != 0:
        return {"exists": False}
    try:
        return parse_ip_link(json.loads(r.stdout)[0])
    except (ValueError, IndexError, KeyError) as exc:
        return {"exists": None, "error": f"unreadable ip output: {exc}"}


def link_problem(link: Optional[dict], channel: str) -> Optional[str]:
    """Why this link can't be trusted to drive the arm, or None. Unknown (no `ip`) is not a problem."""
    if not link or link.get("exists") is None:
        return None
    if link["exists"] is False:
        return f"{channel} is gone (the CAN adapter dropped off USB?)"
    if not link["up"]:
        return f"{channel} is down"
    if link["state"] in BAD_STATES:
        return f"{channel} is {link['state']} ({link['bus_error']} bus errors)"
    return None


def link_summary(link: Optional[dict]) -> str:
    if not link:
        return "n/a"
    if not link.get("exists"):
        return "gone" if link.get("exists") is False else f"unknown ({link.get('error', '')})"
    return (f"{link['state'] or '?'}{'' if link['up'] else ' DOWN'} bus_err={link['bus_error']} "
            f"rx_err={link['rx_errors']} tx_err={link['tx_errors']} drop={link['rx_dropped']}/{link['tx_dropped']}")


# ------------------------------------------------------------------ missed motor replies


class MissedReplies(logging.Handler):
    """Counts i2rt's per-motor reply timeouts from its log warnings (it keeps no counter of its own)."""

    PATTERN = re.compile(r"motor id (\d+) motor timeout")

    def __init__(self):
        super().__init__(logging.WARNING)
        self._lock = threading.Lock()
        self.total: Counter = Counter()
        self._since_take: Counter = Counter()
        self._recent: deque = deque(maxlen=2000)  # (monotonic time, motor id)

    def emit(self, record):
        m = self.PATTERN.search(record.getMessage())
        if m:
            self.note(int(m.group(1)))

    def note(self, motor_id: int, t: Optional[float] = None):
        with self._lock:
            self.total[motor_id] += 1
            self._since_take[motor_id] += 1
            self._recent.append((time.monotonic() if t is None else t, motor_id))

    def take(self) -> Counter:
        """Misses per motor since the last take() (for the periodic health line)."""
        with self._lock:
            c, self._since_take = self._since_take, Counter()
        return c

    def in_last(self, seconds: float, now: Optional[float] = None) -> Counter:
        now = time.monotonic() if now is None else now
        with self._lock:
            return Counter(i for t, i in self._recent if now - t <= seconds)


def format_counts(c: Counter) -> str:
    return " ".join(f"m{k}x{v}" for k, v in sorted(c.items())) or "none"


# ------------------------------------------------------------------ black box


class BlackBox:
    """Ring buffer of the last `seconds` of servo ticks: what was commanded and where the arm was."""

    def __init__(self, seconds: float, rate_hz: float):
        self.rows: deque = deque(maxlen=max(1, int(seconds * rate_hz)))
        self._lock = threading.Lock()
        self.dumps = 0

    def record(self, t: float, step: int, armed: bool, commanded: np.ndarray, measured: np.ndarray):
        with self._lock:
            self.rows.append((t, step, armed, np.array(commanded, dtype=float), np.array(measured, dtype=float)))

    def dump(self, folder: Optional[Path], run: str, reason: str, **meta) -> Optional[Path]:
        """Save the buffer as <folder>/<run>-blackbox-<nn>-<reason>.npz; returns the path (None if no folder)."""
        if folder is None:
            return None
        with self._lock:
            rows = list(self.rows)
            self.dumps += 1
            n = self.dumps
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", reason.lower()).strip("-")[:40] or "dump"
        path = folder / f"{run}-blackbox-{n:02d}-{slug}.npz"
        arrays = {"t": np.zeros(0), "step": np.zeros(0, int), "armed": np.zeros(0, bool)}
        if rows:
            arrays = {"t": np.array([r[0] for r in rows]), "step": np.array([r[1] for r in rows]),
                      "armed": np.array([r[2] for r in rows]), "commanded": np.stack([r[3] for r in rows]),
                      "measured": np.stack([r[4] for r in rows])}
        np.savez_compressed(path, **arrays, meta=json.dumps({"reason": reason, "wall_time": time.time(), **meta},
                                                            default=str))
        return path


def fsync_std():
    """Push stdout/stderr to disk when they're redirected to a file (the bridge log): survives a crash."""
    for fd in (1, 2):
        try:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                os.fsync(fd)
        except OSError:
            pass


def motor_summary(robot) -> str:
    """Lowest supply voltage, hottest motor and any error codes from i2rt's last motor feedback."""
    chain = getattr(robot, "motor_chain", None)
    states = getattr(chain, "state", None)
    if not states:
        return ""
    try:
        volts = [s.voltage for s in states if getattr(s, "voltage", -1) > 0]
        temps = [max(getattr(s, "temp_mos", -1), getattr(s, "temp_rotor", -1)) for s in states]
        errs = {getattr(s, "id", i + 1): getattr(s, "error_code", "0x1") for i, s in enumerate(states)}
        bad = {k: v for k, v in errs.items() if str(v) not in ("0x1", "1")}
        out = []
        if volts:
            out.append(f"V {min(volts):.1f}-{max(volts):.1f}")
        if temps and max(temps) > 0:
            out.append(f"T max {max(temps):.0f}C (m{int(np.argmax(temps)) + 1})")
        if bad:
            out.append("motor errors " + " ".join(f"m{k}={v}" for k, v in bad.items()))
        return " ".join(out)
    except Exception as exc:  # feedback layout changed: say so rather than crash the monitor
        return f"motor state unreadable ({exc})"


# ------------------------------------------------------------------ the monitor thread


class HealthMonitor(threading.Thread):
    """Watches the CAN link and missed replies; trips the executor's guard; writes the periodic health line.

    ex must provide: armed, link_problem (set here), trip(reason), health_fields() -> str, robot.
    """

    def __init__(self, ex, channel: Optional[str], missed: MissedReplies, period: float = 0.5,
                 report_every: float = 5.0, miss_trip: int = 5, miss_window: float = 1.0,
                 read_link: Callable[[str], dict] = read_can_link):
        super().__init__(name="yam-bridge-health", daemon=True)
        self.ex, self.channel, self.missed = ex, channel, missed
        self.period, self.report_every = period, report_every
        self.miss_trip, self.miss_window = miss_trip, miss_window
        self.read_link = read_link
        self.link: Optional[dict] = None
        self._last_state = None
        self._last_report = time.monotonic()
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def check(self, now: Optional[float] = None):
        """One pass: link, misses, guards, and the health line when it's due. Separate from run() for tests."""
        now = time.monotonic() if now is None else now
        if self.channel:
            link = self.read_link(self.channel)
            problem = link_problem(link, self.channel)
            key = (link.get("exists"), link.get("up"), link.get("state"))
            if key != self._last_state:
                if self._last_state is not None or problem or link.get("state") not in ("ERROR-ACTIVE", None):
                    level = logging.ERROR if problem else (logging.WARNING if link.get("state") != "ERROR-ACTIVE"
                                                           else logging.INFO)
                    logging.log(level, "CAN link %s: %s", self.channel, problem or link_summary(link))
                self._last_state = key
            self.link, self.ex.link_problem = link, problem
            if problem and self.ex.armed:
                self.ex.trip(f"CAN link: {problem}")
        recent = self.missed.in_last(self.miss_window, now)
        if self.ex.armed and sum(recent.values()) >= self.miss_trip:
            self.ex.trip(f"motors missing replies ({format_counts(recent)} in {self.miss_window:.0f} s)")
        if now - self._last_report >= self.report_every:
            self._last_report = now
            missed = self.missed.take()
            line = (f"health: {self.ex.health_fields()} | can {link_summary(self.link) if self.channel else 'sim'}"
                    f" | missed replies {format_counts(missed)}")
            ms = motor_summary(self.ex.robot)
            logging.log(logging.WARNING if missed else logging.INFO, line + (f" | {ms}" if ms else ""))

    def run(self):
        while not self._stop.is_set():
            try:
                self.check()
            except Exception as exc:  # the monitor must never take the bridge down
                logging.warning("health monitor: %s", exc)
            fsync_std()
            self._stop.wait(self.period)
