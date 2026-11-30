"""Run the YAM bridge on this Mac: status, start, stop, its log, and a motor check. Replaces the VM's vmctl.py.

The bridge (yam_bridge_server.py) drives the arms over the Mac's own USB (mac_i2rt.py): the follower on
mac_can:follower and, when its adapter is plugged in, the leader on mac_can:leader for teleop. start() runs it as its
own process in its own session, so it keeps running when the console restarts (--reload) or its terminal closes;
stop() sends it Ctrl+C's signal so it disarms and closes the motors. Each run logs to logs/bridge-<UTC time>.log, and
logs/bridge.log points at the newest.

    .venv-i2rt/bin/python bridge/macctl.py status
    .venv-i2rt/bin/python bridge/macctl.py motors [--role leader]   # only with the bridge stopped: it owns the adapter
    .venv-i2rt/bin/python bridge/macctl.py start [--sim]
    .venv-i2rt/bin/python bridge/macctl.py logs
    .venv-i2rt/bin/python bridge/macctl.py stop

A bridge started by hand in a terminal is found too (any yam_bridge_server.py on this port), and stop() stops it.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gravity_calibrations  # noqa: E402
import mac_can  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PYTHON = REPO / ".venv-i2rt" / "bin" / "python"
LOG_DIR = REPO / "logs"
LATEST_LOG = LOG_DIR / "bridge.log"  # a symlink to the newest run's log
BRIDGE_PORT = int(os.environ.get("YAM_BRIDGE_PORT", "11400"))
HOST = "127.0.0.1"
GRIPPER = "linear_4310"
KEEP_RUNS = 40  # run logs kept in logs/; older ones are deleted at each start
START_STEPS = ("Check the adapters", "Launch the bridge", "Wait for it to listen", "Connect the Arm tab")


class BridgeError(RuntimeError):
    pass


# ------------------------------------------------------------------ the bridge process


def _bridge_processes(port: int = BRIDGE_PORT) -> List[dict]:
    """yam_bridge_server.py processes serving ``port``: [{pid, args}]. A bridge without --port serves 11400."""
    try:
        out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return []
    found = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if "yam_bridge_server.py" not in cmd or "python" not in cmd or not pid.isdigit():
            continue
        if cmd.lstrip().startswith(("/bin/sh", "sh ", "bash", "zsh", "/Applications/Claude.app")):
            continue  # a shell or launcher wrapping the command, not the bridge itself
        m = re.search(r"--port[ =](\d+)", cmd)
        if (int(m.group(1)) if m else 11400) == port:
            found.append({"pid": int(pid), "args": cmd})
    return found


def _listening(port: int = BRIDGE_PORT) -> bool:
    try:
        with socket.create_connection((HOST, port), timeout=0.3):
            return True
    except OSError:
        return False


def _ask_bridge(port: int = BRIDGE_PORT) -> dict:
    """The bridge's own word on its robot: armed, robot_ok, fault. A running process can hold a dead motor loop.

    Asks info(), never state(): state() counts as a client's heartbeat and would hold off the bridge's disarm on a
    silent client. A bridge older than these info() fields reports them as unknown (None)."""
    from yam_bridge_client import YamBridge

    b = YamBridge(HOST, port, timeout=2.0)
    try:
        s = b.info()
    finally:
        b.close()
    unwrap = lambda v: None if v is None else bool(v)  # noqa: E731  portal returns bools as numpy arrays
    return {"armed": unwrap(s.get("armed")), "robot_ok": unwrap(s.get("robot_ok")), "fault": s.get("fault") or ""}


_HEALTH = re.compile(r"health: .*?\| can (?P<can>[^|]*?)\s*\| missed replies (?P<missed>[^|]*?)\s*(\||$)")


def _last_health(log: Path) -> dict:
    """From the newest health line of a run log: the CAN link, missed replies, motor loop rate and CPU."""
    try:
        tail = log.read_text(errors="replace").splitlines()[-200:]
    except OSError:
        return {}
    for line in reversed(tail):
        if "health:" in line:
            out = {"line": line.split(" INFO ", 1)[-1].split(" WARNING ", 1)[-1]}
            m = _HEALTH.search(line)
            if m:
                out["can"], out["missed"] = m.group("can"), m.group("missed")
            for key, pat in (("loop_hz", r"motor loop (\d+) Hz"), ("cpu", r"\| cpu (\d+)%")):
                m = re.search(pat, line)
                if m:
                    out[key] = int(m.group(1))
            return out
    return {}


def status(port: int = BRIDGE_PORT, scan: Optional[Callable[[], List[dict]]] = None) -> dict:
    """Everything the console's Bridge tab shows. Never raises: problems come back in the "problems" list.

    The USB adapters are enumerated only while no bridge runs (the bridge holds them then, and shows its link in
    its health line instead)."""
    st: Dict = {"port": port, "problems": [], "adapters": None, "bridge": {"running": False}}
    procs = _bridge_processes(port)
    b = st["bridge"]
    if procs:
        b.update(running=True, pid=procs[0]["pid"], args=procs[0]["args"], listening=_listening(port),
                 sim="--sim" in procs[0]["args"], leader="--leader-channel" in procs[0]["args"],
                 ours=_is_ours(procs[0]["pid"]))
        if len(procs) > 1:
            st["problems"].append(f"{len(procs)} bridges on port {port}: pids {[p['pid'] for p in procs]}")
        if b["listening"]:
            try:
                b.update(_ask_bridge(port))
            except Exception as exc:
                st["problems"].append(f"the bridge is listening but did not answer state(): {exc}")
            if b.get("robot_ok") is False:
                st["problems"].append(f"the bridge's robot has stopped ({b.get('fault') or 'motor loop not running'}): "
                                      "fix the cause, then stop and start the bridge")
        log = _log_of(b)
        if log is not None:
            b["log"] = str(log)
            b["health"] = _last_health(log)
    else:
        try:
            st["adapters"] = (scan or mac_can.scan)()
        except Exception as exc:
            st["problems"].append(f"could not list the USB adapters: {exc}")
        else:
            roles = {a["role"] for a in st["adapters"]}
            if "follower" not in roles:
                st["problems"].append("the follower's CAN adapter is not plugged into this Mac "
                                      f"(USB serial {mac_can.ADAPTERS['follower']})")
        st["problems"].append("bridge is not running: start")
    return st


def _is_ours(pid: int) -> bool:
    try:
        return int((LOG_DIR / "bridge.pid").read_text().split()[0]) == pid
    except (OSError, ValueError, IndexError):
        return False


def _log_of(b: dict) -> Optional[Path]:
    """The run log of the running bridge: from its --run-name if it has one in logs/, else none (a terminal run)."""
    m = re.search(r"--run-name[ =](\S+)", b.get("args", ""))
    if m and (LOG_DIR / f"{m.group(1)}.log").exists():
        return LOG_DIR / f"{m.group(1)}.log"
    return LATEST_LOG if b.get("ours") and LATEST_LOG.exists() else None


# ------------------------------------------------------------------ actions


def bridge_args(sim: bool = False, leader: bool = True, gripper: str = GRIPPER, port: int = BRIDGE_PORT) -> List[str]:
    """The bridge's arguments. ``leader``: also read the leader arm (teleop)."""
    if sim:
        return ["--sim", "--port", str(port)]
    args = ["--can-channel", "mac_can:follower", "--gripper", gripper, "--port", str(port)]
    return args + (["--leader-channel", "mac_can:leader"] if leader else [])


def calibration_args() -> List[str]:
    """--phone-kg and --gravity-factor from the calibration marked current in the console (gravity_calibrations.py);
    [] when none is marked, and the bridge starts with its own defaults."""
    return gravity_calibrations.start_plan()["args"]


def start_command(args: List[str], run: str = "bridge-<UTC time>") -> str:
    """What start() runs, as one line (shown by the console before and while it runs)."""
    return (f"{PYTHON.relative_to(REPO)} -u bridge/yam_bridge_server.py {' '.join(args)} --log-dir logs "
            f"--run-name {run} > logs/{run}.log 2>&1")


def preview(st: Optional[dict] = None) -> str:
    """The command Start bridge would run now, or "" if it can't (no follower adapter)."""
    adapters = (st or {}).get("adapters")
    if adapters is None:
        return start_command(bridge_args() + calibration_args())
    roles = {a["role"] for a in adapters}
    return start_command(bridge_args(leader="leader" in roles) + calibration_args()) if "follower" in roles else ""


def _prune_logs() -> None:
    runs = sorted(LOG_DIR.glob("bridge-*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in runs[KEEP_RUNS:]:
        p.unlink(missing_ok=True)
    boxes = sorted(LOG_DIR.glob("*-blackbox-*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in boxes[3 * KEEP_RUNS:]:
        p.unlink(missing_ok=True)


def start(sim: bool = False, gripper: str = GRIPPER, progress: Optional[Callable[[int, str], None]] = None,
          wait_s: float = 45.0, port: int = BRIDGE_PORT, scan: Optional[Callable[[], List[dict]]] = None) -> str:
    """Start the bridge as its own process, logging to logs/<run>.log, and wait until it listens (or fails).
    On the arm (not the sim) it gets the phone mass and gravity factors of the calibration marked current.

    progress(step, detail), if given, is called as it moves through START_STEPS[0..2] (indices). Step 1's detail is
    the command."""
    say = progress or (lambda step, detail: None)
    say(0, "looking for a running bridge and the USB adapters")
    if _bridge_processes(port):
        raise BridgeError(f"a bridge is already running on port {port}")
    if _listening(port):
        raise BridgeError(f"something else is listening on port {port}")
    leader = False
    if not sim:
        roles = {a["role"] for a in (scan or mac_can.scan)()}
        if "follower" not in roles:
            raise BridgeError("the follower's CAN adapter is not plugged into this Mac "
                              f"(USB serial {mac_can.ADAPTERS['follower']})")
        leader = "leader" in roles
    LOG_DIR.mkdir(exist_ok=True)
    run = ("sim-" if sim else "bridge-") + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    log = LOG_DIR / f"{run}.log"
    args = bridge_args(sim, leader, gripper, port) + ([] if sim else calibration_args())
    say(1, start_command(args, run))
    if LATEST_LOG.is_symlink() or not LATEST_LOG.exists():
        LATEST_LOG.unlink(missing_ok=True)
        LATEST_LOG.symlink_to(log.name)
    _prune_logs()
    with open(log, "ab") as out:
        proc = subprocess.Popen([str(PYTHON), "-u", "bridge/yam_bridge_server.py", *args, "--log-dir", str(LOG_DIR),
                                 "--run-name", run], cwd=REPO, stdout=out, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    (LOG_DIR / "bridge.pid").write_text(f"{proc.pid} {run}\n")
    t0 = time.monotonic()
    say(2, f"waiting for 'YAM bridge listening' in {_short(log)}")
    while time.monotonic() - t0 < wait_s:
        time.sleep(0.5)
        lines = log.read_text(errors="replace").strip().splitlines()
        if any("YAM bridge listening" in ln for ln in lines):
            return "bridge started: " + next(ln for ln in reversed(lines) if "YAM bridge listening" in ln)
        if proc.poll() is not None:
            raise BridgeError(f"the bridge exited (code {proc.returncode}) while starting:\n" + "\n".join(lines[-8:]))
        say(2, lines[-1] if lines else "no output yet")
    raise BridgeError(f"the bridge did not report listening within {wait_s:.0f} s; see {_short(log)}")


def stop(port: int = BRIDGE_PORT, wait_s: float = 15.0) -> str:
    """Stop the bridge with Ctrl+C's signal so it disarms and closes the motors. The arm goes limp."""
    procs = _bridge_processes(port)
    if not procs:
        return "no bridge running"
    for p in procs:
        try:
            os.kill(p["pid"], signal.SIGINT)
        except ProcessLookupError:
            pass
    t0 = time.monotonic()
    while time.monotonic() - t0 < wait_s:
        if not _bridge_processes(port):
            return "bridge stopped"
        time.sleep(0.25)
    for p in _bridge_processes(port):  # it ignored Ctrl+C: end it (i2rt does not get to close the motors)
        os.kill(p["pid"], signal.SIGTERM)
    time.sleep(1.0)
    if _bridge_processes(port):
        raise BridgeError("the bridge did not stop")
    return "bridge stopped (it did not answer Ctrl+C within %.0f s, so it was terminated)" % wait_s


def logs(n: int = 40, port: int = BRIDGE_PORT) -> str:
    procs = _bridge_processes(port)
    log = _log_of({"args": procs[0]["args"], "ours": _is_ours(procs[0]["pid"])}) if procs else (
        LATEST_LOG if LATEST_LOG.exists() else None)
    if log is None:
        return ("this bridge was started in a terminal: its log is in that terminal" if procs
                else "no bridge log yet: start the bridge")
    lines = log.read_text(errors="replace").splitlines()[-int(n):]
    return f"{_short(log)}:\n" + "\n".join(lines)


def _short(path: Path) -> str:
    """A path relative to the repo when it is in it."""
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def motors(role: str = "follower", port: int = BRIDGE_PORT) -> Dict[int, bool]:
    """Which motors answer a register read (read-only: mac_can ping). Needs the bridge stopped: it owns the adapter."""
    if _bridge_processes(port):
        raise BridgeError("stop the bridge first: it holds the adapter (its health line shows the motors while it runs)")
    try:
        adapter = mac_can.find(role=role)
    except mac_can.AdapterNotFound as exc:
        raise BridgeError(str(exc)) from None
    ids = range(1, 7 if role == "leader" else 8)
    bus = mac_can.open_bus(adapter)
    try:
        return {m: rtt is not None for m, rtt in mac_can.ping(bus, ids).items()}
    finally:
        bus.shutdown()


# ------------------------------------------------------------------ CLI


def _print_status(st: dict) -> None:
    b = st["bridge"]
    if b["running"]:
        kind = "sim" if b.get("sim") else ("follower + leader" if b.get("leader") else "follower")
        print(f"bridge pid {b['pid']} ({kind}) {'listening' if b.get('listening') else 'starting'} on {st['port']}"
              + ("" if b.get("robot_ok") is not False else f"  ROBOT STOPPED: {b.get('fault')}"))
        if b.get("health", {}).get("line"):
            print("  " + b["health"]["line"])
    for a in st.get("adapters") or []:
        print(f"  adapter {a['role']:9s} serial {a['serial']}  usb bus {a['bus']} address {a['address']}")
    for p in st["problems"]:
        print(f"  ! {p}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["status", "start", "stop", "logs", "motors"])
    p.add_argument("--sim", action="store_true", help="start: MuJoCo sim instead of the arms")
    p.add_argument("--role", default="follower", choices=list(mac_can.ADAPTERS), help="motors: which arm")
    p.add_argument("-n", type=int, default=40, help="logs: lines")
    a = p.parse_args()
    try:
        if a.command == "status":
            _print_status(status())
        elif a.command == "start":
            print(start(sim=a.sim, progress=lambda i, d: print(f"[{START_STEPS[i]}] {d}", flush=True)))
        elif a.command == "stop":
            print(stop())
        elif a.command == "logs":
            print(logs(a.n))
        else:
            res = motors(a.role)
            missing = [m for m, ok in res.items() if not ok]
            print(f"{a.role}: " + ("all motors answer" if not missing else f"motors {missing} do not answer"))
    except BridgeError as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
