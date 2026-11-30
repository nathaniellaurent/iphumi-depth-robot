"""The YAM's CAN adapters, driven from macOS directly over USB (libusb): no VM, no socketcan.

The two candleLight adapters (follower, leader) speak the gs_usb protocol. ``MacGsUsbBus`` is a python-can bus on
one of them; mac_i2rt.py hands it to i2rt, so the bridge (yam_bridge_server.py) runs on the Mac. Measured on the
arms: i2rt's motor loop at ~275 Hz with 0 missed replies, ~15% of a core per arm for the bus. (Through the old UTM VM,
QEMU's emulated USB cost the Mac one to three cores for the same frames.)

The CLI checks an adapter without the bridge:

    .venv-i2rt/bin/python bridge/mac_can.py list                        # adapters this Mac sees, by role
    .venv-i2rt/bin/python bridge/mac_can.py listen --role follower      # passive: frames on the bus for 5 s
    .venv-i2rt/bin/python bridge/mac_can.py ping --role follower        # which motors answer, round trip
    .venv-i2rt/bin/python bridge/mac_can.py bench --role follower       # i2rt's load: rate, latency, CPU

Nothing here moves the arm. ``listen`` puts the adapter in listen-only mode (it does not even acknowledge
frames). ``ping`` and ``bench`` send only DM register *reads* of ESC_ID (broadcast id 0x7FF, command 0x33),
the same query as the console's Check motors: no enable, no torque, no writes. A motor reads its register
whether or not it is enabled.

Before running it:
  * Stop the bridge first (console Bridge tab, or macctl.py stop): a USB device has one owner, and while the
    bridge holds the adapter nothing else can open it.
  * The arm needs power for its motors to answer, and nothing else: no bridge, no console Arm.
  * Needs libusb (brew install libusb) and pyusb + gs_usb in this venv.
"""

from __future__ import annotations

import argparse
import os
import resource
import statistics
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import can

sys.path.insert(0, str(Path(__file__).resolve().parent))

BITRATE = 1_000_000  # the YAM's bus
CAN_BROADCAST = 0x7FF  # DM register commands go to this id; replies echo the motor id and register in the data
CMD_READ = 0x33
REG_ESC_ID = 8  # the motor's own CAN id: a read that is always safe and whose value we know
I2RT_HZ = 250  # i2rt's motor loop (i2rt/motor_drivers/dm_driver.py CONTROL_FREQ)


ADAPTERS = {  # role -> USB serial of its candleLight adapter (`mac_can.py list` shows the serials plugged in)
    "follower": os.environ.get("YAM_FOLLOWER_SERIAL", ""),
    "leader": os.environ.get("YAM_LEADER_SERIAL", ""),
}


def adapter_roles() -> Dict[str, str]:
    """USB serial -> role ("follower", "leader")."""
    return {serial: role for role, serial in ADAPTERS.items() if serial}


# ----------------------------------------------------------------------------------------- adapters


def scan() -> List[dict]:
    """Every gs_usb adapter this Mac sees: serial, role, USB bus and address."""
    from gs_usb.gs_usb import GsUsb

    roles = adapter_roles()
    out = []
    for dev in GsUsb.scan():
        serial = str(dev.serial_number)
        out.append({"serial": serial, "role": roles.get(serial, "?"), "bus": dev.bus, "address": dev.address,
                    "name": str(dev)})
    return out


class AdapterNotFound(LookupError):
    """No gs_usb adapter with the asked-for serial is plugged in."""


def find(role: Optional[str] = None, serial: Optional[str] = None) -> dict:
    serial = serial or {r: s for s, r in adapter_roles().items()}.get(role or "", "")
    for a in scan():
        if a["serial"] == serial:
            return a
    raise AdapterNotFound(f"no gs_usb adapter with serial {serial or '?'} ({role or 'by serial'}) on this Mac. "
                     "Is it plugged in? `mac_can.py list` shows what the Mac sees.")


FRAME = 20  # a gs_usb frame without a hardware timestamp; 24 with one


def parse_frame(data: bytes) -> Optional[tuple]:
    """(echo_id, can_id, dlc, data) from one gs_usb USB read, or None if it is too short to be a frame. Reads of 20
    and 24 bytes (with a hardware timestamp) both parse: the header and payload are the first 20 bytes."""
    if len(data) < FRAME:
        return None
    echo_id, can_id, dlc, _channel, _flags, _reserved = struct.unpack_from("<2I4B", data, 0)
    return echo_id, can_id, dlc, bytes(data[12:20])


class MacGsUsbBus(can.BusABC):
    """A python-can bus on one candleLight adapter, made for macOS. python-can's own gs_usb bus (through the gs_usb
    package) does three things that break here:

      * start() resets the device and detaches its "kernel driver". macOS has no CAN driver bound to these
        adapters, and detaching needs root (or the entitlement UTM has), so an ordinary process gets Access denied.
      * it reads exactly 24 bytes per frame when the device offers hardware timestamps, and fails on any other size.
      * it hands the adapter's echo of every frame we send back as if it came from the bus. A DM register request
        echoes the motor id and register, so its echo would pass for the motor's reply.

    This one opens the device by USB bus and address without a detach, starts it without hardware timestamps
    (times are taken on the Mac), parses 20- or 24-byte reads, drops echoes, and always stops the device on close.
    ``listen_only``: the adapter neither acknowledges nor sends anything.

    Bus errors the adapter reports (error frames) always update ``link``, the controller's state in the fields
    bridge_health reads from ``ip link`` on Linux. ``deliver_errors`` also hands them to recv() (bench counts them);
    False keeps them out of it, as a Linux socketcan socket does unless asked: i2rt takes the first frame it
    receives as a motor's reply, and an error frame's id could pass for one.
    """

    ECHO_NONE = 0xFFFFFFFF  # echo_id of a frame that came from the bus, not an echo of ours
    TX_SLOTS = 10  # frames in flight at once (echo ids 0..9), as Linux's gs_usb driver

    def __init__(self, adapter: dict, bitrate: int = BITRATE, listen_only: bool = False,
                 deliver_errors: bool = True, own_queue: bool = True, **kwargs):
        import usb.core
        import usb.util
        from gs_usb.constants import GS_CAN_MODE_LISTEN_ONLY, GS_CAN_MODE_NORMAL
        from gs_usb.gs_usb import _GS_USB_BREQ_MODE, GS_CAN_MODE_START, DeviceMode, GsUsb

        self._usb_util = usb.util
        self._usb_error = usb.core.USBError
        dev = GsUsb.find(bus=adapter["bus"], address=adapter["address"])
        if dev is None:
            raise can.CanInitializationError(f"no gs_usb device at usb bus {adapter['bus']} address {adapter['address']}")
        self.dev = dev
        self._started = False
        self.deliver_errors = deliver_errors
        # Where received frames go: this bus's own recv() queue (own_queue), and every queue attach()ed, so several
        # readers in one process can each see every frame, as sockets on one Linux CAN interface do (mac_i2rt.py).
        self._own_queue = own_queue
        self._sinks: tuple = ()
        self._dead: Optional[Exception] = None  # the USB error that stopped the reader: the adapter is gone
        self.link = new_link()
        # Echo ids: a pool of TX_SLOTS, each taken by a frame we send and freed when the adapter echoes it back,
        # as Linux's gs_usb driver does (GS_MAX_TX_URBS = 10). Some adapter firmware keeps the id in a small field
        # or uses it as a slot index: counting up forever jammed the leader's "Multiboard" adapter at frame 4,096.
        import collections
        import threading

        self._free_ids = collections.deque(range(self.TX_SLOTS))
        self._tx_cond = threading.Condition()
        self._timeout_error = usb.core.USBTimeoutError
        # Claim the interface before sending the adapter anything. macOS lets control requests (stop, bit timing,
        # start) through to a device another program owns (a running bridge, or a VM); doing those first would
        # reset that owner's CAN channel under it. If the claim is refused, nothing has been touched.
        try:
            usb.util.claim_interface(dev.gs_usb, 0)
        except usb.core.USBError as exc:
            self._release()
            raise can.CanInitializationError(
                f"the adapter is in use by another program ({exc}): most likely a bridge is running on it "
                "(console Bridge tab, or bridge/macctl.py status). Stop it, then try again. Nothing was sent "
                "to it.") from exc
        try:
            dev.stop()  # a run that crashed may have left it started
            cap = dev.device_capability
            # gs_usb's own set_bitrate knows only 48 and 80 MHz adapters and silently does nothing on others (the
            # bus would then sit at the wrong speed and every motor would look silent): compute from the real clock.
            bt = can.BitTiming.from_sample_point(f_clock=cap.fclk_can, bitrate=bitrate, sample_point=87.5)
            dev.set_timing(prop_seg=1, phase_seg1=bt.tseg1 - 1, phase_seg2=bt.tseg2, sjw=bt.sjw, brp=bt.brp)
            if listen_only and not (cap.feature & GS_CAN_MODE_LISTEN_ONLY):
                raise can.CanInitializationError("this adapter has no listen-only mode; not listening in normal mode")
            flags = GS_CAN_MODE_LISTEN_ONLY if listen_only else GS_CAN_MODE_NORMAL
            dev.device_flags = flags  # no hardware timestamps: 20-byte frames
            dev.gs_usb.ctrl_transfer(0x41, _GS_USB_BREQ_MODE, 0, 0, DeviceMode(GS_CAN_MODE_START, flags).pack())
            self._started = True
        except can.CanInitializationError:
            self._release()
            raise
        except usb.core.USBError as exc:
            self._release()
            hint = (" Is the adapter open in another program (a running bridge)?"
                    if exc.errno in (13, 16) else "")
            raise can.CanInitializationError(f"could not start the adapter: {exc}.{hint}") from exc
        self.channel_info = f"gs_usb {adapter.get('serial', '')}"
        super().__init__(channel=self.channel_info, **kwargs)
        self._start_reader()
        # Drop whatever the adapter was still holding from before (an earlier run's last replies): they would
        # otherwise pass for answers to this run's first requests.
        time.sleep(0.05)
        while not self._rx.empty():
            self._rx.get_nowait()

    def send(self, msg: can.Message, timeout: Optional[float] = None) -> None:
        if not self._started:  # shut down (i2rt's close() leaves its motor loop sending): fail now, not per slot
            raise can.CanOperationError("the bus is shut down")
        wait = timeout if timeout else 0.1
        with self._tx_cond:  # a free echo id: at most TX_SLOTS frames in flight, as the Linux driver allows
            if not self._tx_cond.wait_for(lambda: self._free_ids, timeout=wait):
                raise can.CanOperationError(f"all {self.TX_SLOTS} transmit slots busy for {wait * 1e3:.0f} ms: "
                                            "the adapter is not echoing sent frames (bus down?)")
            echo_id = self._free_ids.popleft()
        data = bytes(msg.data) + bytes(8 - len(msg.data))
        frame = struct.pack("<2I4B8s", echo_id, msg.arbitration_id, msg.dlc, 0, 0, 0, data)
        try:
            self.dev.gs_usb.write(0x02, frame, int(wait * 1000))
        except self._usb_error as exc:
            self._release_id(echo_id)
            raise can.CanOperationError(f"send failed: {exc}") from exc

    def _release_id(self, echo_id: int) -> None:
        with self._tx_cond:
            if echo_id < self.TX_SLOTS and echo_id not in self._free_ids:
                self._free_ids.append(echo_id)
                self._tx_cond.notify()

    # ------------------------------------------------------------------ receiving
    # The adapter queues what it hears (and an echo of every frame we send) until the Mac reads it. Reading only
    # while waiting for a reply leaves a few frames behind each cycle; they pile up until the adapter's queue
    # overflows ("rx/tx overflow" error frames, every reply dropped for ~0.2 s). So a thread reads continuously,
    # the way the Linux driver keeps transfers pending, and recv() takes from its queue.

    def _start_reader(self) -> None:
        import queue
        import threading

        self._rx: "queue.Queue" = queue.Queue()
        self._reading = threading.Event()
        self._reading.set()
        self._reader = threading.Thread(target=self._read_loop, name="gs_usb-reader", daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        while self._reading.is_set():
            try:
                data = self.dev.gs_usb.read(0x81, 64, 20)
            except self._timeout_error:
                continue
            except self._usb_error as exc:  # never report a dead adapter as a quiet bus
                if self._reading.is_set():
                    self._dead = exc
                    self.link = {**self.link, "exists": False, "up": False, "error": str(exc)}
                    self._deliver(exc)
                return
            parsed = parse_frame(bytes(data))
            if parsed is None:
                continue
            if parsed[0] != self.ECHO_NONE:  # the echo of a frame we sent: it went out, its id is free again
                self._release_id(parsed[0])
                continue
            _echo, can_id, dlc, payload = parsed
            if can_id & 0x20000000:
                self.link = note_error_frame(self.link, can_id & 0x1FFFFFFF, payload)
                if not self.deliver_errors:
                    continue
            self._deliver(can.Message(timestamp=time.time(), arbitration_id=can_id & 0x1FFFFFFF,
                                     is_extended_id=bool(can_id & 0x80000000),
                                     is_error_frame=bool(can_id & 0x20000000),  # the adapter saw a bus error
                                     dlc=dlc, data=bytearray(payload[:dlc]), channel=self.channel_info))

    def _deliver(self, item) -> None:
        if self._own_queue:
            self._rx.put(item)
        for q in self._sinks:
            q.put(item)

    def attach(self, q) -> None:
        """Also put every received frame (and a receive failure) on queue ``q``."""
        self._sinks = self._sinks + (q,)

    def detach(self, q) -> None:
        self._sinks = tuple(x for x in self._sinks if x is not q)

    @property
    def dead(self) -> Optional[Exception]:
        """The USB error that stopped the reader (the adapter is gone), or None."""
        return self._dead

    def _recv_internal(self, timeout: Optional[float]):
        import queue

        try:
            item = self._rx.get(timeout=timeout) if timeout else self._rx.get_nowait()
        except queue.Empty:
            if self._dead is not None:  # every later receive fails too: a gone adapter is never a quiet bus
                raise can.CanOperationError(f"receive failed: {self._dead}") from self._dead
            return None, False
        if isinstance(item, Exception):
            raise can.CanOperationError(f"receive failed: {item}") from item
        return item, False

    def _release(self) -> None:
        try:
            self._usb_util.release_interface(self.dev.gs_usb, 0)
        except Exception:
            pass
        try:
            self._usb_util.dispose_resources(self.dev.gs_usb)
        except Exception:
            pass

    def shutdown(self) -> None:
        if getattr(self, "_reader", None) is not None:
            self._reading.clear()
            self._reader.join(timeout=1.0)
            self._reader = None
        if self._started:
            self.dev.stop()
            self._started = False
        self.link = {**self.link, "up": False, "state": "STOPPED"}
        self._release()
        super().shutdown()


def open_bus(adapter: dict, bitrate: int = BITRATE, listen_only: bool = False) -> can.BusABC:
    """A python-can bus on that exact adapter (found by USB bus and address, not scan order)."""
    return MacGsUsbBus(adapter, bitrate, listen_only)


# ----------------------------------------------------------------------------------------- bus errors

# Linux SocketCAN error-frame classes (linux/can/error.h), which candleLight adapters report: in the frame's id.
ERR_CLASSES = [(0x001, "tx timeout"), (0x002, "lost arbitration"), (0x004, "controller"), (0x008, "protocol"),
               (0x010, "transceiver"), (0x020, "no ACK"), (0x040, "BUS-OFF"), (0x080, "bus error"),
               (0x100, "restarted")]
# data[1] for "controller": the adapter's own state.
CTRL_STATES = [(0x01, "rx overflow"), (0x02, "tx overflow"), (0x04, "rx warning"), (0x08, "tx warning"),
               (0x10, "rx passive"), (0x20, "tx passive"), (0x40, "active again")]


def new_link() -> dict:
    """A started adapter's link, in the fields bridge_health.parse_ip_link gives for a Linux CAN interface.
    tx_errors / rx_errors are the controller's current transmit / receive error counters (TEC / REC)."""
    return {"exists": True, "up": True, "state": "ERROR-ACTIVE", "bus_error": 0, "rx_errors": 0, "tx_errors": 0,
            "rx_dropped": 0, "tx_dropped": 0, "error_frames": 0}


def note_error_frame(link: dict, cls: int, payload: bytes) -> dict:
    """The link after one error frame (``cls``: its id without flag bits), as Linux's CAN core would track it:
    BUS-OFF, the controller's own state report, or failing that the error counters (96 warning, 128 passive)."""
    d = bytes(payload) + bytes(8 - len(payload))
    out = dict(link)
    out["error_frames"] = link.get("error_frames", 0) + 1
    if cls & (0x008 | 0x080):  # protocol violation / bus error
        out["bus_error"] = link.get("bus_error", 0) + 1
    if cls & 0x004:
        out["rx_dropped"] = link.get("rx_dropped", 0) + (1 if d[1] & 0x01 else 0)
        out["tx_dropped"] = link.get("tx_dropped", 0) + (1 if d[1] & 0x02 else 0)
    tec, rec = d[6], d[7]
    out["tx_errors"], out["rx_errors"] = tec, rec
    if cls & 0x040:
        out["state"] = "BUS-OFF"
    elif cls & 0x100:
        out["state"] = "ERROR-ACTIVE"  # the controller restarted after a bus-off
    elif cls & 0x004 and d[1] & 0x30:
        out["state"] = "ERROR-PASSIVE"
    elif cls & 0x004 and d[1] & 0x0C:
        out["state"] = "ERROR-WARNING"
    elif cls & 0x004 and d[1] & 0x40:
        out["state"] = "ERROR-ACTIVE"
    elif link.get("state") != "BUS-OFF":  # only a restart ends a bus-off
        top = max(tec, rec)
        out["state"] = "ERROR-PASSIVE" if top >= 128 else "ERROR-WARNING" if top >= 96 else "ERROR-ACTIVE"
    return out


def describe_error(msg: can.Message) -> str:
    """'no ACK, bus error; tec 128 rec 0' from a CAN error frame (data[6], data[7]: transmit / receive error
    counters; 128 = error-passive, 256 = bus-off)."""
    cls = msg.arbitration_id & 0x1FFFFFFF
    parts = [name for bit, name in ERR_CLASSES if cls & bit] or [f"class 0x{cls:x}"]
    d = bytes(msg.data) + bytes(8 - len(msg.data))
    if cls & 0x004:
        states = [name for bit, name in CTRL_STATES if d[1] & bit]
        if states:
            parts.append("(" + ", ".join(states) + ")")
    return f"{', '.join(parts)}; tec {d[6]} rec {d[7]}"


# ----------------------------------------------------------------------------------------- reads


def read_request(motor_id: int, reg: int = REG_ESC_ID) -> can.Message:
    return can.Message(arbitration_id=CAN_BROADCAST, data=bytearray([motor_id, 0, CMD_READ, reg, 0, 0, 0, 0]),
                       is_extended_id=False)


def is_reply(msg: can.Message, motor_id: int, reg: int = REG_ESC_ID) -> bool:
    """A register reply echoes the motor id in data[0] and the register in data[3] (see i2rt's
    dm_motor_registers._tx_rx): every motor's replies share one arbitration id, so the echo is what matches."""
    d = msg.data
    return len(d) == 8 and d[0] == motor_id and d[3] == reg


def read_register(bus: can.BusABC, motor_id: int, reg: int = REG_ESC_ID, timeout: float = 0.02) -> Optional[tuple]:
    """(uint32 value, round trip in s) or None if the motor did not answer within ``timeout``."""
    while bus.recv(0) is not None:  # drop anything stale from before this request
        pass
    t0 = time.perf_counter()
    bus.send(read_request(motor_id, reg))
    deadline = t0 + timeout
    while True:
        left = deadline - time.perf_counter()
        if left <= 0:
            return None
        msg = bus.recv(left)
        if msg is not None and is_reply(msg, motor_id, reg):
            return struct.unpack("<I", bytes(msg.data[4:8]))[0], time.perf_counter() - t0


def ping(bus: can.BusABC, ids=range(1, 8), timeout: float = 0.05) -> Dict[int, Optional[float]]:
    """Motor id -> round trip (s) of an ESC_ID read, or None for no answer (or an answer with the wrong id)."""
    out = {}
    for m in ids:
        r = read_register(bus, m, REG_ESC_ID, timeout)
        out[m] = r[1] if (r is not None and r[0] == m) else None
    return out


@dataclass
class Bench:
    seconds: float
    target_hz: float
    motors: List[int]
    cycles: int = 0
    reads: int = 0
    missed: int = 0
    late_cycles: int = 0  # cycles that took longer than their period
    rtts: List[float] = field(default_factory=list)
    cpu_s: float = 0.0
    missed_by_motor: Dict[int, int] = field(default_factory=dict)
    missed_by_second: Dict[int, int] = field(default_factory=dict)  # second of the run -> misses in it
    error_frames: int = 0  # bus errors the adapter reported (bit errors, missing ACKs, ...)
    errors: List[tuple] = field(default_factory=list)  # (seconds into the run, description) of each error frame
    miss_spans: List[tuple] = field(default_factory=list)  # (first, last) seconds of each run of missing replies

    @property
    def hz(self) -> float:
        return self.cycles / self.seconds if self.seconds else 0.0

    @property
    def cpu_percent(self) -> float:
        return 100.0 * self.cpu_s / self.seconds if self.seconds else 0.0

    def percentile(self, q: float) -> float:
        if not self.rtts:
            return float("nan")
        s = sorted(self.rtts)
        return s[min(len(s) - 1, int(q * len(s)))]

    def report(self) -> str:
        frames = 2 * self.reads / self.seconds if self.seconds else 0.0
        return (f"{self.cycles} cycles in {self.seconds:.1f} s: {self.hz:.0f} Hz (target {self.target_hz:.0f}), "
                f"{self.late_cycles} late\n"
                f"  {self.reads} reads of motors {self.motors}: {self.missed} missed, ~{frames:.0f} CAN frames/s\n"
                f"  round trip: median {self.percentile(0.5) * 1e3:.2f} ms, p99 {self.percentile(0.99) * 1e3:.2f} ms, "
                f"max {max(self.rtts, default=float('nan')) * 1e3:.2f} ms\n"
                f"  this process: {self.cpu_percent:.0f}% of a CPU core"
                + (f"\n  missed by motor: " + ", ".join(f"{m}: {n}" for m, n in sorted(self.missed_by_motor.items()))
                   + "\n  missed by second: " + " ".join(str(self.missed_by_second.get(i, 0))
                                                       for i in range(int(self.seconds) + 1))
                   if self.missed else "")
                + f"\n  bus error frames: {self.error_frames}"
                + "".join(f"\n  replies stopped {a:.3f} s to {b:.3f} s ({(b - a) * 1e3:.0f} ms)"
                          for a, b in self.miss_spans)
                + self._error_timeline())

    def _error_timeline(self, keep: int = 12) -> str:
        """The first and last few error frames, deduplicated in a row, with their times."""
        if not self.errors:
            return ""
        rows, last = [], None
        for t, text in self.errors:
            if text != last:
                rows.append((t, text, 1))
                last = text
            else:
                t0, txt, n = rows[-1]
                rows[-1] = (t0, txt, n + 1)
        shown = rows if len(rows) <= keep else rows[: keep // 2] + [None] + rows[-keep // 2:]
        lines = ["\n  error frames, in order:"]
        for r in shown:
            lines.append("    ..." if r is None else f"    {r[0]:7.3f} s  {r[1]}" + (f"  (x{r[2]})" if r[2] > 1 else ""))
        return "\n".join(lines)


def bench(bus: can.BusABC, motors: List[int], hz: float = I2RT_HZ, seconds: float = 5.0) -> Bench:
    """i2rt's bus load without moving anything. Each cycle sends a register read to every motor back to back, then
    collects the replies (until all are in or the cycle's time is up), at ``hz`` cycles a second: the same frames per
    cycle as i2rt's motor loop (one command out, one reply back per motor). Round trip: each motor's request to its
    reply. A reply still missing when the cycle ends is a miss."""
    out = Bench(seconds=seconds, target_hz=hz, motors=list(motors))
    period = 1.0 / hz
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter()
    next_t = start
    while True:
        now = time.perf_counter()
        if now - start >= seconds:
            break
        if now < next_t:
            time.sleep(next_t - now)
        cycle_start = time.perf_counter()
        sent: Dict[int, float] = {}
        for m in motors:
            bus.send(read_request(m))
            sent[m] = time.perf_counter()
        out.reads += len(motors)
        waiting = set(motors)
        deadline = cycle_start + period
        while waiting:
            left = deadline - time.perf_counter()
            if left <= 0:
                break
            msg = bus.recv(left)
            if msg is None:
                continue
            if msg.is_error_frame:
                out.error_frames += 1
                out.errors.append((time.perf_counter() - start, describe_error(msg)))
                continue
            m = msg.data[0] if len(msg.data) == 8 else None
            if m in waiting and is_reply(msg, m):
                out.rtts.append(time.perf_counter() - sent[m])
                waiting.discard(m)
        out.missed += len(waiting)
        for m in waiting:
            out.missed_by_motor[m] = out.missed_by_motor.get(m, 0) + 1
        if waiting:
            sec = int(cycle_start - start)
            out.missed_by_second[sec] = out.missed_by_second.get(sec, 0) + len(waiting)
            t = cycle_start - start
            if out.miss_spans and t - out.miss_spans[-1][1] < 2.5 * period:
                out.miss_spans[-1] = (out.miss_spans[-1][0], t)
            else:
                out.miss_spans.append((t, t))
        out.cycles += 1
        # Waiting out the cycle for a missing reply is not lateness; overrunning the cycle's slot is.
        if time.perf_counter() - cycle_start > period * 1.1:
            out.late_cycles += 1
        next_t += period
        if next_t < time.perf_counter() - period:  # fell far behind: don't try to catch up in a burst
            next_t = time.perf_counter()
    out.seconds = time.perf_counter() - start
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    out.cpu_s = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    return out


def listen(bus: can.BusABC, seconds: float = 5.0) -> Dict[int, int]:
    """Arbitration id -> frames seen. Open the bus listen-only: the adapter then neither acknowledges nor sends."""
    counts: Dict[int, int] = {}
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        msg = bus.recv(0.1)
        if msg is not None:
            counts[msg.arbitration_id] = counts.get(msg.arbitration_id, 0) + 1
    return counts


# ----------------------------------------------------------------------------------------- CLI


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["list", "listen", "ping", "bench"])
    p.add_argument("--role", default="follower", help="adapter by role (ADAPTERS): follower or leader")
    p.add_argument("--serial", default="", help="adapter by USB serial instead of role")
    p.add_argument("--motors", default="", help="motor ids, e.g. 1-7 or 1,2,3 (default: 1-7 follower, 1-6 leader)")
    p.add_argument("--hz", type=float, default=I2RT_HZ, help="bench: cycles a second (i2rt runs 250)")
    p.add_argument("--seconds", type=float, default=5.0)
    a = p.parse_args()

    if a.command == "list":
        found = scan()
        if not found:
            print("no gs_usb adapters on this Mac (unplugged?)")
        for d in found:
            print(f"  {d['role']:9s} serial {d['serial']}  usb bus {d['bus']} address {d['address']}  {d['name']}")
        return

    try:
        adapter = find(None if a.serial else a.role, a.serial or None)
    except AdapterNotFound as exc:
        raise SystemExit(str(exc))
    if a.motors:
        if "-" in a.motors:
            lo, hi = (int(x) for x in a.motors.split("-"))
            motors = list(range(lo, hi + 1))
        else:
            motors = [int(x) for x in a.motors.split(",")]
    else:
        motors = list(range(1, 7 if adapter["role"] == "leader" else 8))

    try:
        bus = open_bus(adapter, listen_only=a.command == "listen")
    except can.CanInitializationError as exc:
        raise SystemExit(f"{adapter['role']}: {exc}")
    try:
        if a.command == "listen":
            counts = listen(bus, a.seconds)
            total = sum(counts.values())
            print(f"{adapter['role']}: {total} frames in {a.seconds:.0f} s ({total / a.seconds:.0f}/s), listen-only")
            for cid, n in sorted(counts.items()):
                print(f"  id 0x{cid:03x}: {n}")
        elif a.command == "ping":
            res = ping(bus, motors)
            missing = [m for m, rtt in res.items() if rtt is None]
            print(f"{adapter['role']}: " + ("all motors answer" if not missing else f"motors {missing} do not answer"))
            for m, rtt in res.items():
                print(f"  motor {m}: " + (f"answers, {rtt * 1e3:.2f} ms round trip" if rtt is not None else "NO ANSWER"))
        else:
            print(bench(bus, motors, a.hz, a.seconds).report())
    finally:
        bus.shutdown()


if __name__ == "__main__":
    main()
