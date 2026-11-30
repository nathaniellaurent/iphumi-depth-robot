"""Run i2rt on the Mac's own USB, through mac_can.MacGsUsbBus: i2rt expects Linux socketcan.

i2rt opens every CAN bus it uses as python-can's "socketcan" interface: the motor chain
(``DMChainCanInterface``), the startup register checks (``motor_check._open_bus``) and the register tools all
hard-code it. macOS has no socketcan. ``install()`` puts a router in python-can's backend table under that name:
a channel named ``mac_can:<role or USB serial>`` opens a MacGsUsbBus on that adapter, and any other channel goes
to the real socketcan backend exactly as before. i2rt itself is unchanged, so its startup checks (motor types by
gear ratio, control mode, PMAX/VMAX/TMAX) run unchanged, as the same register reads, over the Mac bus.

    mac_can:follower   the follower's adapter (serial in mac_can.ADAPTERS)
    mac_can:leader     the leader's
    mac_can:<serial>   any gs_usb adapter by USB serial

The name has "can" in it on purpose: i2rt decides "is this a socketcan channel" by that substring (the startup
checks refuse a channel without it, and the motor chain picks its socketcan branch on it).

One owner per adapter: if another program (another bridge) holds it, opening fails before anything is sent.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import can

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_can  # noqa: E402

PREFIX = "mac_can:"

_lock = threading.RLock()  # re-entrant: opening a view resolves its adapter under it
_adapters: Dict[str, dict] = {}  # channel -> adapter (USB bus and address), found once per process
_open: Dict[str, "_Adapter"] = {}  # channel -> its claimed adapter and the views open on it
_original: Optional[tuple] = None  # python-can's own socketcan backend entry, before install()


def is_mac_channel(channel) -> bool:
    return isinstance(channel, str) and channel.startswith(PREFIX)


def resolve(channel: str) -> dict:
    """The adapter a ``mac_can:`` channel names. Enumerates USB the first time per channel only: i2rt opens the
    same channel twice at startup (checks, then the chain), and a later scan has nothing new to say."""
    with _lock:
        if channel in _adapters:
            return _adapters[channel]
    name = channel[len(PREFIX):]
    if not name:
        raise can.CanInitializationError(f"{channel!r}: name an adapter, e.g. {PREFIX}follower")
    roles = set(mac_can.adapter_roles().values())
    try:
        adapter = mac_can.find(role=name) if name in roles else mac_can.find(serial=name)
    except mac_can.AdapterNotFound as exc:
        raise can.CanInitializationError(str(exc)) from None
    with _lock:
        _adapters[channel] = adapter
    return adapter


class _Adapter:
    """One claimed adapter (a MacGsUsbBus that keeps no queue of its own) and the views open on it."""

    def __init__(self, channel: str, bitrate: int):
        adapter = resolve(channel)
        try:
            self.bus = mac_can.MacGsUsbBus(adapter, bitrate=bitrate, deliver_errors=False, own_queue=False)
        except can.CanInitializationError:
            with _lock:  # it may have been re-plugged at another USB address: look again next time
                _adapters.pop(channel, None)
            raise
        self.views: list = []


class I2rtMacBus(can.BusABC):
    """What i2rt gets for a ``mac_can:`` channel: the equivalent of one socket on a Linux CAN interface. Every view
    open on a channel in this process shares the one adapter (a USB device can be claimed once) and gets its own
    copy of every frame received; a frame one view sends is looped back to the others, as socketcan does by default.
    i2rt relies on this: the leader's teaching-handle check opens its own bus while the motor chain's is open.
    Error frames never reach recv(); they set the adapter's link state (read_link). The adapter is stopped and
    released when the last view on it closes."""

    def __init__(self, channel: str, bitrate: int = mac_can.BITRATE, **kwargs):
        import queue

        with _lock:
            shared = _open.get(channel)
            if shared is None:
                shared = _Adapter(channel, bitrate)  # may raise: then nothing is registered
                _open[channel] = shared
            self._q: "queue.Queue" = queue.Queue()
            shared.views.append(self)
            shared.bus.attach(self._q)
        self._shared = shared
        self.mac_channel = channel
        self.channel_info = channel
        super().__init__(channel=channel)

    def send(self, msg: can.Message, timeout: Optional[float] = None) -> None:
        shared = self._shared
        if shared is None:
            raise can.CanOperationError("the bus is shut down")
        shared.bus.send(msg, timeout)
        for v in list(shared.views):  # loopback to the other sockets on this interface
            if v is not self:
                v._q.put(can.Message(timestamp=time.time(), arbitration_id=msg.arbitration_id,
                                     is_extended_id=msg.is_extended_id, dlc=msg.dlc, data=bytearray(msg.data),
                                     channel=self.channel_info))

    def _recv_internal(self, timeout: Optional[float]):
        import queue

        try:
            item = self._q.get(timeout=timeout) if timeout else self._q.get_nowait()
        except queue.Empty:
            shared = self._shared
            if shared is None:  # i2rt's close() leaves its motor loop running a moment after the bus is shut
                raise can.CanOperationError("the bus is shut down") from None
            dead = shared.bus.dead
            if dead is not None:
                raise can.CanOperationError(f"receive failed: {dead}") from dead
            return None, False
        if isinstance(item, Exception):
            raise can.CanOperationError(f"receive failed: {item}") from item
        return item, False

    @property
    def link(self) -> dict:
        return self._shared.bus.link

    def shutdown(self) -> None:
        if getattr(self, "_shared", None) is None:
            return
        shared, self._shared = self._shared, None
        last = False
        with _lock:
            shared.bus.detach(self._q)
            if self in shared.views:
                shared.views.remove(self)
            if not shared.views and _open.get(self.mac_channel) is shared:
                del _open[self.mac_channel]
                last = True
        if last:
            shared.bus.shutdown()
        super().shutdown()


def route(channel=None, *args, **kwargs):
    """python-can's "socketcan" interface after install(): ``mac_can:`` channels to the Mac bus, others as before."""
    if is_mac_channel(channel):
        return I2rtMacBus(channel, bitrate=kwargs.get("bitrate") or mac_can.BITRATE)
    if _original is None:
        raise can.CanInitializationError("mac_i2rt.route called before install()")
    module_name, class_name = _original
    import importlib

    return getattr(importlib.import_module(module_name), class_name)(channel, *args, **kwargs)


def install() -> None:
    """Route python-can's socketcan interface through ``route``. Idempotent; affects this process only."""
    global _original
    from can.interfaces import BACKENDS

    entry = (__name__, "route")
    if BACKENDS.get("socketcan") != entry:
        _original = BACKENDS["socketcan"]
        BACKENDS["socketcan"] = entry


def uninstall() -> None:
    global _original
    from can.interfaces import BACKENDS

    if _original is not None:
        BACKENDS["socketcan"] = _original
        _original = None


def read_link(channel: str) -> dict:
    """The adapter's link for bridge_health.HealthMonitor, in place of ``ip link`` (which a Mac does not have)."""
    with _lock:
        shared = _open.get(channel)
    if shared is None:
        return {"exists": None, "error": "not open"}
    return dict(shared.bus.link)
