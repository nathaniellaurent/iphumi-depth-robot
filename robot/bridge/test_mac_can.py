"""mac_can.py against a simulated bus: fake DM motors answer ESC_ID reads the way real ones do (one stays silent),
so ping and bench run end to end without an adapter. Nothing here touches USB.

    .venv-i2rt/bin/python -m pytest bridge/test_mac_can.py -q
"""

import os
import struct
import sys
import threading
import time
import uuid

import can
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import mac_can as mc  # noqa: E402


class FakeMotors:
    """Answers DM register reads on a virtual bus: data echoes the motor id and register, value in bytes 4:8."""

    def __init__(self, channel, ids, silent=(), delay_s=0.0):
        self.bus = can.Bus(interface="virtual", channel=channel)
        self.ids, self.silent, self.delay = set(ids), set(silent), delay_s
        self.writes = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        while not self._stop.is_set():
            msg = self.bus.recv(0.05)
            if msg is None or msg.arbitration_id != mc.CAN_BROADCAST:
                continue
            d = msg.data
            if d[2] != mc.CMD_READ:
                self.writes += 1  # anything but a read would be a write: the probe must never send one
                continue
            m, reg = d[0], d[3]
            if m not in self.ids or m in self.silent:
                continue
            if self.delay:
                time.sleep(self.delay)
            value = m if reg == mc.REG_ESC_ID else 0
            reply = bytearray([m, 0, mc.CMD_READ, reg]) + bytearray(struct.pack("<I", value))
            self.bus.send(can.Message(arbitration_id=0x10 + m, data=reply, is_extended_id=False))

    def close(self):
        self._stop.set()
        self._t.join(1.0)
        self.bus.shutdown()


@pytest.fixture
def rig():
    channel = f"mac-can-{uuid.uuid4().hex}"
    motors = FakeMotors(channel, ids=range(1, 8), silent={5})
    host = can.Bus(interface="virtual", channel=channel)
    yield host, motors
    host.shutdown()
    motors.close()


def test_request_is_a_register_read_and_reply_matching():
    req = mc.read_request(3)
    assert req.arbitration_id == 0x7FF and list(req.data) == [3, 0, 0x33, 8, 0, 0, 0, 0]
    good = can.Message(arbitration_id=0x13, data=bytearray([3, 0, 0x33, 8, 3, 0, 0, 0]))
    other_motor = can.Message(arbitration_id=0x14, data=bytearray([4, 0, 0x33, 8, 4, 0, 0, 0]))
    assert mc.is_reply(good, 3) and not mc.is_reply(other_motor, 3)
    assert not mc.is_reply(can.Message(arbitration_id=0x13, data=bytearray([3, 0])), 3)  # short frame


def test_ping_finds_the_silent_motor(rig):
    host, motors = rig
    res = mc.ping(host, range(1, 8))
    assert [m for m, rtt in res.items() if rtt is None] == [5]
    assert all(rtt is not None and rtt < 0.05 for m, rtt in res.items() if m != 5)
    assert motors.writes == 0  # read-only


def test_bench_runs_at_rate_and_counts_misses(rig):
    host, motors = rig
    b = mc.bench(host, [1, 2, 3], hz=100, seconds=1.0)
    assert 85 <= b.hz <= 105
    assert b.missed == 0 and b.reads == 3 * b.cycles
    assert b.percentile(0.5) < 0.01
    assert "round trip" in b.report()
    b5 = mc.bench(host, [4, 5], hz=50, seconds=0.5)
    assert b5.missed == b5.cycles  # motor 5 never answers
    assert b5.missed_by_motor == {5: b5.cycles} and sum(b5.missed_by_second.values()) == b5.missed
    assert "missed by motor: 5:" in b5.report() and "bus error frames: 0" in b5.report()
    assert motors.writes == 0


def test_find_matches_serial_to_role(monkeypatch):
    monkeypatch.setattr(mc, "adapter_roles", lambda: {"AAA": "follower", "BBB": "leader"})
    monkeypatch.setattr(mc, "scan", lambda: [
        {"serial": "BBB", "role": "leader", "bus": 1, "address": 4, "name": "x"},
        {"serial": "AAA", "role": "follower", "bus": 1, "address": 7, "name": "y"},
    ])
    assert mc.find(role="follower")["address"] == 7  # by serial, whatever the scan order
    with pytest.raises(mc.AdapterNotFound):
        mc.find(role="nope")


# ------------------------------------------------------------------ the macOS gs_usb bus, against a fake adapter


class FakeUsb:
    """A candleLight's USB side: echoes every frame it is sent (echo_id kept), and answers DM register reads for
    motors in ``ids`` (not ``silent``), alternating 20- and 24-byte reads as a timestamp-capable adapter can."""

    def __init__(self, ids=range(1, 8), silent=(5,)):
        import usb.core

        self.err = usb.core.USBError
        self.ids, self.silent = set(ids), set(silent)
        self.queue, self.modes, self.writes = [], [], []
        self.n = 0

    def ctrl_transfer(self, bm, req, value, index, data):
        self.modes.append((req, bytes(data)))

    def write(self, ep, frame, timeout):
        self.writes.append(bytes(frame))
        echo_id, can_id, dlc = struct.unpack_from("<2IB", frame, 0)
        payload = frame[12:20]
        self.queue.append(frame)  # the adapter's echo of our own frame
        if can_id == mc.CAN_BROADCAST and payload[2] == mc.CMD_READ and payload[0] in self.ids - self.silent:
            m, reg = payload[0], payload[3]
            reply = bytes([m, 0, mc.CMD_READ, reg]) + struct.pack("<I", m if reg == mc.REG_ESC_ID else 0)
            self.queue.append(struct.pack("<2I4B8s", 0xFFFFFFFF, 0x10 + m, 8, 0, 0, 0, reply))

    def read(self, ep, size, timeout):
        import usb.core

        if not self.queue:
            time.sleep(min(timeout, 2) / 1000)  # a real adapter blocks in libusb for the timeout
            raise usb.core.USBTimeoutError("timed out", 60, 60)
        self.n += 1
        frame = self.queue.pop(0)
        return frame + (b"\0\0\0\0" if self.n % 2 else b"")  # every other read carries a hardware timestamp


class FakeCap:
    def __init__(self, listen_only=True):
        self.fclk_can = 170_000_000  # not 48 or 80 MHz: gs_usb's set_bitrate would silently do nothing
        self.feature = 1 if listen_only else 0


class FakeDev:
    def __init__(self, listen_only=True):
        self.gs_usb = FakeUsb()
        self.device_capability = FakeCap(listen_only)
        self.timing = None
        self.stopped = 0

    def stop(self):
        self.stopped += 1

    def set_timing(self, **kw):
        self.timing = kw


@pytest.fixture
def fake_adapter(monkeypatch):
    import usb.util
    from gs_usb import gs_usb as g

    monkeypatch.setattr(usb.util, "claim_interface", lambda d, i: None)
    dev = FakeDev()
    monkeypatch.setattr(g.GsUsb, "find", classmethod(lambda cls, bus, address: dev))
    monkeypatch.setattr(mc.MacGsUsbBus, "_release", lambda self: None)
    return dev


def test_parse_frame_takes_20_or_24_bytes():
    f = struct.pack("<2I4B8s", 0xFFFFFFFF, 0x15, 8, 0, 0, 0, bytes(range(8)))
    assert mc.parse_frame(f) == (0xFFFFFFFF, 0x15, 8, bytes(range(8)))
    assert mc.parse_frame(f + b"\1\2\3\4")[3] == bytes(range(8))  # with a hardware timestamp
    assert mc.parse_frame(f[:12]) is None  # too short


def test_mac_bus_ignores_its_own_echoes_and_finds_the_silent_motor(fake_adapter):
    bus = mc.open_bus({"bus": 0, "address": 1, "serial": "X"})
    res = mc.ping(bus, range(1, 8), timeout=0.01)
    assert [m for m, rtt in res.items() if rtt is None] == [5]  # an echo of the request never passes for a reply
    assert all(struct.unpack_from("<2IB", w, 0)[1] == mc.CAN_BROADCAST for w in fake_adapter.gs_usb.writes)
    assert all(w[12 + 2] == mc.CMD_READ for w in fake_adapter.gs_usb.writes)  # reads only
    t = fake_adapter.timing
    assert t["brp"] * (1 + t["phase_seg1"] + t["prop_seg"] + t["phase_seg2"]) * 1_000_000 == 170_000_000
    bus.shutdown()
    assert fake_adapter.stopped >= 2  # once before starting (a crashed run), once on close


def test_listen_only_is_refused_without_the_feature(monkeypatch):
    import usb.util
    from gs_usb import gs_usb as g

    monkeypatch.setattr(usb.util, "claim_interface", lambda d, i: None)
    dev = FakeDev(listen_only=False)
    monkeypatch.setattr(g.GsUsb, "find", classmethod(lambda cls, bus, address: dev))
    monkeypatch.setattr(mc.MacGsUsbBus, "_release", lambda self: None)
    with pytest.raises(can.CanInitializationError, match="listen-only"):
        mc.open_bus({"bus": 0, "address": 1}, listen_only=True)
    assert not any(req == 2 and data[:4] == struct.pack("<I", 1) for req, data in dev.gs_usb.modes)  # never started


def test_pipelined_bench_holds_250_hz_through_the_mac_bus(fake_adapter):
    fake_adapter.gs_usb.silent = set()  # every motor answers, as on the real follower
    bus = mc.open_bus({"bus": 0, "address": 1, "serial": "X"})
    b = mc.bench(bus, list(range(1, 8)), hz=250, seconds=1.0)
    bus.shutdown()
    assert b.hz > 240 and b.late_cycles < b.cycles * 0.05
    assert b.missed == 0 and len(b.rtts) == 7 * b.cycles


def test_an_adapter_owned_elsewhere_is_never_touched(monkeypatch):
    """Held by another program (a running bridge): the claim is refused, and no stop / timing / start request reaches the device."""
    import usb.core
    import usb.util
    from gs_usb import gs_usb as g

    dev = FakeDev()

    def refuse(d, i):
        raise usb.core.USBError("Access denied (insufficient permissions)", 13, 13)

    monkeypatch.setattr(usb.util, "claim_interface", refuse)
    monkeypatch.setattr(g.GsUsb, "find", classmethod(lambda cls, bus, address: dev))
    monkeypatch.setattr(mc.MacGsUsbBus, "_release", lambda self: None)
    with pytest.raises(can.CanInitializationError, match="in use by another program"):
        mc.open_bus({"bus": 1, "address": 1})
    assert dev.stopped == 0 and dev.timing is None and dev.gs_usb.modes == []


def test_a_real_receive_error_is_not_a_quiet_bus(fake_adapter):
    import usb.core

    bus = mc.open_bus({"bus": 0, "address": 1, "serial": "X"})

    def denied(ep, size, timeout):
        raise usb.core.USBError("Access denied (insufficient permissions)", 13, 13)

    fake_adapter.gs_usb.read = denied
    with pytest.raises(can.CanOperationError, match="receive failed"):
        bus.recv(0.01)
    bus.shutdown()


def test_adapter_error_frames_are_flagged(fake_adapter):
    bus = mc.open_bus({"bus": 0, "address": 1, "serial": "X"})
    fake_adapter.gs_usb.queue.append(struct.pack("<2I4B8s", 0xFFFFFFFF, 0x20000004, 8, 0, 0, 0, bytes(8)))
    msg = bus.recv(0.01)
    assert msg is not None and msg.is_error_frame
    bus.shutdown()


def test_error_frames_are_described():
    busoff = can.Message(arbitration_id=0x040, is_error_frame=True, data=bytearray([0, 0, 0, 0, 0, 0, 255, 0]))
    assert mc.describe_error(busoff) == "BUS-OFF; tec 255 rec 0"
    passive = can.Message(arbitration_id=0x004 | 0x020, is_error_frame=True, data=bytearray([0, 0x20, 0, 0, 0, 0, 136, 0]))
    assert mc.describe_error(passive) == "controller, no ACK, (tx passive); tec 136 rec 0"
    b = mc.Bench(seconds=3.0, target_hz=250, motors=[1])
    b.errors = [(2.1, "no ACK; tec 8 rec 0"), (2.11, "no ACK; tec 8 rec 0"), (2.2, "BUS-OFF; tec 255 rec 0")]
    text = b._error_timeline()
    assert "2.100 s  no ACK; tec 8 rec 0  (x2)" in text and "BUS-OFF" in text


def test_frames_never_pile_up_in_the_adapter(fake_adapter):
    """Echoes and replies are read as they arrive, even between cycles: the adapter's queue stays near empty."""
    fake_adapter.gs_usb.silent = set()
    bus = mc.open_bus({"bus": 0, "address": 1, "serial": "X"})
    b = mc.bench(bus, list(range(1, 7)), hz=250, seconds=1.0)
    time.sleep(0.05)
    left = len(fake_adapter.gs_usb.queue)
    bus.shutdown()
    assert b.missed == 0 and left == 0


def test_echo_ids_come_from_a_small_pool(fake_adapter):
    """Like Linux's gs_usb driver: echo ids 0..9, reused as echoes return, never counting past the pool."""
    fake_adapter.gs_usb.silent = set()
    bus = mc.open_bus({"bus": 0, "address": 1, "serial": "X"})
    b = mc.bench(bus, list(range(1, 7)), hz=250, seconds=1.0)
    bus.shutdown()
    ids = {struct.unpack_from("<I", w, 0)[0] for w in fake_adapter.gs_usb.writes}
    assert b.missed == 0 and len(fake_adapter.gs_usb.writes) > 1400 and ids <= set(range(10))


def test_send_waits_for_a_free_slot_then_fails_clearly(fake_adapter):
    bus = mc.open_bus({"bus": 0, "address": 1, "serial": "X"})
    fake_adapter.gs_usb.write = lambda ep, frame, timeout: None  # sent, but the adapter never echoes
    for _ in range(10):
        bus.send(mc.read_request(1))
    with pytest.raises(can.CanOperationError, match="transmit slots busy"):
        bus.send(mc.read_request(1), timeout=0.02)
    bus.shutdown()
