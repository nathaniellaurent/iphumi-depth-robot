"""i2rt over the Mac bus (mac_i2rt.py), against a fake candleLight adapter whose USB side answers like the follower's
seven DM motors: enable, MIT commands with feedback, and register reads. The real i2rt builds the arm on it
(get_yam_robot, startup checks included) and the bridge's executor runs on top. Nothing here touches USB.

    .venv-i2rt/bin/python -m pytest bridge/test_mac_i2rt.py -q
"""

import os
import struct
import sys
import time
from types import SimpleNamespace

import can
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import bridge_health as bh  # noqa: E402
import mac_can as mc  # noqa: E402
import mac_i2rt  # noqa: E402
from i2rt.motor_config_tool.dm_motor_registers import CMD_READ, CMD_SAVE, CMD_WRITE, DMRegAddr  # noqa: E402
from i2rt.motor_drivers.utils import MotorType, float_to_uint, uint_to_float  # noqa: E402
from i2rt.robots.get_robot import _load_arm_config, _load_joint_limits_from_xml  # noqa: E402
from i2rt.robots.utils import ArmType, GripperType  # noqa: E402

CHANNEL = "mac_can:follower"
FLOAT_REGS = {DMRegAddr.GR, DMRegAddr.PMAX, DMRegAddr.VMAX, DMRegAddr.TMAX}


class FakeDmUsb:
    """The USB side of a candleLight on a chain of DM motors. Echoes every frame (as the adapter does), and each motor
    answers: the enable frame (FF..FC) and MIT commands with a feedback frame on id+16, register reads/writes on 0x7FF
    with the request echoed. ``motors``: id -> motor type. Records every MIT command it decodes (id, kp, kd, torque)."""

    def __init__(self, motors, positions, gripper_id=7):
        import usb.core

        self.err = usb.core.USBError
        self.types = dict(motors)
        self.pos = dict(positions)
        self.gripper_id = gripper_id
        self.regs = {m: {DMRegAddr.GR: MotorType.get_gear_ratio(t), DMRegAddr.CTRL_MODE: 1,
                         DMRegAddr.HW_VER: 7, DMRegAddr.SW_VER: 0x4020,
                         DMRegAddr.PMAX: MotorType.get_motor_constants(t).POSITION_MAX,
                         DMRegAddr.VMAX: MotorType.get_motor_constants(t).VELOCITY_MAX,
                         DMRegAddr.TMAX: MotorType.get_motor_constants(t).TORQUE_MAX} for m, t in self.types.items()}
        self.queue, self.modes = [], []
        self.reg_writes, self.mit = [], []  # register writes / saves; decoded MIT commands
        self.enabled = set()
        import threading

        self.ready = threading.Condition()  # read() blocks until a frame is queued, as libusb does

    def ctrl_transfer(self, bm, req, value, index, data):
        self.modes.append((req, bytes(data)))

    def _feedback(self, m):
        c = MotorType.get_motor_constants(self.types[m])
        p = float_to_uint(self.pos[m], c.POSITION_MIN, c.POSITION_MAX, 16)
        v = float_to_uint(0.0, c.VELOCITY_MIN, c.VELOCITY_MAX, 12)
        t = float_to_uint(0.0, c.TORQUE_MIN, c.TORQUE_MAX, 12)
        data = bytes([(0x1 << 4) | m, p >> 8, p & 0xFF, v >> 4, ((v & 0xF) << 4) | (t >> 8), t & 0xFF, 30, 30])
        return struct.pack("<2I4B8s", 0xFFFFFFFF, m + 16, 8, 0, 0, 0, data)

    def write(self, ep, frame, timeout):
        with self.ready:
            self._answer(frame)
            self.ready.notify_all()

    def put(self, frame):
        with self.ready:
            self.queue.append(frame)
            self.ready.notify_all()

    def _answer(self, frame):
        _echo, can_id, dlc = struct.unpack_from("<2IB", frame, 0)
        d = bytes(frame[12:20])
        self.queue.append(bytes(frame))  # the adapter's echo of our own frame
        if can_id == mc.CAN_BROADCAST:
            m, cmd, reg = d[0], d[2], d[3]
            if m not in self.regs:
                return
            if cmd == CMD_READ:
                value = self.regs[m].get(DMRegAddr(reg), 0)
            elif cmd in (CMD_WRITE, CMD_SAVE):
                self.reg_writes.append((m, cmd, reg))
                if cmd == CMD_SAVE:
                    self.queue.append(struct.pack("<2I4B8s", 0xFFFFFFFF, 0x10 + m, 4, 0, 0, 0, d[:4] + bytes(4)))
                    return
                value = struct.unpack("<f" if DMRegAddr(reg) in FLOAT_REGS else "<I", d[4:8])[0]
                self.regs[m][DMRegAddr(reg)] = value
            else:
                return
            packed = struct.pack("<f" if DMRegAddr(reg) in FLOAT_REGS else "<I", value)
            self.queue.append(struct.pack("<2I4B8s", 0xFFFFFFFF, 0x10 + m, 8, 0, 0, 0, d[:4] + packed))
            return
        m = can_id
        if m not in self.types:
            return
        if d[:7] == b"\xff" * 7 and d[7] in (0xFC, 0xFD, 0xFB):
            if d[7] == 0xFB:
                return  # clear error: no reply
            (self.enabled.add if d[7] == 0xFC else self.enabled.discard)(m)
        else:  # an MIT command
            c = MotorType.get_motor_constants(self.types[m])
            kp = uint_to_float(((d[3] & 0xF) << 8) | d[4], c.KP_MIN, c.KP_MAX, 12)
            kd = uint_to_float((d[5] << 4) | (d[6] >> 4), c.KD_MIN, c.KD_MAX, 12)
            tq = uint_to_float(((d[6] & 0xF) << 8) | d[7], c.TORQUE_MIN, c.TORQUE_MAX, 12)
            self.mit.append((m, kp, kd, tq))
            if m == self.gripper_id and abs(tq) > 0.15:  # the gripper calibration's push moves it to an end stop
                self.pos[m] = float(np.clip(self.pos[m] + 0.01 * np.sign(tq), -0.5, 0.5))
        self.queue.append(self._feedback(m))

    def read(self, ep, size, timeout):
        import usb.core

        with self.ready:
            if not self.ready.wait_for(lambda: self.queue, timeout=timeout / 1000):
                raise usb.core.USBTimeoutError("timed out", 60, 60)
            return self.queue.pop(0)


class FakeDev:
    def __init__(self, usb):
        self.gs_usb = usb
        self.device_capability = SimpleNamespace(fclk_can=170_000_000, feature=1)
        self.stopped = 0

    def stop(self):
        self.stopped += 1

    def set_timing(self, **kw):
        self.timing = kw


def follower_motors():
    hw = _load_arm_config(ArmType.YAM)
    motors = {int(i): str(t) for i, t in hw.motor_list}
    motors[7] = GripperType.LINEAR_4310.get_motor_type(ArmType.YAM)
    limits = _load_joint_limits_from_xml(ArmType.YAM.get_xml_path(), GripperType.LINEAR_4310.get_xml_path())
    pos = {int(i): float(np.mean(limits[k]) * hw.directions[k]) for k, (i, _t) in enumerate(hw.motor_list)}
    pos[7] = 0.0
    return motors, pos


@pytest.fixture
def follower(monkeypatch):
    """The follower's adapter on the Mac: a fake DM chain behind mac_i2rt.install(), undone afterwards."""
    import usb.util
    from gs_usb import gs_usb as g

    motors, pos = follower_motors()
    dev = FakeDev(FakeDmUsb(motors, pos))
    monkeypatch.setattr(usb.util, "claim_interface", lambda d, i: None)
    monkeypatch.setattr(g.GsUsb, "find", classmethod(lambda cls, bus, address: dev))
    monkeypatch.setattr(mc.MacGsUsbBus, "_release", lambda self: None)
    monkeypatch.setattr(mc, "find", lambda role=None, serial=None: {"serial": "F", "role": role or "?", "bus": 0,
                                                                     "address": 1, "name": "fake"})
    mac_i2rt._adapters.clear()
    mac_i2rt.install()
    yield dev
    mac_i2rt.uninstall()
    mac_i2rt._adapters.clear()


def test_socketcan_opens_of_mac_channels_go_to_the_mac_bus(follower, monkeypatch):
    bus = can.interface.Bus(bustype="socketcan", channel=CHANNEL, bitrate=1_000_000)
    assert isinstance(bus, mac_i2rt.I2rtMacBus) and bus.channel_info == CHANNEL
    assert mac_i2rt.read_link(CHANNEL)["state"] == "ERROR-ACTIVE"
    bus.shutdown()
    assert mac_i2rt.read_link(CHANNEL) == {"exists": None, "error": "not open"}
    # Any other channel still reaches python-can's own socketcan backend, untouched.
    seen = {}

    class Original:
        def __init__(self, channel, **kw):
            seen.update(channel=channel, **kw)

    monkeypatch.setattr(mac_i2rt, "_original", (__name__, "Original"))
    globals()["Original"] = Original
    can.interface.Bus(bustype="socketcan", channel="can0", bitrate=1_000_000)
    assert seen == {"channel": "can0", "bitrate": 1_000_000}


def test_two_opens_of_one_channel_share_the_adapter_like_sockets(follower):
    """The leader's teaching-handle check opens its own bus while the chain's is open: one USB claim, two views, each
    receiving every frame, each seeing what the other sends; the adapter stops only when the last one closes."""
    a = can.interface.Bus(interface="socketcan", channel=CHANNEL, bitrate=1_000_000)
    b = can.interface.Bus(interface="socketcan", channel=CHANNEL, bitrate=1_000_000)
    assert a._shared is b._shared and follower.stopped == 1  # opened (and stopped first) once
    a.send(mc.read_request(3))
    got_a, got_b = a.recv(0.1), [b.recv(0.1), b.recv(0.1)]
    assert mc.is_reply(got_a, 3)  # a's reply
    assert got_b[0].arbitration_id == mc.CAN_BROADCAST  # b sees a's request (loopback) ...
    assert mc.is_reply(got_b[1], 3)  # ... and the reply
    a.shutdown()
    assert follower.stopped == 1 and mac_i2rt.read_link(CHANNEL)["exists"]  # b still holds it
    b.send(mc.read_request(2))
    assert mc.is_reply(b.recv(0.1), 2)
    b.shutdown()
    assert follower.stopped == 2 and mac_i2rt.read_link(CHANNEL)["exists"] is None
    with pytest.raises(can.CanOperationError):
        b.send(mc.read_request(2))


def test_install_is_reversible():
    from can.interfaces import BACKENDS

    before = BACKENDS["socketcan"]
    mac_i2rt.install()
    mac_i2rt.install()  # twice: still undoable to the original
    assert BACKENDS["socketcan"] == (mac_i2rt.__name__, "route")
    mac_i2rt.uninstall()
    assert BACKENDS["socketcan"] == before


def test_startup_checks_read_every_motor_over_the_mac_bus(follower):
    """i2rt's own checks, not skipped: they pass on the right motors and refuse a wrong one, and write nothing."""
    from i2rt.motor_drivers.motor_check import run_startup_checks

    motors, _ = follower_motors()
    motor_list = sorted(motors.items())
    run_startup_checks(CHANNEL, motor_list, check_motor_types=True, check_motor_config=True, control_mode="MIT")
    reads = [w for w in follower.gs_usb.mit]  # no MIT command may go out during the checks
    assert reads == [] and follower.gs_usb.reg_writes == [] and follower.gs_usb.enabled == set()
    follower.gs_usb.regs[4][DMRegAddr.GR] = 99.0  # motor 4 is not the part the config declares
    with pytest.raises(RuntimeError, match="motor 4"):
        run_startup_checks(CHANNEL, motor_list, check_motor_types=True, check_motor_config=True, control_mode="MIT")


def test_the_follower_comes_up_and_the_disarmed_bridge_commands_nothing(follower):
    """The bridge's own make_robot on mac_can:follower: i2rt's motor loop runs on the Mac bus at its rate, joints read
    back, and while disarmed every MIT frame carries kp 0 (i2rt's zero-gravity hold; the bridge adds nothing)."""
    import yam_bridge_server as ybs

    args = SimpleNamespace(can_channel=CHANNEL, arm="yam", gripper="linear_4310", sim=False, gravity_factor="")
    robot = ybs.make_robot(args)
    try:
        chain = robot.motor_chain
        assert chain.motor_interface.bus.channel_info == CHANNEL
        _, pos = follower_motors()
        q = robot.get_joint_pos()
        hw = _load_arm_config(ArmType.YAM)
        assert np.allclose(q[:6], [pos[i + 1] * hw.directions[i] for i in range(6)], atol=1e-3)
        ex = ybs.ChunkExecutor(robot, 20.0, 1.0, 2.0, 0.3, 0.05, 1.0, 1.0, 100.0)
        n0 = len(follower.gs_usb.mit)
        ex.start()
        time.sleep(1.0)
        sent = follower.gs_usb.mit[n0:]
        hz = len(sent) / 7 / 1.0
        assert hz > 150, f"motor loop ran at {hz:.0f} Hz"
        assert sent and max(kp for _m, kp, _kd, _t in sent) < 1e-3  # disarmed: no position stiffness at all
        assert np.allclose(ex.target, robot.get_joint_pos())  # mirrors the arm
        assert ex.armed is False and ex.stats["armed_ticks"] == 0
        assert follower.gs_usb.reg_writes == []
        ex.no_arm = True  # --no-arm, as the first hardware run uses: nothing can arm it
        assert "--no-arm" in ex.arm()["refused"] and not ex.armed
        ex.health_fields()
        time.sleep(0.2)
        assert "motor loop" in ex.health_fields() and "| cpu" in ex.health_fields()
        # Health: the link comes from the adapter, and a bus-off it reports is a problem (and never reaches i2rt).
        mon = bh.HealthMonitor(ex, CHANNEL, bh.MissedReplies(), read_link=mac_i2rt.read_link)
        mon.check()
        assert ex.link_problem is None and mon.link["state"] == "ERROR-ACTIVE"
        follower.gs_usb.put(struct.pack("<2I4B8s", 0xFFFFFFFF, 0x20000040, 8, 0, 0, 0,
                                        bytes([0, 0, 0, 0, 0, 0, 255, 0])))
        time.sleep(0.1)
        mon.check()
        assert ex.link_problem and "BUS-OFF" in ex.link_problem
        assert chain.running  # an error frame is not a motor reply: the motor loop did not trip on it
        ex.stop()
    finally:
        robot.close()


def test_an_adapter_the_vm_still_holds_stops_i2rt_before_anything_is_sent(monkeypatch):
    import usb.core
    import usb.util
    from gs_usb import gs_usb as g

    from i2rt.motor_drivers.motor_check import run_startup_checks

    dev = FakeDev(FakeDmUsb(*follower_motors()))

    def refuse(d, i):
        raise usb.core.USBError("Access denied (insufficient permissions)", 13, 13)

    monkeypatch.setattr(usb.util, "claim_interface", refuse)
    monkeypatch.setattr(g.GsUsb, "find", classmethod(lambda cls, bus, address: dev))
    monkeypatch.setattr(mc.MacGsUsbBus, "_release", lambda self: None)
    monkeypatch.setattr(mc, "find", lambda role=None, serial=None: {"serial": "F", "role": "follower", "bus": 0,
                                                                     "address": 1, "name": "fake"})
    mac_i2rt._adapters.clear()
    mac_i2rt.install()
    try:
        with pytest.raises(RuntimeError, match="in use by another program"):
            run_startup_checks(CHANNEL, [(1, "DM4340")], check_motor_types=True, check_motor_config=True,
                               control_mode="MIT")
    finally:
        mac_i2rt.uninstall()
    assert dev.stopped == 0 and dev.gs_usb.modes == [] and dev.gs_usb.queue == []


def test_error_frames_set_the_link_state():
    link = mc.new_link()
    warn = mc.note_error_frame(link, 0x004, bytes([0, 0x08, 0, 0, 0, 0, 100, 0]))
    assert warn["state"] == "ERROR-WARNING" and warn["tx_errors"] == 100
    passive = mc.note_error_frame(warn, 0x020, bytes([0, 0, 0, 0, 0, 0, 130, 0]))  # no ACK, counter past 128
    assert passive["state"] == "ERROR-PASSIVE" and bh.link_problem(passive, CHANNEL)
    off = mc.note_error_frame(passive, 0x040, bytes(8))
    assert off["state"] == "BUS-OFF" and mc.note_error_frame(off, 0x020, bytes(8))["state"] == "BUS-OFF"
    back = mc.note_error_frame(off, 0x100, bytes(8))
    assert back["state"] == "ERROR-ACTIVE" and bh.link_problem(back, CHANNEL) is None
    over = mc.note_error_frame(link, 0x004, bytes([0, 0x01, 0, 0, 0, 0, 0, 0]))
    assert over["rx_dropped"] == 1 and over["error_frames"] == 1
