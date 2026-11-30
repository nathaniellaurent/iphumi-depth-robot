"""Client for yam_bridge_server.py (runs on the Mac, next to the policy). Needs only portal + numpy."""

import socket
import time

import numpy as np
import portal

try:  # portal 3.7.3's client spins a CPU core between messages (portal_fix.py); patch it before any client exists
    from portal_fix import apply as _fix_portal
except ImportError:  # imported from somewhere without bridge/ on the path
    from bridge.portal_fix import apply as _fix_portal
_fix_portal()
from portal.client_socket import ClientSocket

DEFAULT_PORT = 11400


class _RetrySocket(socket.socket):
    """portal retries a refused or timed-out connect, but any other OSError (EHOSTUNREACH, ENETUNREACH, EHOSTDOWN:
    the VM is stopped, asleep or still booting) escapes its connect loop, and an error in a portal thread shuts the
    whole process down: the console died that way. Report those as ConnectionError so portal keeps retrying."""

    __slots__ = ()  # same layout as socket.socket, so an existing socket's class can be swapped

    def connect(self, addr):
        try:
            super().connect(addr)
        except (ConnectionError, TimeoutError, socket.gaierror):
            raise
        except OSError as e:
            raise ConnectionError(e.errno, e.strerror) from e


def _create_retry_socket(self, _create=ClientSocket._create):
    sock = _create(self)
    sock.__class__ = _RetrySocket
    return sock


if not getattr(ClientSocket._create, "_yam_retry", False):
    _create_retry_socket._yam_retry = True
    ClientSocket._create = _create_retry_socket


class YamBridge:
    def __init__(self, host="127.0.0.1", port=DEFAULT_PORT, timeout=2.0):
        """Connect, waiting at most ``timeout`` s; raises ConnectionError if no bridge answers."""
        self.timeout = timeout
        self.addr = f"{host}:{port}"
        self._c = portal.Client(self.addr, name="YamBridgeClient", logging=False)
        t0 = time.monotonic()
        while not self._c.connected:
            if time.monotonic() - t0 > timeout:
                self._c.close()
                raise ConnectionError(f"no bridge answering at {self.addr} after {timeout:g} s")
            time.sleep(0.02)

    def _call(self, name, *args):
        # portal's call() waits for a connection with no time limit, so a bridge that is down or gone would
        # freeze the caller (the console's whole UI loop, once). Fail straight away instead.
        if not self._c.connected:
            raise ConnectionError(f"bridge at {self.addr} is not connected")
        # Client.call, not attribute access: portal.Client has its own stats()/close() methods.
        return self._c.call(name, *args).result(timeout=self.timeout)

    def info(self):
        return self._call("info")

    def state(self):
        return self._call("state")

    def arm(self):
        return self._call("arm")

    def disarm(self):
        return self._call("disarm")

    def submit_chunk(self, start_step, actions):
        """actions[i] is the target for control step start_step + i (start_step = the observation's step)."""
        return self._call("submit_chunk", int(start_step), np.asarray(actions, dtype=np.float64))

    def stats(self, reset=False):
        return self._call("stats", reset)

    def log(self, last_n=0):
        return self._call("log", last_n)

    def set_payload(self, phone_on=None, phone_kg=None, object_kg=None):
        """Phone on/off the mount, its mass (<= 0: nominal), a held object's mass; None leaves one unchanged.
        Returns {"payload": {...}} or {"refused": reason}."""
        return self._call("set_payload", phone_on, phone_kg, object_kg)

    def teleop(self, on, ramp_s=3.0):
        """Follower under the leader arm (on), or holding still (off). A refusal comes back as {"refused": why}."""
        return self._call("teleop", bool(on), float(ramp_s))

    def set_sim_leader(self, q, buttons=None):
        """Set the simulated leader's pose, and optionally its buttons (a bridge started with --sim-leader)."""
        if buttons is None:
            return self._call("set_sim_leader", np.asarray(q, dtype=float))
        return self._call("set_sim_leader", np.asarray(q, dtype=float), np.asarray(buttons, dtype=float))

    def close(self):
        self._c.close()
