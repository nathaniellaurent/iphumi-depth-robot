"""Keep a policy loaded in its own terminal, so a rollout does not load the model's weights every time it starts.

    python bridge/policy_server.py --checkpoint <.../pretrained_model> [--deploy-client ...] [--denoise-steps 10] ...
    python bridge/iphumi_rollout.py --policy-server ...the usual rollout flags...
    python bridge/policy_server.py --status          # what the server runs, and whether a rollout is using it

The server loads the same PolicyClient the rollout loads (--deploy-client: Evo-1 and pi0 through
training/scripts/06_deploy_client.py, the Diffusion Policy's dp_deploy_client.py, the STATE_MOTION wrapper),
warms it up, and then answers one rollout at a time over a local socket. The rollout's --policy-server gives it a
stand-in (PolicyServerClient) with the same attributes and the same infer(), so everything else in the rollout runs
as before. Every array goes over the socket as its raw bytes with its dtype and shape, so infer() on the server gets
exactly what it would have got in the rollout's own process.

One server runs one model with fixed settings (checkpoint, deploy client, device, denoise steps, execution horizon,
RTC, task). To change any of them, stop the server (Ctrl-C) and start it again: loading is the slow part either way.
A rollout that asks for a different value than the server runs refuses to start; a setting it does not give is taken
from the server, so the rollout's log always holds what really ran (and run_policy_server, the server's whole state).

Each rollout gets a clean start: the policy's own reset() runs, and the random number generators (torch, on the
CPU and the GPU, numpy, Python's) get a fresh random seed, as they do in a new process. The seed is in the rollout's
log (run_policy_server), so a run's plans can be made again; the same seed and the same inputs give the same plans,
bit for bit, as the model loaded in the rollout. A second rollout that connects while one is running is refused. If the server stops or crashes, the rollout's next plan fails with
an error, and the rollout stops the way it stops on any error (disarmed, log saved).

The socket: a Unix socket file by default (DEFAULT_ADDRESS), readable by this user only; host:port for TCP on this
machine. No code is ever loaded from a message (no pickle): a header in JSON, then the arrays' bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import signal
import socket
import stat
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
IPHUMI = HERE.parent.parent / "training"
DEFAULT_ADDRESS = "/tmp/iphumi_policy.sock"
MAX_HEADER = 1 << 20
MAX_BLOBS = 256 << 20

# Rollout flag (its argparse dest) -> the server's setting of the same name. The checkpoint and the deploy client are
# compared as resolved paths.
SETTINGS = {"checkpoint": "checkpoint", "deploy_client": "deploy_client", "device": "device",
            "denoise_steps": "denoise_steps", "execution_horizon": "execution_horizon", "task": "task"}


# ------------------------------------------------------------------ the wire: a JSON header, then raw array bytes


def _pack(obj, blobs: list):
    if isinstance(obj, (np.ndarray, np.generic)):
        a = np.asarray(obj)
        if not a.flags.c_contiguous:
            a = np.ascontiguousarray(a)  # (only here: it would turn a 0-d array into a 1-d one)
        if a.dtype.hasobject:
            raise TypeError("object arrays cannot be sent")
        blobs.append(a.tobytes())
        return {"__nd__": len(blobs) - 1, "dtype": a.dtype.str, "shape": list(a.shape),
                "scalar": isinstance(obj, np.generic)}
    if isinstance(obj, dict):
        return {str(k): _pack(v, blobs) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_pack(v, blobs) for v in obj]
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    raise TypeError(f"cannot send a {type(obj).__name__}")


def _unpack(obj, blobs: list):
    if isinstance(obj, dict):
        if "__nd__" in obj:
            a = np.frombuffer(blobs[obj["__nd__"]], dtype=np.dtype(obj["dtype"])).reshape(obj["shape"])
            return a[()] if obj.get("scalar") else a
        return {k: _unpack(v, blobs) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unpack(v, blobs) for v in obj]
    return obj


def send_msg(sock: socket.socket, msg: dict) -> None:
    blobs: list = []
    header = _pack(msg, blobs)
    header["__sizes__"] = [len(b) for b in blobs]
    head = json.dumps(header).encode()
    sock.sendall(struct.pack(">I", len(head)) + head)
    for b in blobs:
        sock.sendall(b)


def _recv_exact(sock: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("the other side closed the connection")
        got += k
    return buf


def recv_msg(sock: socket.socket) -> dict:
    (n,) = struct.unpack(">I", bytes(_recv_exact(sock, 4)))
    if n > MAX_HEADER:
        raise ConnectionError(f"a {n}-byte header: not a policy server message")
    header = json.loads(bytes(_recv_exact(sock, n)))
    sizes = header.pop("__sizes__", [])
    if sum(sizes) > MAX_BLOBS:
        raise ConnectionError("a message larger than any frame: not a policy server message")
    blobs = [_recv_exact(sock, s) for s in sizes]  # bytearrays: the arrays built on them can be written to
    return _unpack(header, blobs)


def parse_address(address: str):
    """(family, sockaddr): a path (or unix:PATH) is a Unix socket, HOST:PORT or :PORT is TCP on this machine."""
    if address in ("", "default"):
        address = DEFAULT_ADDRESS
    if address.startswith("unix:"):
        address = address[5:]
    if "/" in address or address.startswith("~"):
        return socket.AF_UNIX, os.path.expanduser(address)
    host, _, port = address.rpartition(":")
    if not port.isdigit():
        raise ValueError(f"policy server address {address!r}: a socket path, or host:port")
    return socket.AF_INET, (host or "127.0.0.1", int(port))


def _connect(address: str, timeout: float) -> socket.socket:
    family, where = parse_address(address)
    s = socket.socket(family, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(where)
    except OSError:
        s.close()
        raise
    _tune(s)
    return s


def _tune(s: socket.socket) -> None:
    """Small messages go out at once (TCP); a frame goes through a Unix socket in a few big pieces: with macOS's
    8 KB default buffers a 960 x 720 frame takes 1.8 ms, with 1 MB ones 0.3 ms."""
    if s.family == socket.AF_INET:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    else:
        for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
            s.setsockopt(socket.SOL_SOCKET, opt, 1 << 20)


# ------------------------------------------------------------------ the rollout's side


class ServerError(RuntimeError):
    """The policy server answered with an error, or did not answer."""


class PolicyServerClient:
    """Stands in for PolicyClient in the rollout: the same attributes the rollout reads, and infer() done by the
    server. One instance is one rollout run on the server; close() (or the end of the process) ends it."""

    closed = True  # until connected

    def __init__(self, address: str = DEFAULT_ADDRESS, timeout: float = 10.0, connect_timeout: float = 3.0,
                 seed: Optional[int] = None):
        self.address = address or DEFAULT_ADDRESS
        try:
            self.sock = _connect(self.address, connect_timeout)
        except (FileNotFoundError, ConnectionRefusedError) as e:
            raise ServerError(f"no policy server at {self.address} ({e.strerror or e}). Start one in its own terminal: "
                              f"python bridge/policy_server.py --checkpoint <.../pretrained_model> ...") from None
        except OSError as e:
            raise ServerError(f"could not reach the policy server at {self.address}: {e}") from None
        self.timeout, self.seq, self.closed = timeout, 0, False
        reply = self._call({"op": "hello", "pid": os.getpid(), "argv": sys.argv, "cwd": os.getcwd(), "seed": seed},
                           timeout=max(timeout, 30.0))
        info = self.server_info = reply["info"]
        self.session = reply["session"]
        self.horizon, self.dt = int(info["horizon"]), float(info["dt"])
        self.execution_horizon, self.rtc, self.task = int(info["execution_horizon"]), bool(info["rtc"]), info["task"]
        self.depth_mode = info["depth_mode"]
        if self.depth_mode != "none":
            self.depth_hw = tuple(info["depth_hw"])
            self.depth_range = tuple(info["depth_range"])
        # the rollout reads the checkpoint's median depth intrinsics as client.policy.config.depth_intrinsics
        self.policy = SimpleNamespace(config=SimpleNamespace(depth_intrinsics=info.get("depth_intrinsics")))
        self.last_server_s = self.last_round_trip_s = float("nan")

    def _call(self, msg: dict, timeout: Optional[float] = None) -> dict:
        if self.closed:
            raise ServerError("this policy server connection is closed")
        self.seq += 1
        msg["seq"] = self.seq
        self.sock.settimeout(self.timeout if timeout is None else timeout)
        try:
            send_msg(self.sock, msg)
            reply = recv_msg(self.sock)
        except socket.timeout:
            self.close()
            raise ServerError(f"the policy server at {self.address} did not answer within "
                              f"{self.timeout if timeout is None else timeout:g} s") from None
        except (ConnectionError, OSError) as e:
            self.close()
            raise ServerError(f"lost the policy server at {self.address} ({e}): it stopped or crashed") from None
        if not reply.get("ok"):
            raise ServerError(f"policy server: {reply.get('error', 'no reason given')}")
        if reply.get("seq") != self.seq:  # never take an answer meant for another request
            self.close()
            raise ServerError(f"policy server answered request {reply.get('seq')} to request {self.seq}")
        return reply

    def delay_steps(self, inference_seconds: float) -> int:
        import math

        return math.ceil(inference_seconds / self.dt)

    def infer(self, rgb, T_now, T_prev, width, leftover_poses=None, leftover_widths=None, inference_delay=0, **kw):
        t = time.perf_counter()
        reply = self._call({"op": "infer", "args": [rgb, T_now, T_prev, width, leftover_poses, leftover_widths,
                                                    inference_delay], "kwargs": kw})
        self.last_round_trip_s, self.last_server_s = time.perf_counter() - t, float(reply["server_s"])
        return reply["poses"], reply["widths"]

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.sock.close()
        except OSError:
            pass

    def __del__(self):
        self.close()


def explicit_flags(parser: argparse.ArgumentParser, argv: list) -> set:
    """The argparse dests the command line really gives (not left at their defaults)."""
    unset = object()
    saved = [(a, a.default) for a in parser._actions]
    try:
        for a, _ in saved:
            a.default = unset
        ns = parser.parse_args(argv)
    finally:
        for a, d in saved:
            a.default = d
    return {k for k, v in vars(ns).items() if v is not unset}


def _same_path(a: str, b: str) -> bool:
    return Path(os.path.expanduser(a)).resolve() == Path(os.path.expanduser(b)).resolve()


def connect_for_rollout(args, parser: argparse.ArgumentParser, argv: list) -> PolicyServerClient:
    """The rollout's --policy-server: connect, refuse settings that differ from the server's, take the rest from it
    (so args, and with them the log, say what really runs). Exits with the reason on any problem."""
    given = explicit_flags(parser, argv)
    try:
        client = PolicyServerClient(args.policy_server, timeout=args.policy_server_timeout)
    except ServerError as e:
        sys.exit(str(e))
    info = client.server_info
    wrong = []
    for dest, key in SETTINGS.items():
        mine, theirs = getattr(args, dest), info[key]
        if dest in given:
            same = _same_path(mine, theirs) if dest in ("checkpoint", "deploy_client") else mine == theirs
            if not same:
                wrong.append(f"--{dest.replace('_', '-')} {mine} (the server runs {theirs})")
        setattr(args, dest, theirs)
    if "no_rtc" in given and args.no_rtc == info["rtc"]:
        wrong.append(f"--no-rtc (the server runs with RTC {'on' if info['rtc'] else 'off'})")
    args.no_rtc = not info["rtc"]
    motion = os.environ.get("STATE_MOTION")
    if motion is not None and motion != info.get("state_motion"):
        wrong.append(f"STATE_MOTION={motion} here (the server was started with "
                     f"{info.get('state_motion') or 'no STATE_MOTION'})")
    if wrong:
        client.close()
        sys.exit("The policy server runs other settings than this rollout asks for: " + "; ".join(wrong)
                 + ". Restart the server with them, or leave them out here to use the server's.")
    print(f"Policy server at {client.address} (pid {info['pid']}, up since {info['started']}, rollout "
          f"{client.session} on it): {info['policy_type']} {info['checkpoint']}, {info['denoise_steps_used']} denoise "
          f"steps, device {info['device']}, RTC {'on' if info['rtc'] else 'off'} (execution horizon "
          f"{info['execution_horizon']}), deploy client {Path(info['deploy_client']).name}"
          + (f", STATE_MOTION={info['state_motion']}" if info.get("state_motion") else ""))
    return client


def status(address: str) -> dict:
    s = _connect(address, 3.0)
    try:
        send_msg(s, {"op": "status", "seq": 1})
        return recv_msg(s)
    finally:
        s.close()


# ------------------------------------------------------------------ the server


def load_policy_client(path: Path):
    """PolicyClient from a deploy client file, loaded the way bridge/iphumi_rollout.py loads it."""
    spec = importlib.util.spec_from_file_location("iphumi_deploy_client", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.PolicyClient


def _file_id(path: Path) -> dict:
    st = path.stat()
    return {"bytes": st.st_size, "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))}


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def seed_everything(seed: int) -> None:
    """Every random number generator a policy may draw from: torch's (CPU, and the GPU's), numpy's and Python's."""
    import random

    import torch

    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    random.seed(seed)


class PolicyServer:
    def __init__(self, args):
        self.args = args
        self.address = args.address or DEFAULT_ADDRESS
        self.lock = threading.Lock()
        self.active = None  # the running rollout's {"pid", "since", "session"}, or None
        self.sessions = 0
        self._check_free()  # a second server on the same address fails before loading, not after
        t = time.monotonic()
        checkpoint = str(Path(os.path.expanduser(args.checkpoint)).resolve())
        deploy = str(Path(os.path.expanduser(args.deploy_client)).resolve())
        PolicyClient = load_policy_client(Path(deploy))
        self.client = PolicyClient(checkpoint, args.task, args.device, denoise_steps=args.denoise_steps,
                                   execution_horizon=args.execution_horizon, rtc=not args.no_rtc)
        self.load_s = time.monotonic() - t
        c = self.client
        cfg = getattr(c, "policy", None) and c.policy.config
        steps = getattr(cfg, "num_inference_timesteps", None) or getattr(cfg, "num_inference_steps", None)
        weights = Path(checkpoint) / "model.safetensors"
        self.info = {
            "checkpoint": checkpoint, "deploy_client": deploy, "deploy_client_sha1": _sha1(Path(deploy)),
            "weights": _file_id(weights) if weights.exists() else None,
            "config_sha1": _sha1(Path(checkpoint) / "config.json") if (Path(checkpoint) / "config.json").exists() else None,
            "policy_type": getattr(cfg, "type", type(c).__name__), "device": args.device,
            "denoise_steps": args.denoise_steps, "denoise_steps_used": steps,
            "execution_horizon": args.execution_horizon, "rtc": not args.no_rtc, "task": args.task,
            "horizon": int(c.horizon), "dt": float(c.dt), "depth_mode": getattr(c, "depth_mode", "none"),
            "state_motion": os.environ.get("STATE_MOTION"), "pid": os.getpid(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "load_s": round(self.load_s, 2), "address": self.address,
        }
        if self.info["depth_mode"] != "none":
            self.info.update(depth_hw=list(c.depth_hw), depth_range=list(map(float, c.depth_range)),
                             depth_intrinsics=[float(v) for v in getattr(cfg, "depth_intrinsics", None) or []] or None)
        t = time.monotonic()
        self.info["warm_up_ms"] = [round(v * 1000) for v in self._warm_up()]
        self.info["warm_s"] = round(time.monotonic() - t, 2)
        self.listener = self._listen()  # only now: a rollout that connects is answered at once

    def _check_free(self) -> None:
        try:
            _connect(self.address, 1.0).close()
        except OSError:
            return
        sys.exit(f"A policy server is already running at {self.address} (python bridge/policy_server.py --status "
                 f"--address {self.address}). Stop it first, or give this one another --address")

    def _listen(self) -> socket.socket:
        family, where = parse_address(self.address)
        if family == socket.AF_UNIX:
            self._check_free()
            if os.path.exists(where):
                if not stat.S_ISSOCK(os.stat(where).st_mode):
                    sys.exit(f"{where} exists and is not a socket: give the server another --address")
                os.unlink(where)  # left by a server that did not shut down cleanly (nothing answers on it)
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            old = os.umask(0o177)
            try:
                s.bind(where)  # readable and writable by this user only
            finally:
                os.umask(old)
        else:
            if where[0] not in ("127.0.0.1", "localhost"):
                sys.exit("The policy server only listens on this machine (127.0.0.1)")
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.bind(where)
            except OSError as e:
                sys.exit(f"Cannot listen on {self.address}: {e}")
        s.listen(4)
        return s

    def _warm_up(self) -> list:
        """Two plans, the second with a leftover (the RTC path), on a grey 960 x 720 frame: the first calls are slow."""
        c = self.client
        rgb = np.full((720, 960, 3), 128, np.uint8)
        T = np.eye(4)
        dep = {}
        if self.info["depth_mode"] != "none":
            K = self.info.get("depth_intrinsics") or [190.0, 190.0, 128.0, 96.0]
            dep = {"depth": np.full(tuple(c.depth_hw), 0.6, np.float32), "depth_intrinsics": np.array(K, np.float32)}
        times = []
        t = time.monotonic()
        P, W = c.infer(rgb, T, T, 0.05, **dep)
        times.append(time.monotonic() - t)
        t = time.monotonic()
        c.infer(rgb, T, T, 0.05, P[4:], W[4:], 5, **dep)
        times.append(time.monotonic() - t)
        return times

    def _reset_run(self, seed) -> int:
        """A new rollout's start: a fresh seed (or the one asked for), the policy's reset(). -> the seed."""
        if seed is None:
            seed = int.from_bytes(os.urandom(8), "big") >> 1
        seed_everything(int(seed))
        c = self.client
        pol = getattr(c, "policy", None)
        if callable(getattr(pol, "reset", None)):
            pol.reset()
        rtc = getattr(pol, "rtc_processor", None)
        if callable(getattr(rtc, "reset_tracker", None)):
            rtc.reset_tracker()
        if callable(getattr(c, "reset", None)):  # a client that keeps anything between plans clears it here
            c.reset()
        return int(seed)

    def status(self) -> dict:
        with self.lock:
            return {"ok": True, "info": dict(self.info, sessions=self.sessions), "busy": self.active}

    def serve(self) -> None:
        print(f"Policy server ready at {self.address}: {self.info['policy_type']} {self.info['checkpoint']} "
              f"(loaded in {self.load_s:.1f} s, warm-up plans {self.info['warm_up_ms']} ms). Ctrl-C stops it.",
              flush=True)
        try:
            while True:
                conn, _ = self.listener.accept()
                _tune(conn)
                self._greet(conn)
        except KeyboardInterrupt:
            print("\nstopping the policy server")
        finally:
            self.listener.close()
            family, where = parse_address(self.address)
            if family == socket.AF_UNIX and os.path.exists(where):
                os.unlink(where)

    def _greet(self, conn: socket.socket) -> None:
        """The first message of a connection, on the accepting thread: a status query, or a rollout's hello."""
        try:
            conn.settimeout(5.0)
            msg = recv_msg(conn)
            op = msg.get("op")
            if op == "status":
                send_msg(conn, dict(self.status(), seq=msg.get("seq")))
                conn.close()
                return
            if op != "hello":
                raise ConnectionError(f"expected hello, got {op!r}")
            with self.lock:
                busy = self.active
                if busy is None:
                    self.sessions += 1
                    self.active = {"pid": msg.get("pid"), "since": time.strftime("%H:%M:%S"), "session": self.sessions,
                                   "argv": msg.get("argv")}
            if busy is not None:
                send_msg(conn, {"ok": False, "seq": msg.get("seq"),
                                "error": f"busy: rollout {busy['session']} (pid {busy['pid']}, since {busy['since']}) is "
                                         "using this server. One rollout at a time"})
                conn.close()
                return
        except (ConnectionError, OSError, ValueError) as e:
            print(f"  a connection that did not say hello: {e}")
            conn.close()
            return
        threading.Thread(target=self._session, args=(conn, msg), daemon=True).start()

    def _session(self, conn: socket.socket, hello: dict) -> None:
        sess = self.active["session"]
        plans, t_start = 0, time.monotonic()
        print(f"rollout {sess} started (pid {hello.get('pid')})", flush=True)
        try:
            seed = self._reset_run(hello.get("seed"))
            conn.settimeout(None)  # a rollout may sit still for minutes (step mode)
            send_msg(conn, {"ok": True, "seq": hello.get("seq"), "session": sess,
                            "info": dict(self.info, sessions=self.sessions, session=sess, seed=seed)})
            while True:
                msg = recv_msg(conn)
                op = msg.get("op")
                if op == "bye":
                    break
                if op != "infer":
                    send_msg(conn, {"ok": False, "seq": msg.get("seq"), "error": f"unknown request {op!r}"})
                    continue
                t = time.perf_counter()
                try:
                    poses, widths = self.client.infer(*msg["args"], **msg.get("kwargs", {}))
                    reply = {"ok": True, "poses": np.asarray(poses), "widths": np.asarray(widths)}
                except Exception as e:  # noqa: BLE001  the rollout stops on it; the server stays up for the next
                    reply = {"ok": False, "error": f"infer() failed: {type(e).__name__}: {e}"}
                    print(f"  rollout {sess}: {reply['error']}", flush=True)
                reply.update(seq=msg.get("seq"), server_s=time.perf_counter() - t)
                send_msg(conn, reply)
                plans += 1
        except (ConnectionError, OSError):
            pass  # the rollout ended (or died): either way its run is over
        finally:
            conn.close()
            with self.lock:
                self.active = None
            print(f"rollout {sess} ended: {plans} plans in {time.monotonic() - t_start:.0f} s", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--address", default=DEFAULT_ADDRESS, help="socket path, or 127.0.0.1:PORT for TCP")
    p.add_argument("--status", action="store_true", help="print what the server at --address runs, then exit")
    p.add_argument("--checkpoint", default="", help=".../pretrained_model")
    p.add_argument("--deploy-client", default=str(IPHUMI / "scripts" / "06_deploy_client.py"))
    p.add_argument("--task", default="put the tape in the bowl")
    p.add_argument("--device", default="mps")
    p.add_argument("--denoise-steps", type=int, default=10)
    p.add_argument("--execution-horizon", type=int, default=16, help="RTC: the old chunk guides the new one up to this row")
    p.add_argument("--no-rtc", action="store_true")
    a = p.parse_args(argv)
    if a.status:
        try:
            st = status(a.address)
        except OSError as e:
            sys.exit(f"no policy server at {a.address} ({e})")
        print(json.dumps(st, indent=1))
        return
    if not a.checkpoint:
        sys.exit("--checkpoint is needed")

    def stop(signum, frame):  # `kill` stops it as Ctrl-C does: the socket file is removed
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)  # also when started in the background, where Ctrl-C starts out ignored
    PolicyServer(a).serve()


if __name__ == "__main__":
    main()
