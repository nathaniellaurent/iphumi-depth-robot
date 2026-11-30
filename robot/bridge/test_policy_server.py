"""bridge/policy_server.py and the rollout's --policy-server, with a small stand-in model (no weights, no bridge).

    python -m pytest bridge/test_policy_server.py -q        (mujoco, mink, i2rt, torch; no bridge, no policy)

The stand-in deploy client (FAKE_CLIENT) draws from torch's and numpy's random generators the way a real policy
draws its noise. Given the same seed, the server's plans must be the in-process plans bit for bit; without one,
every rollout must get fresh noise, as a new process does. The same comparison with the real checkpoints is
bridge/policy_server_check.py.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy_server as ps  # noqa: E402
import test_iphumi_rollout_live as live  # noqa: E402
from test_iphumi_rollout_live import fake_run, load_script  # noqa: E402

FAKE_CLIENT = '''
import math
import os
from types import SimpleNamespace

import numpy as np
import torch


class PolicyClient:
    def __init__(self, checkpoint, task, device="mps", fps=20, denoise_steps=10, execution_horizon=16, rtc=True):
        if os.environ.get("FAKE_SEED"):  # the in-process side of a comparison: the seed the server is asked for
            torch.manual_seed(int(os.environ["FAKE_SEED"]))
            np.random.seed(int(os.environ["FAKE_SEED"]))
        self.task, self.device, self.dt, self.rtc = task, device, 1.0 / fps, rtc
        self.horizon, self.execution_horizon = 32, execution_horizon
        self.depth_mode = "pointmap" if os.environ.get("FAKE_DEPTH") == "1" else "none"
        if self.depth_mode != "none":
            self.depth_hw, self.depth_range = (192, 256), (0.05, 3.0)
        cfg = SimpleNamespace(type="fake", num_inference_timesteps=denoise_steps,
                              depth_intrinsics=[190.2, 190.2, 128.2, 95.5])
        self.policy = SimpleNamespace(config=cfg, reset=lambda: None)
        if os.environ.get("FAKE_SLOW"):
            import time
            time.sleep(float(os.environ["FAKE_SLOW"]))

    def delay_steps(self, inference_seconds):
        return math.ceil(inference_seconds / self.dt)

    def infer(self, rgb, T_now, T_prev, width, leftover_poses=None, leftover_widths=None, inference_delay=0,
              depth=None, depth_intrinsics=None):
        if os.environ.get("FAKE_PLAN_S"):
            import time
            time.sleep(float(os.environ["FAKE_PLAN_S"]))
        H = self.horizon
        T_now = np.asarray(T_now, dtype=np.float64)
        steps = np.tile(np.eye(4), (H, 1, 1))
        noise = torch.randn(H, 3, dtype=torch.float64).numpy() * 2e-4 + np.random.normal(0, 1e-4, (H, 3))
        look = float(np.asarray(rgb, np.float64).mean()) / 255.0 + float(np.linalg.norm(np.asarray(T_prev)[:3, 3]))
        if self.depth_mode != "none":
            look += float(np.nanmean(depth)) + float(np.sum(depth_intrinsics)) * 1e-4
        steps[:, :3, 3] = noise + np.outer(np.arange(H) * 1e-3, [0.2, -0.1, 1.0]) * (1 + 0.01 * look)
        poses = T_now @ steps
        if self.rtc and leftover_poses is not None and len(leftover_poses):
            d = min(int(inference_delay), len(leftover_poses), H)
            poses[:d] = np.asarray(leftover_poses)[:d]
        widths = (np.full(H, float(width)) + np.arange(H) * 1e-4).astype(np.float32)
        return poses, widths
'''


@pytest.fixture()
def where(tmp_path):
    """A stand-in deploy client, a checkpoint folder, and a short folder for sockets (macOS: 104 characters)."""
    deploy = tmp_path / "fake_client.py"
    deploy.write_text(FAKE_CLIENT)
    ckpt = tmp_path / "run-3" / "checkpoints" / "001000" / "pretrained_model"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text('{"type": "fake"}')
    sock = Path(tempfile.mkdtemp(prefix="ps", dir="/tmp"))
    yield {"deploy": str(deploy), "ckpt": str(ckpt), "sock": str(sock / "s.sock"), "tcp": None}
    shutil.rmtree(sock, ignore_errors=True)


@contextlib.contextmanager
def server(where, *extra, env=None, address=None):
    address = address or where["sock"]
    cmd = [sys.executable, str(HERE / "policy_server.py"), "--checkpoint", where["ckpt"], "--deploy-client",
           where["deploy"], "--device", "cpu", "--address", address, *extra]
    proc = subprocess.Popen(cmd, env={**os.environ, **(env or {})}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    t = time.monotonic()
    while True:
        try:
            ps.status(address)
            break
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError(f"the server stopped: {proc.stdout.read()}")
            if time.monotonic() - t > 60:
                proc.kill()
                raise RuntimeError("the server did not start")
            time.sleep(0.1)
    try:
        yield address, proc
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()


def calls(rgb_shape=(720, 960, 3), depth=False, seed=0):
    """Three plans as the rollout makes them: the first alone, then each with the previous one's leftover."""
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 255, rgb_shape, dtype=np.uint8)
    T = np.eye(4)
    T[:3, 3] = [0.31, -0.02, 0.18]
    T2 = T.copy()
    T2[:3, 3] += [0.001, 0.0, -0.0005]
    dep = {}
    if depth:
        dep = {"depth": rng.uniform(0.1, 1.5, (192, 256)).astype(np.float32),
               "depth_intrinsics": np.array([191.0, 190.5, 128.1, 95.7], np.float32)}
    return rgb, T, T2, dep


def run_calls(client, depth=False):
    rgb, T, T2, dep = calls(depth=depth)
    out = []
    P, W = client.infer(rgb, T, T, 0.0731, **dep)
    out.append((P, W))
    for d in (np.int64(5), 4):
        P, W = client.infer(rgb, T2, T, 0.0731, P[d:], W[d:], inference_delay=d, **dep)
        out.append((P, W))
    return out


IN_PROCESS = """
import sys, numpy as np
sys.path.insert(0, {here!r})
import policy_server as ps, test_policy_server as t
client = ps.load_policy_client({deploy!r})({ckpt!r}, "put the tape in the bowl", "cpu", denoise_steps=10,
                                          execution_horizon=16, rtc=True)
ps.seed_everything(123)
out = t.run_calls(client, depth={depth})
np.savez({out!r}, **{{f"P{{i}}": p for i, (p, w) in enumerate(out)}}, **{{f"W{{i}}": w for i, (p, w) in enumerate(out)}})
"""


def in_process(where, tmp_path, depth=False):
    """The same plans from a fresh process that loads the client itself, as the rollout does without the server."""
    out = tmp_path / f"inproc-{depth}.npz"
    code = IN_PROCESS.format(here=str(HERE), deploy=where["deploy"], ckpt=where["ckpt"], depth=depth, out=str(out))
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "FAKE_DEPTH": "1" if depth else "0"})
    z = np.load(out)
    return [(z[f"P{i}"], z[f"W{i}"]) for i in range(3)]


# ------------------------------------------------------------------ the wire


def test_every_array_arrives_with_its_bytes_dtype_and_shape():
    import socket

    a, b = socket.socketpair()
    msg = {"rgb": np.random.default_rng(1).integers(0, 255, (720, 960, 3), dtype=np.uint8),
           "T": np.random.default_rng(2).normal(size=(4, 4)), "w": 0.1 + 0.2, "d": np.int64(5), "none": None,
           "nan": float("nan"), "f32": np.arange(6, dtype=np.float32).reshape(2, 3)[:, ::2], "empty": np.zeros((0, 4, 4)),
           "flag": True, "text": "put the tape in the bowl", "list": [np.float32(1.5), 3]}
    import threading

    sender = threading.Thread(target=ps.send_msg, args=(a, msg))  # 2 MB do not fit in the socket's buffer
    sender.start()
    got = ps.recv_msg(b)
    sender.join()
    for k in ("rgb", "T", "f32", "empty"):
        assert got[k].dtype == msg[k].dtype and got[k].shape == msg[k].shape
        assert got[k].tobytes() == np.ascontiguousarray(msg[k]).tobytes()
    assert got["w"] == msg["w"] and np.isnan(got["nan"]) and got["none"] is None and got["flag"] is True
    assert isinstance(got["d"], np.int64) and got["d"] == 5
    assert got["list"][0].dtype == np.float32 and got["list"][1] == 3 and got["text"] == msg["text"]
    got["rgb"][0, 0, 0] = 1  # writable, as an array the rollout made would be
    a.close(), b.close()


def test_addresses():
    assert ps.parse_address("") == ps.parse_address("default") == (ps.socket.AF_UNIX, ps.DEFAULT_ADDRESS)
    assert ps.parse_address("unix:/tmp/x.sock")[1] == "/tmp/x.sock"
    assert ps.parse_address("127.0.0.1:5560") == (ps.socket.AF_INET, ("127.0.0.1", 5560))
    assert ps.parse_address(":5560") == (ps.socket.AF_INET, ("127.0.0.1", 5560))
    with pytest.raises(ValueError):
        ps.parse_address("nowhere")


# ------------------------------------------------------------------ the server


@pytest.mark.parametrize("depth", [False, True])
def test_server_plans_are_the_in_process_plans_bit_for_bit(where, tmp_path, depth):
    """With the same seed, every rollout on the server, the first and the next, gets what a rollout that loads the
    model gets."""
    want = in_process(where, tmp_path, depth)
    with server(where, env={"FAKE_DEPTH": "1" if depth else "0"}) as (addr, _):
        for _ in range(2):  # the second rollout starts as clean as the first
            c = ps.PolicyServerClient(addr, seed=123)
            assert c.server_info["seed"] == 123
            got = run_calls(c, depth)
            c.close()
            for (P, W), (P0, W0) in zip(got, want):
                assert P.dtype == P0.dtype and W.dtype == W0.dtype
                assert P.tobytes() == P0.tobytes() and W.tobytes() == W0.tobytes()


def test_every_rollout_gets_fresh_noise_and_its_seed_replays_it(where):
    with server(where) as (addr, _):
        runs = []
        for seed in (None, None, "again"):
            c = ps.PolicyServerClient(addr, seed=runs[0][0] if seed == "again" else None)
            runs.append((c.server_info["seed"], run_calls(c)))
            c.close()
            wait_free(addr)
    (s0, a), (s1, b), (s2, again) = runs
    assert s0 != s1 and s2 == s0
    assert a[0][0].tobytes() != b[0][0].tobytes()
    assert all(p.tobytes() == q.tobytes() and v.tobytes() == w.tobytes() for (p, v), (q, w) in zip(a, again))


def test_the_client_has_what_the_rollout_reads(where):
    with server(where, "--denoise-steps", "7", "--execution-horizon", "12", env={"FAKE_DEPTH": "1"}) as (addr, _):
        c = ps.PolicyServerClient(addr)
        assert (c.horizon, c.dt, c.execution_horizon, c.rtc) == (32, 0.05, 12, True)
        assert c.depth_mode == "pointmap" and c.depth_hw == (192, 256) and c.depth_range == (0.05, 3.0)
        assert c.policy.config.depth_intrinsics == [190.2, 190.2, 128.2, 95.5]
        assert c.delay_steps(0.26) == 6
        info = c.server_info
        assert info["checkpoint"] == str(Path(where["ckpt"]).resolve()) and info["denoise_steps_used"] == 7
        assert info["policy_type"] == "fake" and info["deploy_client"] == str(Path(where["deploy"]).resolve())
        c.close()


def test_a_second_rollout_is_refused_while_one_runs(where):
    with server(where) as (addr, _):
        first = ps.PolicyServerClient(addr)
        with pytest.raises(ps.ServerError, match="busy"):
            ps.PolicyServerClient(addr)
        st = ps.status(addr)
        assert st["busy"]["pid"] == os.getpid()
        run_calls(first)  # the first is not disturbed
        first.close()
        assert wait_free(addr)
        ps.PolicyServerClient(addr).close()  # and now a new one may start


def test_no_server_is_a_clear_error(where):
    with pytest.raises(ps.ServerError, match="no policy server at .* Start one"):
        ps.PolicyServerClient(where["sock"])


def test_a_server_that_dies_mid_run_fails_the_next_plan(where):
    with server(where) as (addr, proc):
        c = ps.PolicyServerClient(addr)
        run_calls(c)
        proc.kill()
        proc.wait()
        rgb, T, _, _ = calls()
        with pytest.raises(ps.ServerError, match="lost the policy server"):
            c.infer(rgb, T, T, 0.05)
        with pytest.raises(ps.ServerError):  # and never an old answer afterwards
            c.infer(rgb, T, T, 0.05)


def test_a_server_that_hangs_fails_the_plan_after_the_timeout(where):
    with server(where, env={"FAKE_PLAN_S": "1.5"}) as (addr, _):
        c = ps.PolicyServerClient(addr, timeout=0.5)
        rgb, T, _, _ = calls()
        t = time.monotonic()
        with pytest.raises(ps.ServerError, match="did not answer within 0.5 s"):
            c.infer(rgb, T, T, 0.05)
        assert time.monotonic() - t < 1.2


def test_an_error_in_infer_is_passed_on_and_the_server_stays_up(where):
    with server(where, env={"FAKE_DEPTH": "1"}) as (addr, proc):
        c = ps.PolicyServerClient(addr)
        rgb, T, _, _ = calls()
        with pytest.raises(ps.ServerError, match="infer.. failed: TypeError"):
            c.infer(rgb, T, T, 0.05)  # a depth policy without depth
        c.close()
        assert proc.poll() is None
        c = ps.PolicyServerClient(addr)
        run_calls(c, depth=True)
        c.close()


def test_one_server_per_address(where):
    with server(where) as (addr, _):
        r = subprocess.run([sys.executable, str(HERE / "policy_server.py"), "--checkpoint", where["ckpt"],
                            "--deploy-client", where["deploy"], "--address", addr], capture_output=True, text=True)
        assert r.returncode != 0 and "already running" in r.stderr
    assert not os.path.exists(where["sock"])  # removed when the server stops


def test_tcp_on_this_machine(where):
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with server(where, address=f"127.0.0.1:{port}") as (addr, _):
        c = ps.PolicyServerClient(addr)
        run_calls(c)
        c.close()


# ------------------------------------------------------------------ the rollout through it


def rollout(monkeypatch, tmp_path, script, flags, seed=0):
    """fake_run, with the virtual clock taken away also when the run raises (the server's shutdown needs real time)."""
    try:
        return fake_run(monkeypatch, tmp_path, script, flags, seed=seed)
    finally:
        monkeypatch.undo()


def wait_free(addr, within=5.0):
    """True once the server says no rollout is using it (it notices a closed connection a moment later)."""
    t = time.monotonic()
    while ps.status(addr)["busy"] is not None:
        if time.monotonic() - t > within:
            return False
        time.sleep(0.02)
    return True


@pytest.fixture(scope="module")
def script():
    return load_script((HERE / "iphumi_rollout.py").read_text(), "ir_policy_server")


def model_flags(where):
    return ["--policy", "iphumi", "--deploy-client", where["deploy"], "--device", "cpu"]


def test_a_rollout_through_the_server_sends_what_one_with_the_model_sends(monkeypatch, tmp_path, where, script):
    """The whole rollout on the fake bridge's virtual clock, the same seed on both sides: every chunk sent, start
    step and rows, bit for bit."""
    monkeypatch.setenv("FAKE_SEED", "7")
    b_in, log_in = rollout(monkeypatch, tmp_path, script, [*model_flags(where), "--checkpoint", where["ckpt"]])
    with server(where) as (addr, _):
        monkeypatch.setattr(ps.PolicyServerClient.__init__, "__defaults__", (ps.DEFAULT_ADDRESS, 10.0, 3.0, 7))
        b_srv, log_srv = rollout(monkeypatch, tmp_path, script, ["--policy", "iphumi", "--policy-server", addr],
                                 seed=1)
    assert len(b_in.submits) == len(b_srv.submits) > 10
    for (s0, r0, _), (s1, r1, _) in zip(b_in.submits, b_srv.submits):
        assert s0 == s1 and r0.tobytes() == r1.tobytes()
    assert log_srv["chunk_rel_pos"].tobytes() == log_in["chunk_rel_pos"].tobytes()


def test_the_log_says_what_the_server_ran(monkeypatch, tmp_path, where, script):
    import json

    with server(where, "--denoise-steps", "6", "--no-rtc") as (addr, _):
        _, log = rollout(monkeypatch, tmp_path, script, ["--policy", "iphumi", "--policy-server", addr])
    assert log["run_checkpoint"].item() == str(Path(where["ckpt"]).resolve())
    assert log["run_denoise_steps"].item() == 6 and not log["run_rtc"].item()
    info = json.loads(log["run_policy_server"].item())
    assert info["checkpoint"] == log["run_checkpoint"].item() and info["denoise_steps_used"] == 6
    assert info["deploy_client"] == str(Path(where["deploy"]).resolve())
    assert len(log["chunk_server_s"]) == len(log["chunk_k0"]) and np.all(log["chunk_server_s"] > 0)


@pytest.mark.parametrize("flags,why", [
    (["--checkpoint", "/elsewhere/pretrained_model"], "--checkpoint /elsewhere/pretrained_model"),
    (["--denoise-steps", "4"], "--denoise-steps 4 .the server runs 10."),
    (["--no-rtc"], "--no-rtc"),
    (["--deploy-client", "/elsewhere/06_deploy_client.py"], "--deploy-client"),
    (["--task", "stack the cups"], "--task stack the cups"),
])
def test_a_rollout_asking_for_other_settings_is_refused(monkeypatch, tmp_path, where, script, flags, why):
    with server(where) as (addr, _):
        with pytest.raises(SystemExit, match=f"other settings than this rollout asks for: {why}"):
            rollout(monkeypatch, tmp_path, script, ["--policy", "iphumi", "--policy-server", addr, *flags])
        assert wait_free(addr)  # and it let go of the server


def test_the_same_settings_given_again_are_fine(monkeypatch, tmp_path, where, script):
    with server(where) as (addr, _):
        rollout(monkeypatch, tmp_path, script, ["--policy", "iphumi", "--policy-server", addr, "--checkpoint",
                                                 where["ckpt"] + "/", "--denoise-steps", "10", "--deploy-client",
                                                 where["deploy"]])


def test_state_motion_must_match_the_servers(monkeypatch, tmp_path, where, script):
    with server(where, env={"STATE_MOTION": "zero"}) as (addr, _):
        monkeypatch.setenv("STATE_MOTION", "plan_d")
        with pytest.raises(SystemExit, match="STATE_MOTION=plan_d here .the server was started with zero."):
            rollout(monkeypatch, tmp_path, script, ["--policy", "iphumi", "--policy-server", addr])
        monkeypatch.setenv("STATE_MOTION", "zero")
        rollout(monkeypatch, tmp_path, script, ["--policy", "iphumi", "--policy-server", addr])


def test_runs_one_after_another_in_one_process_each_get_the_server(monkeypatch, tmp_path, where, script):
    """eval_assist runs every episode as one rollout in the same process: each must let go of the server, also one
    that ends on an error before its first plan."""
    with server(where) as (addr, _):
        flags = ["--policy", "iphumi", "--policy-server", addr]
        _, a = rollout(monkeypatch, tmp_path, script, flags, seed=1)
        with pytest.raises(FileNotFoundError):
            rollout(monkeypatch, tmp_path, script, [*flags, "--track-comp", str(tmp_path / "missing.npz")])
        assert wait_free(addr)
        _, b = rollout(monkeypatch, tmp_path, script, flags, seed=2)
    import json

    seeds = [json.loads(z["run_policy_server"].item())["seed"] for z in (a, b)]
    assert seeds[0] != seeds[1]  # each its own fresh noise, as in a new process


def test_no_server_stops_the_rollout_before_the_bridge(monkeypatch, tmp_path, where, script):
    with pytest.raises(SystemExit, match="no policy server"):
        rollout(monkeypatch, tmp_path, script, ["--policy", "iphumi", "--policy-server", where["sock"]])


def test_the_scripted_policy_takes_no_server(monkeypatch, tmp_path, script):
    with pytest.raises(SystemExit, match="--policy-server is for --policy iphumi"):
        rollout(monkeypatch, tmp_path, script, ["--policy-server"])


def test_a_server_crash_mid_rollout_disarms_and_saves(monkeypatch, tmp_path, where, script):
    """The server dies while the arm plays a chunk: the next plan fails, the run stops the way it stops on any error
    (disarmed, log saved), and nothing more is sent."""
    with server(where) as (addr, proc):
        orig = ps.PolicyServerClient.infer
        n = {"plans": 0}

        def infer(self, *a, **k):
            n["plans"] += 1
            if n["plans"] == 6:  # two warm-ups, three chunks, then the server is gone
                proc.kill()
                proc.wait()
            return orig(self, *a, **k)

        disarms = []
        orig_disarm = live.FakeBridge.disarm

        def disarm(self):
            disarms.append((len(self.submits), self.armed))
            return orig_disarm(self)

        monkeypatch.setattr(ps.PolicyServerClient, "infer", infer)
        monkeypatch.setattr(live.FakeBridge, "disarm", disarm)
        with pytest.raises(ps.ServerError, match="lost the policy server"):
            rollout(monkeypatch, tmp_path, script, ["--policy", "iphumi", "--policy-server", addr])
    log = np.load(tmp_path / "ir_policy_server-0.npz")
    assert len(log["chunk_k0"]) == 3  # the three chunks before the crash are in the log
    assert disarms and disarms[0][1]  # disarmed while armed, right after the failed plan
    assert disarms[0][0] == 1 + 3  # the move to the start pose and the three chunks: nothing sent after the crash


def test_without_the_option_nothing_imports_the_server(monkeypatch, tmp_path, script):
    sys.modules.pop("policy_server", None)
    rollout(monkeypatch, tmp_path, script, [])
    assert "policy_server" not in sys.modules
    sys.modules["policy_server"] = ps
