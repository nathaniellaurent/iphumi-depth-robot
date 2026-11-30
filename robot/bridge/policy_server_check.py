"""The policy server against loading the model in the rollout, with a real checkpoint: same plans, added time, start-up.

    python bridge/policy_server_check.py --checkpoint <.../pretrained_model> [--deploy-client ...] [--depth]

One model is loaded at a time (each step is its own process, started after the last one ended):
  1. a process that loads the model itself makes the rollout's calls: two warm-ups, then plans that each carry the
     previous plan's leftover (real-time chunking), on a 960 x 720 frame (and a 256 x 192 depth map with --depth),
     after seeding the random generators with SEED;
  2. a server is started with the same settings, and a second process makes the same calls through it, twice (two
     rollouts in a row, each asking for SEED). Every plan must be the same bit for bit;
  3. the time each plan adds (round trip minus the server's own time), and the time from starting the process to its
     first plan after the two warm-ups, with and without the server;
  4. the same plans with a busy thread beside them (Python code holding the interpreter, as the console's index
     rebuild once did), with the model in the process and with it on the server.
--rollout instead times the real rollout script (dry run, synthetic camera, a stand-in bridge on the real clock):
from starting it to its first plan, with and without the server.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy_server as ps  # noqa: E402

FRAMES = HERE.parent / "runs" / "frames"
N_PLANS = 6  # plans compared bit for bit, after the two warm-ups
N_TIMED = 30  # more plans for the timing
N_BUSY = 4
SEED = 20261129


def inputs(depth: bool):
    """A recorded wrist frame at the live camera's 960 x 720, poses that move a little each plan, and a depth map."""
    import cv2

    frame = next(iter(sorted(FRAMES.glob("*/00010.jpg"))), None) if FRAMES.exists() else None
    if frame is not None:
        rgb = np.ascontiguousarray(cv2.resize(cv2.imread(str(frame)), (960, 720))[:, :, ::-1])
    else:
        rgb = np.random.default_rng(0).integers(0, 255, (720, 960, 3), dtype=np.uint8)
    T = np.eye(4)
    T[:3, :3] = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
    T[:3, 3] = [0.32, 0.0, 0.21]
    dep = {}
    if depth:
        yy, xx = np.mgrid[0:192, 0:256]
        dep = {"depth": (0.35 + 0.002 * yy + 0.0005 * xx).astype(np.float32),
               "depth_intrinsics": np.array([190.6, 190.4, 128.3, 95.2], np.float32)}
    return rgb, T, dep


def plans(client, depth: bool, n: int, stamps=None, warm: int = 2):
    """The rollout's calls: two warm-ups (the arm still), then n plans each given the last one's leftover with d = 5.
    -> (poses, widths) of every call, seconds per call, and the client's own times when it reports them.
    stamps: the clock (time.time) at the end of each call."""
    rgb, T, dep = inputs(depth)
    out, secs, server = [], [], []
    stamps = stamps if stamps is not None else []
    w = 0.0731
    for _ in range(warm):
        t = time.perf_counter()
        out.append(client.infer(rgb, T, T, w, **dep))
        secs.append(time.perf_counter() - t)
        stamps.append(time.time())
        server.append(getattr(client, "last_server_s", float("nan")))
    P, W = out[-1]
    T_prev = T
    for k in range(n):
        T_now = T_prev.copy()
        T_now[:3, 3] += [0.0008, -0.0003, -0.0006]
        d = 5
        t = time.perf_counter()
        P, W = client.infer(rgb, T_now, T_prev, w, P[d:], W[d:], inference_delay=d, **dep)
        secs.append(time.perf_counter() - t)
        stamps.append(time.time())
        server.append(getattr(client, "last_server_s", float("nan")))
        out.append((P, W))
        T_prev = T_now
    return out, secs, server


class Busy:
    """A thread that keeps the interpreter busy in long single calls (json.loads of 2 MB, about 15 ms each, with
    20 ms pauses between them), like rewriting an index of saved runs: other Python threads of the same process wait
    for each call to finish."""

    def __init__(self):
        self.text = json.dumps([{"step": i, "q": [0.1 * i] * 7, "name": f"run-{i}"} for i in range(20000)])
        self.stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.is_set():
            json.loads(self.text)
            time.sleep(0.02)

    def __enter__(self):
        t = time.perf_counter()
        json.loads(self.text)
        self.call_ms = (time.perf_counter() - t) * 1000
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.t.join()


def child(a) -> None:
    """One process: in-process (--mode inproc) or through the server (--mode server). Saves plans and times."""
    t_launch = float(os.environ["T_LAUNCH"])
    res = {}
    if a.mode == "inproc":
        import torch  # noqa: F401  (what the rollout imports with the deploy client)

        client = ps.load_policy_client(Path(a.deploy_client))(a.checkpoint, a.task, a.device,
                                                               denoise_steps=a.denoise_steps,
                                                               execution_horizon=a.execution_horizon, rtc=True)
        ps.seed_everything(SEED)
        runs = 1
    else:
        client = None
        runs = 2
    arrays = {}
    for r in range(runs):
        if a.mode == "server":
            client = ps.PolicyServerClient(a.address, timeout=60, seed=SEED)
        stamps = []
        out, secs, server = plans(client, a.depth, N_PLANS + N_TIMED, stamps)
        if r == 0:
            res["first_plan_from_launch_s"] = stamps[2] - t_launch  # two warm-ups, then the first plan
        for i, (P, W) in enumerate(out[: 2 + N_PLANS]):
            arrays[f"r{r}_P{i}"], arrays[f"r{r}_W{i}"] = np.asarray(P), np.asarray(W)
        res[f"r{r}_secs"], res[f"r{r}_server"] = secs, server
        if a.mode == "server":
            client.close()
    np.savez(a.out, **arrays)
    Path(a.out).with_suffix(".json").write_text(json.dumps(res))
    if a.mode == "server":
        client = ps.PolicyServerClient(a.address, timeout=600)
    with Busy() as b:
        res["busy_call_ms"] = b.call_ms
        _, secs, server = plans(client, a.depth, N_BUSY, warm=1)
    res["busy_secs"], res["busy_server"] = secs[1:], server[1:]
    _, secs, _ = plans(client, a.depth, N_BUSY, warm=1)
    res["quiet_secs"] = secs[1:]
    if a.mode == "server":
        client.close()
    Path(a.out).with_suffix(".json").write_text(json.dumps(res))


def run_child(a, mode: str, out: Path, extra=()):
    cmd = [sys.executable, __file__, "--child", mode, "--out", str(out), "--checkpoint", a.checkpoint,
           "--deploy-client", a.deploy_client, "--device", a.device, "--denoise-steps", str(a.denoise_steps),
           "--execution-horizon", str(a.execution_horizon), "--address", a.address, *(["--depth"] if a.depth else []),
           *extra]
    subprocess.run(cmd, check=True, env={**os.environ, "T_LAUNCH": repr(time.time())})
    return dict(np.load(out)), json.loads(out.with_suffix(".json").read_text())


def start_server(a):
    t = time.time()
    proc = subprocess.Popen([sys.executable, str(HERE / "policy_server.py"), "--checkpoint", a.checkpoint,
                             "--deploy-client", a.deploy_client, "--device", a.device, "--denoise-steps",
                             str(a.denoise_steps), "--execution-horizon", str(a.execution_horizon),
                             "--address", a.address])
    while True:
        try:
            ps.status(a.address)
            return proc, time.time() - t
        except OSError:
            if proc.poll() is not None:
                sys.exit("the server stopped while starting")
            time.sleep(0.2)


def stop_server(proc):
    proc.send_signal(2)
    proc.wait(60)


def ms(v):
    v = np.asarray(v) * 1000
    return f"median {np.median(v):.1f} ms, max {v.max():.1f} ms"


def compare(a) -> dict:
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    print(f"== {a.checkpoint}\n-- 1. the model loaded in the process", flush=True)
    ref, rres = run_child(a, "inproc", work / "inproc.npz")
    print("-- 2. the server", flush=True)
    proc, ready_s = start_server(a)
    try:
        got, sres = run_child(a, "server", work / "server.npz")
    finally:
        stop_server(proc)
    same = {}
    for r in (0, 1):
        same[r] = all(ref[f"r0_{k}{i}"].dtype == got[f"r{r}_{k}{i}"].dtype
                      and ref[f"r0_{k}{i}"].tobytes() == got[f"r{r}_{k}{i}"].tobytes()
                      for i in range(2 + N_PLANS) for k in "PW")
        worst = max(float(np.max(np.abs(ref[f"r0_P{i}"][:, :3, 3] - got[f"r{r}_P{i}"][:, :3, 3])))
                    for i in range(2 + N_PLANS))
        print(f"rollout {r + 1} on the server: {'the same bit for bit' if same[r] else 'DIFFERENT'} over "
              f"{2 + N_PLANS} calls (2 warm-ups, {N_PLANS} plans with a leftover); largest position difference "
              f"{worst * 1000:.6f} mm")
    rt = np.array(sres["r0_secs"][2:] + sres["r1_secs"][2:])
    sv = np.array(sres["r0_server"][2:] + sres["r1_server"][2:])
    added = rt - sv
    inp = np.array(rres["r0_secs"][2:])
    summary = {
        "checkpoint": a.checkpoint, "same_bit_for_bit": same, "server_start_s": ready_s,
        "plan_in_process": ms(inp), "plan_through_server": ms(rt), "added_by_server": ms(added),
        "first_plan_from_launch_in_process_s": rres["first_plan_from_launch_s"],
        "first_plan_from_launch_with_server_s": sres["first_plan_from_launch_s"],
        "busy_thread_call_ms": rres["busy_call_ms"],
        "in_process_quiet": ms(rres["quiet_secs"]), "in_process_busy_thread": ms(rres["busy_secs"]),
        "server_quiet": ms(sres["quiet_secs"]), "server_busy_thread": ms(sres["busy_secs"]),
        "server_busy_thread_added": ms(np.array(sres["busy_secs"]) - np.array(sres["busy_server"])),
    }
    for k, v in summary.items():
        print(f"  {k}: {v}")
    (work / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


# ------------------------------------------------------------------ the real rollout script, timed


ROLLOUT_CHILD = r"""
import json, os, sys, time
sys.path.insert(0, {bridge!r})
import numpy as np
import iphumi_rollout as ir
import test_iphumi_rollout_live as live


class RealClock:
    @property
    def now(self):
        return time.monotonic()


ir.YamBridge = lambda host, port: live.FakeBridge(RealClock())
first = {{}}
orig_infer = None


def watch(client_cls):
    orig = client_cls.infer
    n = {{"calls": 0}}

    def infer(self, *a, **k):
        out = orig(self, *a, **k)
        n["calls"] += 1
        if n["calls"] == 3:  # two warm-ups, then the first plan
            first["s"] = time.time() - float(os.environ["T_LAUNCH"])
        return out
    client_cls.infer = infer


import policy_server
watch(policy_server.PolicyServerClient)
orig_lpc = ir.load_policy_client


def lpc(path):
    cls = orig_lpc(path)
    watch(cls)
    return cls


ir.load_policy_client = lpc
sys.argv = ["iphumi_rollout.py", *json.loads(os.environ["ROLLOUT_ARGS"])]
ir.main()
print("FIRST_PLAN_FROM_LAUNCH_S", first.get("s"))
"""


def rollout_times(a) -> dict:
    base = ["--dry-run", "--camera", "synthetic", "--telemetry", "", "--record", "", "--keep", "", "--rollout-runs", "",
            "--duration", "2", "--denoise-steps", str(a.denoise_steps), "--out", str(Path(a.work) / "rollout.npz"),
            "--iphumi-meta", a.iphumi_meta]
    code = ROLLOUT_CHILD.format(bridge=str(HERE))

    def once(extra):
        env = {**os.environ, "T_LAUNCH": repr(time.time()), "ROLLOUT_ARGS": json.dumps(base + extra)}
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("FIRST_PLAN_FROM_LAUNCH_S")]
        if r.returncode or not line:
            print(r.stdout[-3000:], r.stderr[-3000:])
            sys.exit("the rollout failed")
        return float(line[0].split()[1])

    Path(a.work).mkdir(parents=True, exist_ok=True)
    res = {"rollout_first_plan_in_process_s": once(["--checkpoint", a.checkpoint, "--deploy-client", a.deploy_client])}
    proc, ready_s = start_server(a)
    try:
        res["server_start_s"] = ready_s
        res["rollout_first_plan_with_server_s"] = [once(["--policy-server", a.address]) for _ in range(3)]
    finally:
        stop_server(proc)
    print(json.dumps(res, indent=1))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--deploy-client", default=str(ps.IPHUMI / "scripts" / "06_deploy_client.py"))
    p.add_argument("--device", default="mps")
    p.add_argument("--denoise-steps", type=int, default=10)
    p.add_argument("--execution-horizon", type=int, default=16)
    p.add_argument("--task", default="put the tape in the bowl")
    p.add_argument("--depth", action="store_true", help="a depth policy: send a depth map and intrinsics too")
    p.add_argument("--address", default="/tmp/iphumi_policy_check.sock")
    p.add_argument("--work", default="/tmp/iphumi_policy_check")
    p.add_argument("--rollout", action="store_true", help="time the real rollout script instead")
    p.add_argument("--iphumi-meta", default=str(ps.IPHUMI / "data/lerobot/tape-bowl-v2/meta/iphumi.json"))
    p.add_argument("--child", default="", help=argparse.SUPPRESS)
    p.add_argument("--out", default="", help=argparse.SUPPRESS)
    a = p.parse_args()
    a.mode = a.child
    if a.child:
        child(a)
    elif a.rollout:
        rollout_times(a)
    else:
        compare(a)


if __name__ == "__main__":
    main()
