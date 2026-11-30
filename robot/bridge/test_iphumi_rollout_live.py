"""The console's chunk view of a policy run, and --step-mode, in bridge/iphumi_rollout.py.

    python -m pytest bridge/test_iphumi_rollout_live.py -q          (needs mujoco, mink and i2rt; no policy)

Two kinds of test:

* On a fake bridge with a virtual clock (FakeBridge): the arm tracks its target perfectly and time moves only when the
  script sleeps, so a run is exactly repeatable. This is where "identical" can be asserted bit for bit: the chunks a
  run without --step-mode sends against those of the script as committed (git HEAD), and step mode against full speed.
* Against a real MuJoCo sim bridge (yam_bridge_server.py --sim on a port of its own; never the arm): what the saved
  rollout says was played against the bridge's own log, and a pause longer than the bridge's client timeout.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import sim_rollout_harness as harness  # noqa: E402

ARGS = ["--policy", "scripted", "--camera", "synthetic", "--telemetry", "", "--record", "", "--keep", "",
        "--start-q=" + harness.START_Q, "--script-latency", "0.275", "--duration", "4"]


# ------------------------------------------------------------------ a fake bridge on a virtual clock


class Clock:
    """time.monotonic / time.sleep / time.time for the script: only sleep() moves time."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, s):
        self.now += max(float(s), 0.0)

    def time(self):
        return 1.7e9 + self.now


class FakeBridge:
    """The bridge's interface, played on the virtual clock: step k starts at t0 + k / hz, the target at the start of
    a step is the row of the newest plan submitted before it (held at its last row), and the arm is exactly there."""

    def __init__(self, clock: Clock, n_dof: int = 7, hz: float = 20.0):
        self.c, self.hz, self.n = clock, hz, n_dof
        self.t0 = clock.now
        self.armed = False
        self.plan, self.plan_start = None, 0
        self.target = np.zeros(n_dof)
        self.target[1:4] = [1.0, 0.8, -0.3]  # where the sim starts is not important: it is the same for every run
        self.rows = []  # (step, desired) for every step since arming
        self.done = -1  # newest step written to rows
        self.submits = []  # every submit_chunk: (start, rows, reply)

    def _step(self):
        return int(math.floor((self.c.now - self.t0) * self.hz))

    def _advance(self):
        k = self._step()
        while self.done < k:
            self.done += 1
            if self.armed and self.plan is not None:
                i = self.done - self.plan_start
                if 0 <= i < len(self.plan):
                    self.target = self.plan[i].copy()
            if self.armed:
                self.rows.append((self.done, self.target.copy()))
        return k

    def info(self):
        return {"hz": self.hz, "gripper_index": self.n - 1, "num_dofs": self.n, "client_timeout": 1.0,
                "step_limit": np.full(self.n, 1.0 / self.hz), "servo_hz": 100.0, "max_jump": 0.3, "sim": True}

    def state(self):
        k = self._advance()
        return {"step": k, "time": self.c.now - self.t0, "armed": self.armed, "joint_pos": self.target.copy(),
                "target": self.target.copy(), "plan_start": self.plan_start,
                "plan_end": None if self.plan is None else self.plan_start + len(self.plan)}

    def arm(self):
        self._advance()
        self.armed, self.plan = True, None
        self.rows.clear()
        return {"step": self._step(), "target": self.target.copy()}

    def disarm(self):
        self._advance()
        self.armed, self.plan = False, None
        return {"step": self._step()}

    def submit_chunk(self, start, actions):
        k = self._advance()
        a = np.asarray(actions, dtype=float)
        first = k + 1 - int(start)
        if not self.armed:
            res = {"accepted": False, "reason": "not_armed", "step": k}
        elif first >= len(a):
            res = {"accepted": False, "reason": "stale", "step": k, "delay": first}
        else:
            self.plan, self.plan_start = a.copy(), int(start)
            res = {"accepted": True, "step": k, "delay": first}
        self.submits.append((int(start), a.copy(), dict(res)))
        return res

    def log(self, last_n=0):
        self._advance()
        rows = self.rows[-last_n:] if last_n else self.rows
        if not rows:
            return {"step": np.zeros(0, int)}
        d = np.array([r[1] for r in rows])
        return {"step": np.array([r[0] for r in rows]), "desired": d, "target": d.copy(), "measured": d.copy()}

    def stats(self, reset=False):
        return {"dry_ticks": 0, "rate_limited_ticks": 0, "err_max": np.zeros(self.n)}

    def close(self):
        pass


class Typing:
    """Lines for step mode, each handed over after a real pause (the virtual clock races on meanwhile, as it does
    for a person who takes their time); then it waits, so the input never ends."""

    def __init__(self, lines, pause=(0.0, 0.03), seed=0):
        self.lines, self.pause, self.rng = list(lines), pause, random.Random(seed)

    def __iter__(self):
        for line in self.lines:
            threading.Event().wait(self.rng.uniform(*self.pause))
            yield line + "\n"
        threading.Event().wait()


def load_script(source: str, name: str):
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(HERE / "iphumi_rollout.py")
    sys.modules[name] = mod
    exec(compile(source, str(HERE / "iphumi_rollout.py"), "exec"), mod.__dict__)
    return mod


def fake_run(monkeypatch, tmp_path, mod, extra=(), lines=None, seed=0):
    """main() of ``mod`` against a FakeBridge on a virtual clock. Returns (bridge, npz log)."""
    clock = Clock()
    bridges = []

    def make(host, port):
        bridges.append(FakeBridge(clock))
        return bridges[-1]

    monkeypatch.setattr(mod, "YamBridge", make)
    monkeypatch.setattr(time, "monotonic", clock.monotonic)
    monkeypatch.setattr(time, "sleep", clock.sleep)
    monkeypatch.setattr(time, "time", clock.time)
    if lines is not None:
        monkeypatch.setattr(sys, "stdin", Typing(lines, seed=seed))
    out = tmp_path / f"{mod.__name__}-{seed}.npz"
    monkeypatch.setattr(sys, "argv", ["iphumi_rollout.py", *ARGS, "--out", str(out), *extra])
    mod.main()
    monkeypatch.undo()
    return bridges[0], dict(np.load(out))


@pytest.fixture(scope="module")
def current():
    return load_script((HERE / "iphumi_rollout.py").read_text(), "ir_current")


def test_without_step_mode_the_chunks_sent_are_unchanged(monkeypatch, tmp_path, current):
    """Every submit_chunk of a run without --step-mode, start step and rows bit for bit, against the script as it is
    committed (git HEAD). With the rollout record on, which only reads what is sent."""
    head = subprocess.run(["git", "show", "HEAD:bridge/iphumi_rollout.py"], cwd=REPO, capture_output=True, text=True)
    if head.returncode != 0:
        pytest.skip("git HEAD's iphumi_rollout.py is not available")
    old = load_script(head.stdout, "ir_head")
    b_old, _ = fake_run(monkeypatch, tmp_path, old)
    extra = ["--start-speed", "0.4"] if "--start-speed" not in head.stdout else []  # HEAD's speed to the start pose
    b_new, _ = fake_run(monkeypatch, tmp_path, current, ["--rollout-runs", str(tmp_path / "runs"), *extra])
    assert len(b_old.submits) == len(b_new.submits) > 5
    for (s0, r0, a0), (s1, r1, a1) in zip(b_old.submits, b_new.submits):
        assert s0 == s1 and a0 == a1
        assert np.array_equal(r0, r1)
    saved = list((tmp_path / "runs" / "rollouts").glob("policy-*.json"))
    assert len(saved) == 1 and not json.loads(saved[0].read_text())["summary"]["running"]


@pytest.mark.parametrize("extra, rtc, phone", [
    ([], True, ""),
    (["--no-rtc", "--phone", "iPhone 15 Pro, plate at 20 deg", "--checkpoint", "/ckpt/run-7/pretrained_model",
      "--denoise-steps", "4", "--smooth-rows", "5", "--execution-horizon", "12"], False, "iPhone 15 Pro, plate at 20 deg"),
])
def test_log_records_the_run_settings(monkeypatch, tmp_path, current, capsys, extra, rtc, phone):
    """The log keeps the checkpoint, denoise steps, smoothing window, execution horizon, RTC on/off, --phone and every
    parsed argument as JSON; the summary prints them."""
    _, log = fake_run(monkeypatch, tmp_path, current, ["--rollout-runs", "", *extra])
    args = json.loads(str(log["run_args"]))
    want = {"checkpoint": "", "denoise_steps": 10, "smooth_rows": 9, "execution_horizon": 16}
    if extra:
        want = {"checkpoint": "/ckpt/run-7/pretrained_model", "denoise_steps": 4, "smooth_rows": 5,
                "execution_horizon": 12}
    for k, v in want.items():
        assert log[f"run_{k}"].shape == () and log[f"run_{k}"].item() == v and args[k] == v
    assert log["run_rtc"].dtype == bool and bool(log["run_rtc"]) is rtc and args["no_rtc"] is (not rtc)
    assert str(log["run_phone"]) == phone and args["phone"] == phone
    assert args["policy"] == "scripted" and args["duration"] == 4.0 and args["out"].endswith(".npz")
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("Settings: "))
    assert f"{want['denoise_steps']} denoise steps" in line and f"over {want['smooth_rows']} rows" in line
    assert f"execution horizon {want['execution_horizon']}" in line and f"RTC {'on' if rtc else 'off'}" in line
    assert (phone or "(not given)") in line and (want["checkpoint"] or "(none)") in line


def played_by_policy_step(bridge: FakeBridge, log: dict) -> dict:
    base = int(log["chunk_k0"][0])
    desired = dict(bridge.rows)
    if "step_policy_step" in log:
        return {int(p): desired[int(b)] for p, b in zip(log["step_policy_step"], log["step_bridge_step"])}
    return {k - base: q for k, q in desired.items() if k >= base}


@pytest.mark.parametrize("batches", [["100000"], ["1", "5", "10"], ["1"] * 3 + ["7", "", "c"]])
def test_step_mode_plays_what_full_speed_plays(monkeypatch, tmp_path, current, batches):
    """The same observation steps, landing steps and commanded target at every policy step (1e-9) as full speed:
    one batch, batches of 1, 5 and 10 with pauses of random length, and a mix that ends in c (full speed)."""
    b_full, log_full = fake_run(monkeypatch, tmp_path, current, ["--rollout-runs", ""])
    b_step, log_step = fake_run(monkeypatch, tmp_path, current, ["--rollout-runs", "", "--step-mode"],
                                lines=batches * 200, seed=len(batches))
    o_full, l_full = harness.chunk_steps(log_full)
    o_step, l_step = harness.chunk_steps(log_step)
    n = min(len(o_full), len(o_step))
    assert n >= 8
    assert o_step[:n] == o_full[:n]
    assert l_step[:n] == l_full[:n]
    full, step = played_by_policy_step(b_full, log_full), played_by_policy_step(b_step, log_step)
    common = [t for t in step if t in full and t >= l_full[0]]
    assert len(common) > 60
    assert max(float(np.abs(step[t] - full[t]).max()) for t in common) <= 1e-9
    assert len(log_step["batch_n"]) >= 1


def test_saved_rollout_is_what_was_sent_fake(monkeypatch, tmp_path, current):
    """The played path of the saved rollout (rerun.commanded) is the target the bridge was given at the start of
    every step, for a step-mode run on the fake bridge."""
    from yam_console import rerun

    b, log = fake_run(monkeypatch, tmp_path, current, ["--rollout-runs", str(tmp_path / "runs"), "--step-mode"],
                      lines=["3", "5", "11"] * 100, seed=3)
    r = json.loads(next((tmp_path / "runs" / "rollouts").glob("policy-*.json")).read_text())
    played = rerun.commanded(r)
    want = played_by_policy_step(b, log)
    steps = [t for t in range(r["chunks"][0]["land_step"], r["steps"]) if t in want]
    assert len(steps) > 60
    assert max(float(np.abs(played[t] - want[t]).max()) for t in steps) <= 1e-9
    for c in r["chunks"]:  # the observation is where the frame and joints were read; row 0 is where it starts
        assert c["land_step"] == c["start_step"] + c["d"] and c["obs_step"] <= c["start_step"]
        assert c["frame"] is not None and c["rtc"]["execution_horizon"] == 16
    assert r["chunks"][0]["start_step"] > r["chunks"][0]["obs_step"]  # the first chunk was inferred at rest


# ------------------------------------------------------------------ against the MuJoCo sim bridge


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    pytest.importorskip("mujoco")
    folder = tmp_path_factory.mktemp("sim")
    s = harness.SimBridge(folder / "bridge.log")
    yield s, folder
    s.close()


def check_saved_against_bridge(run: dict) -> int:
    from yam_console import rerun

    r, log = run["rollout"], run["log"]
    played = rerun.commanded(r)
    want = harness.by_policy_step(log)
    steps = [t for t in range(r["chunks"][0]["land_step"], r["steps"]) if t in want]
    assert len(steps) > 40
    assert max(float(np.abs(played[t] - want[t]).max()) for t in steps) <= 1e-9
    return len(steps)


def test_sim_saved_rollout_is_what_the_bridge_played(sim):
    """A full-speed run on the sim: at every step from the first hand-over on, the saved rollout's played target is
    the target the bridge's own log says it was given (its ``desired`` at the start of the step)."""
    s, folder = sim
    run = harness.run_rollout(s.port, folder, "full")
    assert not run["rollout"]["summary"]["running"]
    check_saved_against_bridge(run)


def test_sim_step_mode_pause_longer_than_the_client_timeout(sim):
    """Batches of 1, 5 and 10 with random pauses, one of them 2.5 s (the bridge disarms a client silent for 1 s): the
    run is never disarmed, every chunk is accepted, and the saved rollout is what the bridge played."""
    s, folder = sim
    assert float(s.info["client_timeout"]) < 2.5
    run = harness.run_rollout(s.port, folder, "steps", batches=[1, 5, 10], long_pause=2.5, seed=1)
    log = run["log"]
    assert "no longer taking chunks" not in run["out"] and "disarm" not in run["out"].lower()
    assert np.all(log["chunk_accepted"])
    walls = np.diff(log["batch_wall"])
    assert walls.max() > 2.5  # the long pause really happened between two batches
    check_saved_against_bridge(run)
