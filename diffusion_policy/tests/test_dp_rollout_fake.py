"""robot/bridge/iphumi_rollout.py running the Diffusion Policy through scripts/dp_deploy_client.py, against
the robot code's FakeBridge on a virtual clock (bridge/test_iphumi_rollout_live.py): no arm, no bridge server, no
phone. The rollout script is loaded from its folder and run as it is; nothing there is changed.

    PYTHONPATH=$PWD/src python -m pytest tests/test_dp_rollout_fake.py -q

Needs the robot code (robot/ in this repository, or YAM_INFERENCE=<path>), mujoco, mink and i2rt, and the
dp_run1 checkpoint (or DP_CHECKPOINT=<.../pretrained_model>). DP_ROLLOUT_DEVICE picks the device (default cpu,
which is deterministic, so step mode can be compared with full speed exactly).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.dont_write_bytecode = True  # leave no __pycache__ behind in robot/
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
YAM = Path(os.environ.get("YAM_INFERENCE", REPO.parent / "robot"))
CKPT = Path(os.environ.get("DP_CHECKPOINT", REPO / "outputs/dp_run1/060000/pretrained_model"))
CLIENT = REPO / "scripts" / "dp_deploy_client.py"
DEVICE = os.environ.get("DP_ROLLOUT_DEVICE", "cpu")
EPISODE_ROOT = REPO / "data" / "lerobot" / "tape-bowl-v3"
WIDTH_RANGE = (-0.005, 0.11)  # m: the dataset's widths run 0 .. 0.1027

if not (YAM / "bridge" / "test_iphumi_rollout_live.py").is_file() or not CKPT.is_dir():
    pytest.skip("needs the robot code and the DP checkpoint", allow_module_level=True)
pytest.importorskip("mujoco")
pytest.importorskip("mink")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def live():
    """The robot code's own fake-bridge helpers (FakeBridge, fake_run, played_by_policy_step, harness)."""
    return _load(YAM / "bridge" / "test_iphumi_rollout_live.py", "yam_test_iphumi_rollout_live")


@pytest.fixture(scope="module")
def rollout(live):
    return live.load_script((YAM / "bridge" / "iphumi_rollout.py").read_text(), "ir_dp")


def dp_args(*extra):
    return ["--policy", "iphumi", "--checkpoint", str(CKPT), "--deploy-client", str(CLIENT), "--device", DEVICE,
            "--rollout-runs", "", *extra]


def with_latency(monkeypatch, rollout, seconds: float, calls: list, inpaint=None):
    """The rollout's client, taking ``seconds`` of the virtual clock per inference (the real time is not counted).
    Every call with a leftover is noted in ``calls``: (leftover positions, new chunk's positions, delay d)."""
    real = rollout.load_policy_client

    def load(path):
        base = real(path)

        class Slow(base):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                if inpaint is not None:
                    self.inpaint = inpaint

            def infer(self, rgb, T_now, T_prev, width, leftover_poses=None, leftover_widths=None, inference_delay=0,
                      **k):
                poses, widths = super().infer(rgb, T_now, T_prev, width, leftover_poses, leftover_widths,
                                              inference_delay, **k)
                if leftover_poses is not None and inference_delay > 0:
                    calls.append((leftover_poses[:, :3, 3].copy(), poses[:, :3, 3].copy(), int(inference_delay)))
                time.sleep(seconds)  # time.sleep is the virtual clock's while the script runs
                return poses, widths

        return Slow

    monkeypatch.setattr(rollout, "load_policy_client", load)


def run(live, rollout, monkeypatch, tmp_path, extra=(), lines=None, seed=0, latency=None, calls=None, inpaint=None):
    import torch

    torch.manual_seed(0)  # the client draws its start noise from torch's generator: the same for every run
    if latency is not None:
        with_latency(monkeypatch, rollout, latency, [] if calls is None else calls, inpaint)
    return live.fake_run(monkeypatch, tmp_path, rollout, dp_args(*extra), lines=lines, seed=seed)


def hand_over_mm(calls) -> dict:
    """At each hand-over (row d): the new chunk against the leftover there, and the step into it from the
    leftover's row d - 1 (what plays), next to the leftover's own step there."""
    jump = [1000 * np.linalg.norm(new[d] - left[d]) for left, new, d in calls if len(left) > d]
    step = [1000 * np.linalg.norm(new[d] - left[d - 1]) for left, new, d in calls if len(left) > d]
    own = [1000 * np.linalg.norm(left[d] - left[d - 1]) for left, new, d in calls if len(left) > d]
    return {"n": len(jump), "jump": float(np.mean(jump)), "step": float(np.mean(step)), "own_step": float(np.mean(own))}


def check_chunks(bridge, log, n_min=5):
    """What every DP run must satisfy: finite chunks that start at the pose now, widths in range, every chunk
    accepted, and every row sent within the bridge's per-step joint limit (times --speed-margin 0.95)."""
    rel = np.asarray(log["chunk_rel_pos"])
    assert rel.shape[0] >= n_min and rel.shape[1] == 31
    assert np.all(np.isfinite(rel)) and np.all(np.isfinite(log["chunk_width_asked"]))
    row0_mm = 1000 * np.linalg.norm(rel[:, 0], axis=-1)
    assert row0_mm.max() < 10.0, row0_mm  # row 0 is "where the gripper is now"
    w = np.asarray(log["chunk_width_asked"])
    assert w.min() > WIDTH_RANGE[0] and w.max() < WIDTH_RANGE[1]
    assert np.all(log["chunk_accepted"])
    limit = np.asarray(bridge.info()["step_limit"]) * 0.95
    for start, rows, res in bridge.submits:
        assert res["accepted"]
        steps = np.abs(np.diff(rows[:, :-1], axis=0))
        assert np.all(steps <= limit[:-1] + 1e-9), steps.max(axis=0)
    return {"chunks": len(rel), "row0_mm_max": float(row0_mm.max()), "seam_rad_max": float(np.nanmax(log["chunk_seam"])),
            "d": np.asarray(log["chunk_d"]).tolist()}


def test_dp_runs_through_the_rollout(live, rollout, monkeypatch, tmp_path, capsys):
    """--deploy-client dp_deploy_client.py, the rollout's own loader and constructor call, synthetic camera."""
    bridge, log = run(live, rollout, monkeypatch, tmp_path)
    s = check_chunks(bridge, log)
    out = capsys.readouterr().out
    assert "first chunk as the policy gave it" in out
    print(s)


def test_dp_with_inference_latency_and_episode_frames(live, rollout, monkeypatch, tmp_path):
    """150 ms of inference on the virtual clock (d = 5 ticks: 3 + 2 of margin), the recorded frames of a held-out
    episode following the arm's progress. The hand-over is continuous: the new chunk's first rows are the old
    chunk's (inpainted), and in joint space the seam stays within a few steps' worth of the joint limit."""
    if not EPISODE_ROOT.is_dir():
        pytest.skip("needs the tape-bowl-v3 dataset")
    bridge, log = run(live, rollout, monkeypatch, tmp_path, ["--camera", "episode", "--episode-root",
                                                              str(EPISODE_ROOT), "--episode", "200"], latency=0.15)
    s = check_chunks(bridge, log)
    assert s["d"][0] == 5
    assert np.isfinite(log["chunk_demo_err_cm"]).sum() >= 3


@pytest.mark.parametrize("batches", [["100000"], ["1", "5", "10"]])
def test_dp_step_mode_plays_what_full_speed_plays(live, rollout, monkeypatch, tmp_path, batches):
    """--step-mode with the DP: the same observation and landing steps, and the same commanded target at every
    policy step, as at full speed (as the robot code's own test asserts for the scripted policy)."""
    b_full, log_full = run(live, rollout, monkeypatch, tmp_path, latency=0.15)
    b_step, log_step = run(live, rollout, monkeypatch, tmp_path, ["--step-mode"], lines=batches * 200,
                           seed=len(batches), latency=0.15)
    check_chunks(b_step, log_step)
    o_full, l_full = live.harness.chunk_steps(log_full)
    o_step, l_step = live.harness.chunk_steps(log_step)
    n = min(len(o_full), len(o_step))
    assert n >= 5
    assert o_step[:n] == o_full[:n] and l_step[:n] == l_full[:n]
    full, step = live.played_by_policy_step(b_full, log_full), live.played_by_policy_step(b_step, log_step)
    common = [t for t in step if t in full and t >= l_full[0] and t <= l_full[n - 1]]
    assert len(common) > 30
    tol = 1e-9 if DEVICE == "cpu" else 1e-4
    assert max(float(np.abs(step[t] - full[t]).max()) for t in common) <= tol


def test_dp_without_rtc(live, rollout, monkeypatch, tmp_path):
    """--no-rtc: the leftover is ignored, chunks are still sane."""
    bridge, log = run(live, rollout, monkeypatch, tmp_path, ["--no-rtc"], latency=0.15)
    check_chunks(bridge, log)


def test_dp_hand_over_closed_loop(live, rollout, monkeypatch, tmp_path):
    """Closed loop on the fake bridge with a held-out episode's frames, 150 ms inference, 12 s: the jump at the
    hand-over with the leftover inpainted (the client's default "soft", and "hard": rows < d only) against --no-rtc
    (the leftover ignored). Soft continues the leftover to within a few mm, like Evo-1's RTC."""
    if not EPISODE_ROOT.is_dir():
        pytest.skip("needs the tape-bowl-v3 dataset")
    cam = ["--camera", "episode", "--episode-root", str(EPISODE_ROOT), "--episode", "200", "--duration", "12"]
    seams = {}
    for name, extra, mode in (("soft", [], None), ("hard", [], "hard"), ("no_rtc", ["--no-rtc"], None)):
        calls = []
        bridge, log = run(live, rollout, monkeypatch, tmp_path, [*cam, *extra], latency=0.15, calls=calls,
                          inpaint=mode)
        check_chunks(bridge, log)
        seams[name] = hand_over_mm(calls)
    print(seams)
    assert min(v["n"] for v in seams.values()) >= 8
    assert seams["soft"]["jump"] < 5.0 and seams["soft"]["step"] < 2 * seams["soft"]["own_step"] + 2.0
    assert seams["soft"]["jump"] < seams["hard"]["jump"] < seams["no_rtc"]["jump"]


def test_the_rollout_change_leaves_32_row_chunks_unchanged(live, rollout, monkeypatch, tmp_path):
    """The one change to iphumi_rollout.py (EpisodeCamera.compare takes chunks of any length) against the script
    it was made from (YAM_ORIGINAL: a checkout of the robot code without that change): a 32-row policy (the scripted one, Evo-1's
    length) on --camera episode sends the same chunks bit for bit and logs the same comparison with the recording."""
    original = Path(os.environ.get("YAM_ORIGINAL", YAM)) / "bridge" / "iphumi_rollout.py"
    if not EPISODE_ROOT.is_dir() or not original.is_file() or original.resolve() == (YAM / "bridge" / "iphumi_rollout.py").resolve():
        pytest.skip("needs the dataset and the original rollout script beside the changed one")
    old = live.load_script(original.read_text(), "ir_original")
    cam = ["--rollout-runs", "", "--camera", "episode", "--episode-root", str(EPISODE_ROOT), "--episode", "200"]
    b_old, log_old = live.fake_run(monkeypatch, tmp_path, old, cam)
    b_new, log_new = live.fake_run(monkeypatch, tmp_path, rollout, cam)
    assert len(b_old.submits) == len(b_new.submits) > 5
    for (s0, r0, a0), (s1, r1, a1) in zip(b_old.submits, b_new.submits):
        assert s0 == s1 and a0 == a1 and np.array_equal(r0, r1)
    assert np.isfinite(log_new["chunk_demo_err_cm"]).sum() >= 3
    assert np.array_equal(log_old["chunk_demo_err_cm"], log_new["chunk_demo_err_cm"], equal_nan=True)


def test_dp_on_the_mujoco_sim_bridge(live, tmp_path):
    """The rollout as its own process with the DP, in real time, against yam_bridge_server.py --sim on a port of
    its own (never the arm): every chunk accepted, never disarmed, and the saved rollout is what the bridge played."""
    import subprocess

    h = live.harness
    sim = h.SimBridge(tmp_path / "bridge.log")
    try:
        out, runs = tmp_path / "dp.npz", tmp_path / "runs"
        cmd = [sys.executable, str(YAM / "bridge" / "iphumi_rollout.py"), *dp_args(), "--rollout-runs", str(runs),
               "--port", str(sim.port), "--telemetry", "", "--record", "", "--keep", "", "--start-q=" + h.START_Q,
               "--duration", "6", "--out", str(out), "--camera", "episode", "--episode-root", str(EPISODE_ROOT),
               "--episode", "200"]
        p = subprocess.run(cmd, cwd=YAM, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        assert "disarm" not in p.stdout.lower() and "no longer taking chunks" not in p.stdout
        log = dict(np.load(out))
        assert np.all(log["chunk_accepted"]) and len(log["chunk_k0"]) >= 5
        rel = np.asarray(log["chunk_rel_pos"])
        assert np.all(np.isfinite(rel)) and 1000 * np.linalg.norm(rel[:, 0], axis=-1).max() < 10.0
        import json

        r = json.loads(next((runs / "rollouts").glob("policy-*.json")).read_text())
        live.check_saved_against_bridge({"rollout": r, "log": log})
        print("\n".join(ln for ln in p.stdout.splitlines() if ln.startswith(("Chunks", "Inference", "Hand-over",
                                                                               "Slowed", "Against", "Bridge"))))
    finally:
        sim.close()
