"""scripts/dp_deploy_client.py against the training data path, the evaluation path and the replayed rollouts.

    PYTHONPATH=$PWD/src python -m pytest tests/test_dp_deploy_client.py -q

On the CPU (deterministic). Needs the dp_run1 checkpoint (or DP_CHECKPOINT) and the tape-bowl-v3 dataset; the replay
test also the rollout inputs and DP plans written by the main repo's scripts/10_rollout_close_height.py.
The full held-out numbers come from scripts/dp_deploy_check.py.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
CKPT = Path(os.environ.get("DP_CHECKPOINT", REPO / "outputs/dp_run1/060000/pretrained_model"))
ROOT = REPO / "data" / "lerobot" / "tape-bowl-v3"
REPLAY = REPO.parent / "training" / "outputs" / "eval" / "rollout_close_height"
IMAGE_KEY = "observation.images.wrist"
TASK = "put the tape in the bowl"

if not CKPT.is_dir() or not ROOT.is_dir():
    pytest.skip("needs the DP checkpoint and the tape-bowl-v3 dataset", allow_module_level=True)

from dp_deploy_check import Frames, client_obs, loader_obs, predict, start_noise  # noqa: E402
from dp_deploy_client import DpPolicyClient, PolicyClient  # noqa: E402
from dp_train_full import open_dataset  # noqa: E402

from iphumi_vla.geometry import pose9_to_mat, pose10, relative  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return DpPolicyClient(str(CKPT), TASK, "cpu")


@pytest.fixture(scope="module")
def frames():
    return Frames(ROOT)


@pytest.fixture(scope="module")
def batch(client):
    """Held-out episode 200: its first three frames (the loader pads t-1 at frame 0) and two mid-episode ones."""
    ds = open_dataset(str(ROOT), client.cfg, [200])
    return torch.utils.data.default_collate([ds[i] for i in (0, 1, 2, 57, 140)])


def test_interface(client):
    assert PolicyClient is DpPolicyClient
    assert client.horizon == 31 and abs(client.dt - 0.05) < 1e-12 and client.depth_mode == "none"
    assert client.delay_steps(0.149) == 3 and client.delay_steps(0.15) == 3 and client.delay_steps(0.151) == 4
    assert client.policy.config.n_action_steps == 31 and client.cfg.num_inference_steps == 16
    assert DpPolicyClient(str(CKPT), TASK, "cpu", denoise_steps=10).policy.diffusion.num_inference_steps == 10


def test_refuses_another_policy_type(tmp_path):
    """A checkpoint of another policy (here lerobot's plain diffusion config) is refused before any weights load."""
    (tmp_path / "config.json").write_text('{"type": "diffusion"}')
    with pytest.raises(ValueError, match="dp_iphumi"):
        DpPolicyClient(str(tmp_path), TASK, "cpu")


def test_observation_with_the_true_previous_frame_is_the_loaders(client, frames, batch):
    mine, ref = client_obs(client, batch, frames, "true"), loader_obs(batch, TASK)
    assert torch.equal(mine[IMAGE_KEY], ref[IMAGE_KEY])  # bit for bit
    assert (mine["observation.state"] - ref["observation.state"]).abs().max() < 1e-6
    assert mine["task"] == ref["task"]


def test_observation_with_the_frame_copied_is_the_loaders_padding(client, frames, batch):
    """With nothing about t-1, the observation at t-1 is t's: what the loader gives at an episode's first frame,
    and what it would give anywhere with t's image and state in place of t-1's."""
    mine, ref = client_obs(client, batch, frames, "dup"), loader_obs(batch, TASK)
    assert bool(batch[f"{IMAGE_KEY}_is_pad"][0, 0]) and not batch[f"{IMAGE_KEY}_is_pad"][1:, 0].any()
    assert torch.equal(mine[IMAGE_KEY][0], ref[IMAGE_KEY][0])
    assert (mine["observation.state"][0] - ref["observation.state"][0]).abs().max() < 1e-6
    for k in (IMAGE_KEY, "observation.state"):
        padded = torch.stack([ref[k][:, 1], ref[k][:, 1]], dim=1)
        assert (mine[k] - padded).abs().max() < 1e-6


def test_sampling_is_lerobots(client, batch):
    """With no leftover the client's DDIM loop is lerobot's predict_action_chunk, for the same start noise."""
    pre = client.pre(loader_obs(batch, TASK))
    noise = start_noise(0, batch["index"].numpy(), (32, 10))
    with torch.no_grad():
        theirs = client.policy.predict_action_chunk(pre, noise=noise)
    assert torch.equal(client.sample(pre, noise), theirs)


def test_infer_is_the_evaluation_pipeline(client, frames, batch):
    """infer() on the recorded frames (true previous frame) gives the absolute poses of dp_eval_open_loop.py's
    prediction, rebuilt as T_t A_k, for the same noise."""
    noise = start_noise(0, batch["index"].numpy(), (32, 10))
    ref = predict(client, loader_obs(batch, TASK), noise)  # the evaluation's path: (B, 31, 10) relative to t
    for b, g in enumerate(batch["index"].numpy()):
        img = batch[IMAGE_KEY][b].permute(0, 2, 3, 1).numpy()
        g1, g2 = frames.back(g, 1), frames.back(g, 2)
        P, W = client.infer(img[1], frames.T[g], frames.T[g1], frames.action[g, 9], rgb_prev=img[0],
                            T_prev2=frames.T[g2], width_prev=frames.action[g1, 9], noise=noise[b : b + 1])
        want = frames.T[g] @ pose9_to_mat(ref[b, :, :9])
        assert P.shape == (31, 4, 4) and W.shape == (31,)
        assert np.abs(P - want).max() < 1e-5 and np.abs(W - ref[b, :, 9]).max() < 1e-6


def test_seeded_client_repeats(client):
    rgb = np.full((1440, 1920, 3), 96, np.uint8)
    T = np.eye(4)
    a = DpPolicyClient(str(CKPT), TASK, "cpu", seed=3)
    b = DpPolicyClient(str(CKPT), TASK, "cpu", seed=3)
    for _ in range(2):
        assert np.array_equal(a.infer(rgb, T, T, 0.05)[0], b.infer(rgb, T, T, 0.05)[0])


def test_inpainting_keeps_the_leftover_and_continues_it(client, frames, batch):
    """The rows for ticks t0 .. t0 + d - 1 come back as the leftover's; with the model's own chunk for the same
    noise as the leftover, the rest barely moves (it already continues it); rtc off or d = 0 ignore it."""
    b, g = 3, int(batch["index"][3])
    img = batch[IMAGE_KEY][b].permute(0, 2, 3, 1).numpy()[1]
    T_now, T_prev, w = frames.T[g], frames.T[frames.back(g, 1)], frames.action[g, 9]
    noise = start_noise(0, [g], (32, 10))
    P, W = client.infer(img, T_now, T_prev, w, noise=noise)
    for d in (2, 5):
        Pi, Wi = client.infer(img, T_now, T_prev, w, P, W, d, noise=noise)
        assert np.abs(Pi[:d] - P[:d]).max() < 1e-5 and np.abs(Wi[:d] - W[:d]).max() < 1e-6
        assert 1000 * np.linalg.norm(Pi[d:16, :3, 3] - P[d:16, :3, 3], axis=-1).max() < 3.0
    # a leftover 2 cm to the side of the model's own plan: the inpainted rows follow it, the rest is pulled along
    side = P.copy()
    side[:, :3, 3] += T_now[:3, :3] @ np.array([0.02, 0.0, 0.0])
    Ps, _ = client.infer(img, T_now, T_prev, w, side, W, 5, noise=noise)
    assert np.abs(Ps[:5] - side[:5]).max() < 1e-5
    off = lambda Q: float(np.linalg.norm(Q[5, :3, 3] - side[5, :3, 3]))  # noqa: E731
    assert off(Ps) < off(P)
    assert np.array_equal(client.infer(img, T_now, T_prev, w, side, W, 0, noise=noise)[0], P)
    no_rtc = DpPolicyClient(str(CKPT), TASK, "cpu", rtc=False)
    assert np.array_equal(no_rtc.infer(img, T_now, T_prev, w, side, W, 5, noise=noise)[0], P)


def test_inpainting_known_rows_in_model_space(client):
    """The leftover goes into model space the way training actions do: back through the postprocessor unchanged."""
    rel = torch.from_numpy(pose10(np.tile(np.eye(4), (6, 1, 1)), np.full(6, 0.05)).astype(np.float32))[None]
    rel[..., :3] = torch.linspace(0, 0.03, 6)[None, :, None]
    assert (client.post(client.to_model_space(rel)) - rel).abs().max() < 1e-6


@pytest.mark.parametrize("stamp", ["170659", "171123"])
def test_replay_matches_the_replays_dp_plans(client, stamp):
    """Real rollout observations (logged joints, the chunk's JPEG and the run's video): the client's plans for the
    replay's "dp_dup" (t's image twice, the true state at t-1) and "dp_mp4" (t-1's image from the video)
    inputs, seed 0, against its saved plans (made on mps, so float noise only)."""
    f_in, worst = REPLAY / f"inputs_{stamp}.npz", {}
    if not f_in.is_file():
        pytest.skip("no replay inputs")
    f = np.load(f_in)
    for prev in ("dup", "mp4"):
        saved = np.load(REPLAY / f"pred_dp_{prev}_off_{stamp}.npz")
        assert str(saved["checkpoint"]) == "outputs/dp_run1/060000/pretrained_model" and int(saved["seeds"][0]) == 0
        noise = torch.randn((1, 32, 10), generator=torch.Generator().manual_seed(0))
        errs = []
        for c in range(0, len(f["k0"]), 4):
            P, W = client.infer(f["img"][c], f["T_now"][c], f["T_prev"][c], float(f["width_now"][c]),
                                rgb_prev=f["img"][c] if prev == "dup" else f["img_mp4_prev"][c],
                                T_prev2=f["T_prev2"][c], width_prev=float(f["width_prev"][c]), noise=noise)
            rel = relative(f["T_now"][c], P)
            errs.append(1000 * np.abs(rel[:, :3, 3] - saved["rel_pos"][0, c]).max())
            assert np.abs(W - saved["width"][0, c]).max() < 1e-3
        worst[prev] = max(errs)
    print(stamp, "largest position difference, mm:", worst)
    assert max(worst.values()) < 0.5


def test_soft_weights_are_lerobots_rtc_schedule(client):
    """The soft region's weights are lerobot RTC's default (linear) prefix weights, as Evo-1's client uses them."""
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.policies.rtc.modeling_rtc import RTCProcessor

    rtc = RTCProcessor(RTCConfig(execution_horizon=16))
    P = np.tile(np.eye(4), (31, 1, 1))
    for d in (1, 3, 5, 15):
        _, w = client.leftover_rows(np.eye(4), P, np.full(31, 0.05), d)
        want = rtc.get_prefix_weights(d, 16, 31)[:16]
        assert len(w) == 16 and torch.allclose(w.float(), want.float(), atol=1e-6)
    hard = DpPolicyClient(str(CKPT), TASK, "cpu", inpaint="hard")
    _, w = hard.leftover_rows(np.eye(4), P, np.full(31, 0.05), 4)
    assert w.tolist() == [1.0] * 4
    with pytest.raises(ValueError):
        DpPolicyClient(str(CKPT), TASK, "cpu", inpaint="blend")


def test_soft_inpainting_hands_over_without_a_jump(client, frames, batch):
    """A leftover 2 cm to the side of the model's own plan: with "soft" the new chunk takes over at row d within a
    fraction of that, with "hard" (rows < d only) it jumps most of the way back to its own plan."""
    b, g = 3, int(batch["index"][3])
    img = batch[IMAGE_KEY][b].permute(0, 2, 3, 1).numpy()[1]
    T_now, T_prev, w = frames.T[g], frames.T[frames.back(g, 1)], frames.action[g, 9]
    noise = start_noise(0, [g], (32, 10))
    P, W = client.infer(img, T_now, T_prev, w, noise=noise)
    side = P.copy()
    side[:, :3, 3] += T_now[:3, :3] @ np.array([0.02, 0.0, 0.0])
    hard = DpPolicyClient(str(CKPT), TASK, "cpu", inpaint="hard")
    jump = {}
    for name, c in (("soft", client), ("hard", hard)):
        Q, _ = c.infer(img, T_now, T_prev, w, side, W, 4, noise=noise)
        jump[name] = 1000 * float(np.linalg.norm(Q[4, :3, 3] - side[4, :3, 3]))
        assert np.abs(Q[:4] - side[:4]).max() < 1e-5
    assert jump["soft"] < 3.0 and jump["hard"] > 10.0, jump
