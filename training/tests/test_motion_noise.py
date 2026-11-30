"""Motion noise on the state (iphumi_vla.steps.MotionNoiseStep): training batches only, the noise itself, its place in
both plugins' preprocessors, checkpoints, and the deploy client on old checkpoints."""
from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor import TransitionKey, create_transition
from scipy import stats as scipy_stats
from scipy.spatial.transform import Rotation

import lerobot_policy_evo1_depth  # noqa: F401  (registers evo1_depth and pi0_iphumi, as the scripts do)
from iphumi_vla.geometry import pose9_to_mat
from iphumi_vla.steps import (
    IDENTITY_MOTION,
    PER_ROW_KEYS,
    STATE_SCALING_KEYS,
    MotionNoiseStep,
    StateQuantileScaleStep,
    put_motion_noise,
)
from lerobot_policy_evo1_depth.configuration_evo1_depth import Evo1DepthConfig
from lerobot_policy_evo1_depth.processor_evo1_depth import (
    make_evo1_depth_pre_post_processors,
    make_evo1_depth_pre_post_processors_from_pretrained,
)
from lerobot_policy_pi0_iphumi.configuration_pi0_iphumi import PI0IphumiConfig
from lerobot_policy_pi0_iphumi.processor_pi0_iphumi import make_pi0_iphumi_pre_post_processors

REPO = Path(__file__).resolve().parents[1]
OLD_CHECKPOINTS = [
    REPO / "outputs/ckpt_rowema_none_030000/pretrained_model",
    REPO / "outputs/ckpt_every10_pointmap_030000/pretrained_model",
]


def random_states(n: int, max_angle: float, seed: int = 0) -> torch.Tensor:
    """(n, 10) states: random one-step motions (rotations up to max_angle rad) and widths."""
    rng = np.random.default_rng(seed)
    R = Rotation.from_rotvec(rng.normal(size=(n, 3)) * max_angle / 3).as_matrix()
    pos = rng.normal(0, 0.003, (n, 3))
    width = rng.uniform(0, 0.08, (n, 1))
    return torch.tensor(np.concatenate([pos, R[:, 0], R[:, 1], width], axis=1), dtype=torch.float32)


def training_transition(state: torch.Tensor):
    return create_transition(observation={"observation.state": state}, action=torch.zeros(len(state), 32, 10))


# ---------------------------------------------------------------- the step on its own


def test_only_training_batches_are_changed():
    step = MotionNoiseStep(p_zero=0.5)
    state = random_states(64, 0.05)
    t = training_transition(state)
    out = step(t)[TransitionKey.OBSERVATION]["observation.state"]
    assert not torch.equal(out, state)
    # no action (deployment, 05 / 06 / 09): the very same transition comes back
    inference = create_transition(observation={"observation.state": state})
    assert step(inference) is inference
    # lerobot-train's held-out loss runs under no_grad: unchanged too
    with torch.no_grad():
        assert step(t) is t
    assert step.counts["batches"] == 1


def test_zeroed_samples_are_exactly_zero_motion_and_width_is_kept():
    state = random_states(500, 0.3)
    out, zeroed, _ = MotionNoiseStep(p_zero=1.0).apply(state)
    assert zeroed.all()
    expected = torch.tensor(IDENTITY_MOTION, dtype=torch.float32).expand(500, 9)
    assert torch.equal(out[:, :9], expected)
    assert torch.equal(out[:, 9], state[:, 9])
    # the zero motion is what the converter writes for a hand at rest (first frame of every episode)
    np.testing.assert_array_equal(pose9_to_mat(np.array(IDENTITY_MOTION)), np.eye(4))


@pytest.mark.parametrize("max_angle", [0.02, 1.0])  # recorded one-step motions are small; 1 rad tests the math
def test_scaled_samples_keep_a_valid_rotation_scaled_by_the_factor(max_angle):
    state = random_states(2000, max_angle, seed=1)
    out, zeroed, factor = MotionNoiseStep(p_zero=0.0).apply(state)
    assert not zeroed.any()
    x, y, f = state.double().numpy(), out.double().numpy(), factor.numpy()
    np.testing.assert_allclose(y[:, :3], x[:, :3] * f[:, None], rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(y[:, 9], x[:, 9])
    R = pose9_to_mat(y[:, :9])[:, :3, :3]
    # the two stored rows are already orthonormal (not repaired by the Gram-Schmidt in pose9_to_mat)
    np.testing.assert_allclose(np.linalg.norm(y[:, 3:6], axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(y[:, 6:9], axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(np.sum(y[:, 3:6] * y[:, 6:9], axis=1), 0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(R), 1, atol=1e-5)
    rv_in = Rotation.from_matrix(pose9_to_mat(x[:, :9])[:, :3, :3]).as_rotvec()
    rv_out = Rotation.from_matrix(R).as_rotvec()
    np.testing.assert_allclose(rv_out, rv_in * f[:, None], atol=2e-6)  # same axis, f times the angle


def test_distribution_of_zeroing_and_factors_matches_the_settings():
    torch.manual_seed(0)
    step = MotionNoiseStep(p_zero=0.3, scale_min=0.3, scale_max=1.5)
    n = 200_000
    out, zeroed, factor = step.apply(random_states(n, 0.02))
    assert abs(zeroed.float().mean().item() - 0.3) < 0.005  # binomial sd 0.001
    f = factor[~zeroed].numpy()
    assert f.min() >= 0.3 and f.max() <= 1.5
    lo, hi = np.log(0.3), np.log(1.5)
    ks = scipy_stats.kstest(np.log(f), "uniform", args=(lo, hi - lo))
    assert ks.pvalue > 0.01, ks  # log-uniform
    assert abs(np.median(f) - np.sqrt(0.3 * 1.5)) < 0.01
    # other settings
    _, z2, f2 = MotionNoiseStep(p_zero=0.0, scale_min=0.5, scale_max=0.5).apply(random_states(1000, 0.02))
    assert not z2.any() and np.allclose(f2.numpy(), 0.5)


def test_noise_follows_torch_seed():
    state = random_states(256, 0.05)
    step = MotionNoiseStep()
    torch.manual_seed(7)
    a = step.apply(state)[0]
    torch.manual_seed(7)
    b = step.apply(state)[0]
    c = step.apply(state)[0]
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        MotionNoiseStep(p_zero=1.5)
    with pytest.raises(ValueError):
        MotionNoiseStep(scale_min=0.0)
    with pytest.raises(ValueError):
        MotionNoiseStep(scale_min=2.0, scale_max=1.0)


# ---------------------------------------------------------------- in the plugins' preprocessors


def stats_with_everything():
    rng = np.random.default_rng(0)
    ones = np.ones(10)
    q01 = rng.uniform(-0.01, -0.005, 10)
    per_row = (np.tile(np.linspace(0, -0.05, 32)[:, None], (1, 10)), np.tile(np.linspace(0, 0.05, 32)[:, None], (1, 10)))
    return {
        "action": {"min": -ones, "max": ones, "mean": 0 * ones, "std": ones,
                   PER_ROW_KEYS[0]: per_row[0], PER_ROW_KEYS[1]: per_row[1]},
        "observation.state": {"min": -0.1 * ones, "max": 0.1 * ones, "mean": 0 * ones, "std": ones,
                              STATE_SCALING_KEYS[0]: q01, STATE_SCALING_KEYS[1]: -q01},
    }


def evo1_config(**kw) -> Evo1DepthConfig:
    return Evo1DepthConfig(
        input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(10,))},
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(10,))},
        device="cpu", max_state_dim=10, max_action_dim=10, chunk_size=32, n_action_steps=16,
        action_scaling="per_row_q01_q99", state_scaling="q01_q99", **kw,
    )


def names(pipeline):
    return [type(s).__name__ for s in pipeline.steps]


def evo1_batch(n=8, with_action=True):
    b = {"observation.state": random_states(n, 0.05), "task": ["t"] * n}
    if with_action:
        a = random_states(n * 32, 0.05).reshape(n, 32, 10)
        a[..., :9] = torch.tensor(IDENTITY_MOTION)  # absolute poses: any valid pose will do
        b["action"] = a
    return b


def test_off_by_default_and_the_pipeline_is_unchanged():
    cfg = evo1_config()
    assert cfg.motion_noise is False
    stats = stats_with_everything()
    pre, post = make_evo1_depth_pre_post_processors(cfg, stats)
    raw_pre, raw_post = make_evo1_depth_pre_post_processors.__wrapped__(cfg, stats)  # without the decorator
    assert names(pre) == names(raw_pre) and names(post) == names(raw_post)
    assert "MotionNoiseStep" not in names(pre)
    torch.manual_seed(0)
    a = pre(evo1_batch())
    torch.manual_seed(0)
    b = raw_pre(evo1_batch())
    for k in ("observation.state", "action"):
        assert torch.equal(a[k], b[k])


def test_evo1_noise_sits_before_the_state_scaling_and_fires_in_training():
    cfg = evo1_config(motion_noise=True, motion_noise_p_zero=1.0)
    pre, _ = make_evo1_depth_pre_post_processors(cfg, stats_with_everything())
    n = names(pre)
    assert n.index("MotionNoiseStep") == n.index("AddBatchDimensionProcessorStep") + 1
    assert n.index("MotionNoiseStep") + 1 == n.index("StateQuantileScaleStep")
    noise = next(s for s in pre.steps if isinstance(s, MotionNoiseStep))
    assert (noise.p_zero, noise.scale_min, noise.scale_max) == (1.0, 0.3, 1.5)
    state_step = next(s for s in pre.steps if isinstance(s, StateQuantileScaleStep))
    batch = evo1_batch()
    out = pre(batch)["observation.state"]
    zero = torch.tensor([*IDENTITY_MOTION, 0.0]).expand(8, 10).clone()
    zero[:, 9] = batch["observation.state"][:, 9]
    torch.testing.assert_close(out, state_step.scale(zero), rtol=0, atol=0)  # zero motion, then scaled


def save(pre, post, folder: Path) -> Path:
    pre.save_pretrained(folder)
    post.save_pretrained(folder)
    return folder


def test_checkpoints_and_inference(tmp_path):
    """A checkpoint of a run with noise: loaded as 05 / 06 / 09 load it, observations pass unchanged."""
    stats = stats_with_everything()
    cfg = evo1_config(motion_noise=True)
    ckpt = save(*make_evo1_depth_pre_post_processors(cfg, stats), tmp_path / "noise")
    pre, _ = make_pre_post_processors(cfg, pretrained_path=str(ckpt),
                                      preprocessor_overrides={"device_processor": {"device": "cpu"}})
    without = make_pre_post_processors(cfg, pretrained_path=str(ckpt))[0]
    without.steps = [s for s in without.steps if not isinstance(s, MotionNoiseStep)]
    for seed in range(3):
        torch.manual_seed(seed)
        a = pre(evo1_batch(with_action=False))
        torch.manual_seed(seed)
        b = without(evo1_batch(with_action=False))
        assert torch.equal(a["observation.state"], b["observation.state"])
    # a run without noise saves no noise step, and loading never adds one when the config is off
    ckpt_off = save(*make_evo1_depth_pre_post_processors(evo1_config(), stats), tmp_path / "off")
    assert "iphumi_motion_noise" not in (ckpt_off / "policy_preprocessor.json").read_text()
    pre_off, _ = make_pre_post_processors(evo1_config(), pretrained_path=str(ckpt))
    assert "MotionNoiseStep" not in names(pre_off)


def test_stage2_and_resume_keep_the_noise(tmp_path):
    stats = stats_with_everything()
    stage1 = save(*make_evo1_depth_pre_post_processors(evo1_config(motion_noise=True), stats), tmp_path / "s1")
    cfg = evo1_config(motion_noise=True, motion_noise_p_zero=0.2)
    # stage 2 (lerobot-train from a checkpoint, new stats) and --resume (no stats), as lerobot-train passes them
    for over in ({"normalizer_processor": {"stats": stats, "norm_map": cfg.normalization_mapping}},
                 {"normalizer_processor": {"norm_map": cfg.normalization_mapping}}):
        pre, _ = make_evo1_depth_pre_post_processors_from_pretrained(config=cfg, pretrained_path=str(stage1),
                                                                     preprocessor_overrides=over)
        n = names(pre)
        assert n.count("MotionNoiseStep") == 1
        assert n.index("MotionNoiseStep") + 1 == n.index("StateQuantileScaleStep")
        assert next(s for s in pre.steps if isinstance(s, MotionNoiseStep)).p_zero == 0.2  # the config's settings


@pytest.fixture
def stand_in_tokenizer(monkeypatch):
    import lerobot.processor.tokenizer_processor as tp

    from test_pi0_iphumi import StandInTokenizer

    monkeypatch.setattr(tp, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: StandInTokenizer()))


def pi0_config(**kw) -> PI0IphumiConfig:
    cfg = PI0IphumiConfig(device="cpu", **kw)
    cfg.input_features = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(10,)),
                          "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 448, 448))}
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(10,))}
    return cfg


def test_pi0_noise_sits_before_the_state_scaling(stand_in_tokenizer, tmp_path):
    stats = stats_with_everything()
    pre_off, post_off = make_pi0_iphumi_pre_post_processors(pi0_config(), stats)
    assert "MotionNoiseStep" not in names(pre_off)
    raw = make_pi0_iphumi_pre_post_processors.__wrapped__(pi0_config(), stats)[0]
    assert names(raw) == names(pre_off)
    cfg = pi0_config(motion_noise=True)
    pre, post = make_pi0_iphumi_pre_post_processors(cfg, stats)
    n = names(pre)
    assert n == [*names(pre_off)[:2], "MotionNoiseStep", *names(pre_off)[2:]]
    assert n.index("MotionNoiseStep") + 1 == n.index("StateQuantileScaleStep")
    ckpt = save(pre, post, tmp_path / "pi0")
    for over in (None, {"normalizer_processor": {"stats": stats}}):  # inference / training from the checkpoint
        pre2, _ = make_pre_post_processors(cfg, pretrained_path=str(ckpt), dataset_stats=over and stats,
                                           preprocessor_overrides=over)
        assert names(pre2) == n


# ---------------------------------------------------------------- old checkpoints through the deploy client


@pytest.fixture(scope="module")
def deploy():
    spec = importlib.util.spec_from_file_location("deploy06", REPO / "scripts/06_deploy_client.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("ckpt", OLD_CHECKPOINTS, ids=lambda p: p.parent.name)
def test_old_checkpoints_through_the_deploy_client(ckpt, deploy):
    """No noise step in an old checkpoint's processors, and forcing one in changes no prediction (with a leftover
    plan and the RTC guidance)."""
    if not ckpt.is_dir():
        pytest.skip(f"{ckpt} not on this machine")
    client = deploy.PolicyClient(str(ckpt), "put the tape in the bowl", device="cpu", denoise_steps=3)
    assert "MotionNoiseStep" not in names(client.pre)
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    T_now = np.eye(4)
    T_prev = np.eye(4)
    T_prev[:3, 3] = [0.002, -0.001, 0.003]
    left = np.repeat(np.eye(4)[None], 20, axis=0)
    left[:, 2, 3] = np.linspace(0, 0.03, 20)
    kw = {}
    if client.depth_mode != "none":
        kw = {"depth": rng.uniform(0.2, 0.6, client.depth_hw).astype(np.float32),
              "depth_intrinsics": np.array([210.0, 210.0, 127.5, 95.5], dtype=np.float32)}

    def run():
        torch.manual_seed(0)
        return client.infer(rgb, T_now, T_prev, 0.05, left, np.full(20, 0.05), 3, **kw)

    before = run()
    on = SimpleNamespace(motion_noise=True, motion_noise_p_zero=1.0, motion_noise_scale_min=0.3,
                         motion_noise_scale_max=1.5)
    put_motion_noise(client.pre, on)
    assert "MotionNoiseStep" in names(client.pre)
    after = run()
    assert np.array_equal(before[0], after[0]) and np.array_equal(before[1], after[1])


# ---------------------------------------------------------------- the training commands


@pytest.fixture
def fake_lerobot_train(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "lerobot-train").write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    (bin_dir / "lerobot-train").chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}


@pytest.mark.parametrize("policy", ["evo1_depth", "pi0_iphumi"])
def test_04_train_adds_exactly_one_flag(policy, fake_lerobot_train):
    def args(**env):
        out = subprocess.run(["bash", "scripts/04_train.sh", "local/x", "data/lerobot/x"], cwd=REPO, check=True,
                             env={**fake_lerobot_train, "POLICY": policy, **env}, capture_output=True, text=True)
        return out.stdout.splitlines()

    off, on = args(), args(MOTION_NOISE="true")
    assert not any("motion_noise" in a for a in off)
    assert [a for a in on if a not in off] == ["--policy.motion_noise=true"]
    assert [a for a in on if a != "--policy.motion_noise=true"] == off
