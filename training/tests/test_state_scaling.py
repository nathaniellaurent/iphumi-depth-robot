"""State scaling by q01 / q99: the mapping and clipping, the config choice, and save + load with the processors."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.processor import NormalizerProcessorStep, TransitionKey, create_transition

from iphumi_vla.steps import STATE_SCALING_KEYS, StateQuantileScaleStep
from lerobot_policy_evo1_depth.configuration_evo1_depth import Evo1DepthConfig
from lerobot_policy_evo1_depth.processor_evo1_depth import (
    make_evo1_depth_pre_post_processors,
    make_evo1_depth_pre_post_processors_from_pretrained,
)

D = 10


@pytest.fixture(scope="module")
def states():
    rng = np.random.default_rng(0)
    s = rng.normal(0, 0.003, (5000, D))
    s[:5, :3] = 0.06  # a few freak frames, as in the recordings
    s[:, 9] = rng.uniform(0, 0.1, 5000)
    q01, q99 = np.quantile(s, [0.01, 0.99], axis=0)
    return s, q01, q99


def test_q01_q99_map_to_pm1_and_beyond_is_clipped(states):
    s, q01, q99 = states
    step = StateQuantileScaleStep.from_stats(q01, q99)
    np.testing.assert_allclose(step.scale(torch.tensor(q01, dtype=torch.float32)), -1, atol=1e-5)
    np.testing.assert_allclose(step.scale(torch.tensor(q99, dtype=torch.float32)), 1, atol=1e-5)
    out = step.scale(torch.tensor(s, dtype=torch.float32))
    assert out.abs().max() <= 1.0
    assert (out[:5, :3] == 1.0).all()  # freak frames clipped
    # works on (B, 1, D) as the dataset gives it, and leaves other keys alone
    obs = {"observation.state": torch.tensor(s[:4, None], dtype=torch.float32), "observation.images.wrist": torch.ones(1)}
    t = step(create_transition(observation=obs))[TransitionKey.OBSERVATION]
    torch.testing.assert_close(t["observation.state"][:, 0], out[:4])
    assert t["observation.images.wrist"] is obs["observation.images.wrist"]


def test_min_range_floor():
    step = StateQuantileScaleStep.from_stats(np.full(D, 0.01), np.full(D, 0.01))  # range 0
    out = step.scale(torch.full((1, D), 0.01 + 2.5e-5))
    torch.testing.assert_close(out, torch.full((1, D), 0.5))  # half-range = min_range / 2 = 5e-5


def make_config(state_scaling: str) -> Evo1DepthConfig:
    return Evo1DepthConfig(
        input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(D,))},
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(10,))},
        device="cpu", max_state_dim=D, max_action_dim=10, chunk_size=32, n_action_steps=16,
        state_scaling=state_scaling,
    )


def dataset_stats(q01, q99):
    ones = np.ones(10)
    return {
        "action": {"min": -ones, "max": ones, "mean": 0 * ones, "std": ones},
        "observation.state": {"min": -0.1 * ones, "max": 0.1 * ones, "mean": 0 * ones, "std": ones,
                              STATE_SCALING_KEYS[0]: q01, STATE_SCALING_KEYS[1]: q99},
    }


def test_config_choice():
    assert make_config("min_max").normalization_mapping["STATE"] == NormalizationMode.MIN_MAX
    assert make_config("q01_q99").normalization_mapping["STATE"] == NormalizationMode.IDENTITY
    assert make_config("q01_q99").normalization_mapping["ACTION"] == NormalizationMode.MIN_MAX
    with pytest.raises(ValueError):
        make_config("quantile")


def test_min_max_pipeline_unchanged(states):
    _, q01, q99 = states
    pre, _ = make_evo1_depth_pre_post_processors(make_config("min_max"), dataset_stats(q01, q99))
    assert not any(isinstance(s, StateQuantileScaleStep) for s in pre.steps)
    norm = next(s for s in pre.steps if isinstance(s, NormalizerProcessorStep))
    assert not set(STATE_SCALING_KEYS) & set(norm.stats["observation.state"])


def test_q01_q99_pipeline_save_load(states, tmp_path):
    s, q01, q99 = states
    cfg = make_config("q01_q99")
    pre, post = make_evo1_depth_pre_post_processors(cfg, dataset_stats(q01, q99))
    names = [type(x).__name__ for x in pre.steps]
    assert names.index("StateQuantileScaleStep") == names.index("AddBatchDimensionProcessorStep") + 1

    batch = {"observation.state": torch.tensor(s[:4], dtype=torch.float32), "task": ["t"] * 4}
    out = pre(batch)["observation.state"]
    expected = StateQuantileScaleStep.from_stats(q01, q99).scale(batch["observation.state"])
    torch.testing.assert_close(out, expected)  # the normalizer leaves the state alone (IDENTITY)

    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    pre2, _ = make_evo1_depth_pre_post_processors_from_pretrained(config=cfg, pretrained_path=str(tmp_path))
    torch.testing.assert_close(pre2(batch)["observation.state"], out)

    # new stats given as overrides (training from a checkpoint) replace the saved ones
    q01b, q99b = 2 * q01, 2 * q99
    over = {"normalizer_processor": {"stats": dataset_stats(q01b, q99b)}}
    pre3, _ = make_evo1_depth_pre_post_processors_from_pretrained(config=cfg, pretrained_path=str(tmp_path),
                                                                  preprocessor_overrides=over)
    torch.testing.assert_close(pre3(batch)["observation.state"],
                               StateQuantileScaleStep.from_stats(q01b, q99b).scale(batch["observation.state"]))
    assert sum(isinstance(x, StateQuantileScaleStep) for x in pre3.steps) == 1

    # loading it with the min / max choice is a mistake, not a silent switch
    with pytest.raises(ValueError, match="scales the state"):
        make_evo1_depth_pre_post_processors_from_pretrained(config=make_config("min_max"), pretrained_path=str(tmp_path))


def test_min_max_checkpoint_continued_with_q01_q99(states, tmp_path):
    _, q01, q99 = states
    pre, post = make_evo1_depth_pre_post_processors(make_config("min_max"), dataset_stats(q01, q99))
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    cfg = make_config("q01_q99")
    with pytest.raises(ValueError, match="needs state scaling stats"):
        make_evo1_depth_pre_post_processors_from_pretrained(config=cfg, pretrained_path=str(tmp_path))
    over = {"normalizer_processor": {"stats": dataset_stats(q01, q99), "norm_map": cfg.normalization_mapping}}
    pre2, _ = make_evo1_depth_pre_post_processors_from_pretrained(config=cfg, pretrained_path=str(tmp_path),
                                                                  preprocessor_overrides=over)
    assert sum(isinstance(x, StateQuantileScaleStep) for x in pre2.steps) == 1
