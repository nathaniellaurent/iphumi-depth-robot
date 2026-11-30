"""Per-row action scaling: scale -> unscale round trip, the row-0 / floor / rotation rules, and save + load."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.processor import NormalizerProcessorStep, TransitionKey, create_transition

from iphumi_vla.geometry import pose10, relative_chunk
from iphumi_vla.steps import (
    PER_ROW_KEYS,
    PerRowActionScaleStep,
    PerRowActionUnscaleStep,
    per_row_center_half_range,
)
from lerobot_policy_evo1_depth.configuration_evo1_depth import Evo1DepthConfig
from lerobot_policy_evo1_depth.processor_evo1_depth import (
    make_evo1_depth_pre_post_processors,
    make_evo1_depth_pre_post_processors_from_pretrained,
)

H = 32


def random_absolute_chunks(n: int, seed: int = 0) -> np.ndarray:
    """(n, H, 10) absolute pose10 chunks: a random walk in position and rotation, width in [0, 0.1]."""
    rng = np.random.default_rng(seed)
    pos = np.cumsum(rng.normal(0, 0.01, (n, H, 3)), axis=1)
    angles = np.cumsum(rng.normal(0, 0.02, (n, H, 3)), axis=1)
    R = np.empty((n, H, 3, 3))
    for i in range(n):
        for k in range(H):
            a, b, c = angles[i, k]
            Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
            Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
            R[i, k] = Rz @ Ry @ Rx
    T = np.zeros((n, H, 4, 4))
    T[..., :3, :3], T[..., :3, 3], T[..., 3, 3] = R, pos, 1.0
    width = rng.uniform(0, 0.1, (n, H))
    return pose10(T, width)


@pytest.fixture(scope="module")
def chunks():
    absolute = random_absolute_chunks(200)
    rel = relative_chunk(absolute)
    q01, q99 = np.quantile(rel.astype(np.float64), [0.01, 0.99], axis=0)
    return absolute, rel, q01, q99


def test_round_trip_full_and_leftovers(chunks):
    _, rel, q01, q99 = chunks
    scale, unscale = PerRowActionScaleStep.from_stats(q01, q99), PerRowActionUnscaleStep.from_stats(q01, q99)
    x = torch.from_numpy(rel[:16])  # (16, 32, 10)
    for L in (H, 1, 7, 20):
        part = x[:, :L]
        scaled = scale(create_transition(action=part))[TransitionKey.ACTION]
        back = unscale(create_transition(action=scaled))[TransitionKey.ACTION]
        assert scaled.shape == part.shape
        torch.testing.assert_close(back, part, atol=1e-6, rtol=1e-5)
        # a leftover's row i uses row i's stats: same numbers as the first L rows of a full chunk
        torch.testing.assert_close(scaled, scale.scale(x)[:, :L])


def test_rules_row0_floor_rotation(chunks):
    _, _, q01, q99 = chunks
    centre, half = per_row_center_half_range(q01, q99, 0.002, 0.001)
    np.testing.assert_array_equal(centre[0], centre[1])  # row 0 takes row 1's stats
    np.testing.assert_array_equal(half[0], half[1])
    assert np.all(centre[:, 3:9] == 0) and np.all(half[:, 3:9] == 1)  # rotation not scaled
    # q01 -> -1, q99 -> +1 where no floor applies
    k = 5
    np.testing.assert_allclose((q01[k, :3] - centre[k, :3]) / half[k, :3], -1)
    np.testing.assert_allclose((q99[k, :3] - centre[k, :3]) / half[k, :3], 1)
    # floors: a tiny range is widened around its middle
    tiny01, tiny99 = q01.copy(), q99.copy()
    tiny01[3, [0, 9]], tiny99[3, [0, 9]] = 0.0100, 0.0101
    c, h = per_row_center_half_range(tiny01, tiny99, 0.002, 0.001)
    np.testing.assert_allclose(h[3, [0, 9]], [0.001, 0.0005])
    np.testing.assert_allclose(c[3, [0, 9]], 0.01005)


def test_no_clipping_and_single_step_rejected(chunks):
    _, _, q01, q99 = chunks
    scale = PerRowActionScaleStep.from_stats(q01, q99)
    big = torch.full((1, H, 10), 10.0)
    assert scale.scale(big)[..., :3].abs().max() > 1.5  # values beyond q01 / q99 are not clipped
    with pytest.raises(ValueError, match="whole chunks"):
        scale.scale(torch.zeros(1, 10))
    with pytest.raises(ValueError):
        scale.scale(torch.zeros(1, H + 1, 10))


def make_config(action_scaling: str) -> Evo1DepthConfig:
    return Evo1DepthConfig(
        input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(10,))},
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(10,))},
        device="cpu", max_state_dim=10, max_action_dim=10, chunk_size=H, n_action_steps=16,
        action_scaling=action_scaling,
    )


def dataset_stats(rel, q01, q99):
    flat = rel.reshape(-1, 10).astype(np.float64)
    pooled = {"min": flat.min(0), "max": flat.max(0), "mean": flat.mean(0), "std": flat.std(0)}
    return {
        "action": {**pooled, "per_row_q01": q01, "per_row_q99": q99},
        "observation.state": {"min": -np.ones(10), "max": np.ones(10), "mean": np.zeros(10), "std": np.ones(10)},
    }


def test_config_choice():
    assert make_config("pooled_minmax").normalization_mapping["ACTION"] == NormalizationMode.MIN_MAX
    assert make_config("per_row_q01_q99").normalization_mapping["ACTION"] == NormalizationMode.IDENTITY
    with pytest.raises(ValueError):
        make_config("per_row")


def test_pooled_pipeline_unchanged(chunks):
    """Default: no per-row step, and the normalizer holds only the pooled stats it held before."""
    _, rel, q01, q99 = chunks
    pre, post = make_evo1_depth_pre_post_processors(make_config("pooled_minmax"), dataset_stats(rel, q01, q99))
    assert not any(isinstance(s, (PerRowActionScaleStep, PerRowActionUnscaleStep)) for s in pre.steps + post.steps)
    norm = next(s for s in pre.steps if isinstance(s, NormalizerProcessorStep))
    assert not set(PER_ROW_KEYS) & set(norm.stats["action"])


def test_per_row_pipeline_save_load(chunks, tmp_path):
    absolute, rel, q01, q99 = chunks
    cfg = make_config("per_row_q01_q99")
    pre, post = make_evo1_depth_pre_post_processors(cfg, dataset_stats(rel, q01, q99))
    names = [type(s).__name__ for s in pre.steps]
    assert names.index("PerRowActionScaleStep") == names.index("SE3RelativeActionStep") + 1

    batch = {"observation.state": torch.zeros(4, 10), "action": torch.from_numpy(absolute[:4]), "task": ["t"] * 4}
    scaled = pre(batch)["action"]
    expected = PerRowActionScaleStep.from_stats(q01, q99).scale(torch.from_numpy(rel[:4]))
    torch.testing.assert_close(scaled, expected)  # the normalizer leaves actions alone (IDENTITY)
    torch.testing.assert_close(post(scaled), torch.from_numpy(rel[:4]), atol=1e-6, rtol=1e-5)

    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    pre2, post2 = make_evo1_depth_pre_post_processors_from_pretrained(config=cfg, pretrained_path=str(tmp_path))
    torch.testing.assert_close(pre2(batch)["action"], scaled)
    torch.testing.assert_close(post2(scaled), post(scaled))
    assert any(isinstance(s, PerRowActionScaleStep) for s in pre2.steps)

    # loading it with the pooled choice is a mistake, not a silent switch
    with pytest.raises(ValueError, match="scales actions per row"):
        make_evo1_depth_pre_post_processors_from_pretrained(config=make_config("pooled_minmax"),
                                                            pretrained_path=str(tmp_path))
