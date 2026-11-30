"""pi0_iphumi processors on real batches of tape-bowl-v3-slow033-every10.

PaliGemma's tokenizer is gated on Hugging Face. These tests replace it with a small stand-in (fixed word ids), so
they check our steps and their order, not the tokens; test_real_tokenizer runs only when the real one is reachable.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lerobot.configs import FeatureType, NormalizationMode
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi0.processor_pi0 import make_pi0_pre_post_processors
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    NormalizerProcessorStep,
    RelativeActionsProcessorStep,
    TokenizerProcessorStep,
)
from lerobot.utils.feature_utils import dataset_to_policy_features

import lerobot_policy_evo1_depth  # noqa: F401  (registers evo1_depth and pi0_iphumi, as the scripts do)
from iphumi_vla.geometry import pose9_to_mat
from iphumi_vla.steps import (
    PerRowActionScaleStep,
    PerRowActionUnscaleStep,
    SE3RelativeActionStep,
    StateQuantileScaleStep,
)
from lerobot_policy_pi0_iphumi.configuration_pi0_iphumi import PI0IphumiConfig
from lerobot_policy_pi0_iphumi.modeling_pi0_iphumi import PI0IphumiPolicy
from lerobot_policy_pi0_iphumi.processor_pi0_iphumi import make_pi0_iphumi_pre_post_processors

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "data/lerobot/tape-bowl-v3-slow033-every10"
FRAMES = (0, 500, 20_000, 60_000, 100_500, 115_000)  # dataset rows: training episodes and one held-out (the last 44)
IDENTITY9 = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float64)

pytestmark = pytest.mark.skipif(not (ROOT / "meta/stats.json").is_file(), reason=f"needs the dataset at {ROOT}")


class StandInTokenizer:
    """Words -> fixed ids, padded on the right to max_length. Only for the plumbing checks below."""

    def __call__(self, text, max_length, truncation, padding, padding_side, return_tensors):
        texts = [text] if isinstance(text, str) else list(text)
        ids = torch.zeros(len(texts), max_length, dtype=torch.long)
        mask = torch.zeros(len(texts), max_length, dtype=torch.long)
        for i, t in enumerate(texts):
            words = [2] + [3 + sum(map(ord, w)) % 1000 for w in t.split()]
            ids[i, : len(words)], mask[i, : len(words)] = torch.tensor(words[:max_length]), 1
        return {"input_ids": ids, "attention_mask": mask}

    def save_pretrained(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / "stand_in_tokenizer.json").write_text("{}")


@pytest.fixture(scope="module", autouse=True)
def stand_in_tokenizer():
    import lerobot.processor.tokenizer_processor as tp

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tp, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: StandInTokenizer()))
        yield


@pytest.fixture(scope="module")
def stats():
    return json.loads((ROOT / "meta/stats.json").read_text())


@pytest.fixture(scope="module")
def config():
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata("local/tape-bowl-v3-slow033-every10", root=ROOT)
    features = dataset_to_policy_features(meta.features)
    cfg = PI0IphumiConfig(device="cpu")
    cfg.output_features = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
    cfg.input_features = {k: f for k, f in features.items() if k not in cfg.output_features}
    cfg.validate_features()
    return cfg


@pytest.fixture(scope="module")
def batch(config):
    """Real frames with the training chunk: action (B, 32, 10) absolute, state (B, 10), wrist image, depth, task."""
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps

    meta = LeRobotDatasetMetadata("local/tape-bowl-v3-slow033-every10", root=ROOT)
    ds = LeRobotDataset("local/tape-bowl-v3-slow033-every10", root=ROOT,
                        delta_timestamps=resolve_delta_timestamps(config, meta), depth_output_unit="m")
    items = [ds[i] for i in FRAMES]
    out = {k: torch.stack([it[k] for it in items]) for k in items[0] if isinstance(items[0][k], torch.Tensor)}
    out["task"] = [it["task"] for it in items]
    return out


@pytest.fixture(scope="module")
def processors(config, stats):
    return make_pi0_iphumi_pre_post_processors(config, stats)


def model_input(pre, batch):
    obs = {k: v.clone() for k, v in batch.items() if k.startswith("observation.") or k == "action"}
    return pre({**obs, "task": list(batch["task"])})


def test_pipeline_order_and_no_elementwise_relative_step(processors):
    pre, post = processors
    names = [type(s).__name__ for s in pre.steps]
    assert names == ["RenameObservationsProcessorStep", "AddBatchDimensionProcessorStep", "StateQuantileScaleStep",
                     "SE3RelativeActionStep", "PerRowActionScaleStep", "Pi0NewLineProcessor", "TokenizerProcessorStep",
                     "DeviceProcessorStep", "NormalizerProcessorStep"]
    assert [type(s).__name__ for s in post.steps] == ["UnnormalizerProcessorStep", "PerRowActionUnscaleStep",
                                                      "DeviceProcessorStep"]
    every = [*pre.steps, *post.steps]
    assert not any(isinstance(s, (RelativeActionsProcessorStep, AbsoluteActionsProcessorStep)) for s in every)
    norm = next(s for s in pre.steps if isinstance(s, NormalizerProcessorStep))
    assert norm.norm_map[FeatureType.STATE] == NormalizationMode.IDENTITY
    assert norm.norm_map[FeatureType.ACTION] == NormalizationMode.IDENTITY
    tok = next(s for s in pre.steps if isinstance(s, TokenizerProcessorStep))
    assert tok.tokenizer_name == "google/paligemma-3b-pt-224" and tok.max_length == 48


def test_config_rules():
    cfg = PI0IphumiConfig(device="cpu")
    assert (cfg.chunk_size, cfg.n_action_steps, cfg.max_state_dim, cfg.max_action_dim) == (32, 16, 32, 32)
    cfg.num_inference_timesteps = 7  # the name 05 / 06 / 09 set
    assert cfg.num_inference_steps == 7 and cfg.num_inference_timesteps == 7
    with pytest.raises(ValueError):
        PI0IphumiConfig(device="cpu", use_relative_actions=True)
    with pytest.raises(ValueError):
        PI0IphumiConfig(device="cpu", normalization_mapping={"VISUAL": NormalizationMode.IDENTITY,
                                                             "STATE": NormalizationMode.MEAN_STD,
                                                             "ACTION": NormalizationMode.IDENTITY})


def test_scaling_values_are_the_stats_json_ones(processors, stats, batch):
    pre, post = processors
    state_step = next(s for s in pre.steps if isinstance(s, StateQuantileScaleStep))
    scale = next(s for s in pre.steps if isinstance(s, PerRowActionScaleStep))
    unscale = next(s for s in post.steps if isinstance(s, PerRowActionUnscaleStep))
    np.testing.assert_array_equal(state_step.q01.numpy(), np.float32(stats["observation.state"]["scaling_q01"]))
    np.testing.assert_array_equal(state_step.q99.numpy(), np.float32(stats["observation.state"]["scaling_q99"]))
    for step in (scale, unscale):
        np.testing.assert_array_equal(step.q01.numpy(), np.float32(stats["action"]["per_row_q01"]))
        np.testing.assert_array_equal(step.q99.numpy(), np.float32(stats["action"]["per_row_q99"]))
    assert scale.q01.shape == (32, 10)

    q01 = np.float32(stats["observation.state"]["scaling_q01"])  # float32, as the step computes
    q99 = np.float32(stats["observation.state"]["scaling_q99"])
    half = np.maximum(q99 - q01, np.float32(1e-4)) / 2
    expected = np.clip((batch["observation.state"].numpy() - (q01 + q99) / 2) / half, -1, 1)
    got = model_input(pre, batch)["observation.state"].numpy()
    np.testing.assert_allclose(got, expected, atol=1e-6)


def test_relative_chunk_starts_at_identity_and_returns_to_recorded_poses(processors, batch):
    pre, post = processors
    assert not batch["action_is_pad"].any()
    rel = post(model_input(pre, batch)["action"]).double().numpy()  # the postprocessor's output: metres, relative
    assert rel.shape == (len(FRAMES), 32, 10)
    np.testing.assert_allclose(rel[:, 0, :9], np.broadcast_to(IDENTITY9, rel[:, 0, :9].shape), atol=1e-6)

    recorded = batch["action"].double().numpy()
    T = pose9_to_mat(recorded[..., :9])
    back = T[:, :1] @ pose9_to_mat(rel[..., :9])  # what the deploy client does: T_k = T_now A_k
    assert np.abs(back[..., :3, 3] - T[..., :3, 3]).max() < 1e-5  # metres
    assert np.abs(back[..., :3, :3] - T[..., :3, :3]).max() < 1e-5
    np.testing.assert_allclose(rel[..., 9], recorded[..., 9], atol=1e-6)  # width stays absolute


def test_images_go_to_224_as_pi0_expects(processors, batch, config):
    import importlib.util

    pre, _ = processors
    model_in = model_input(pre, batch)
    img = model_in["observation.images.wrist"]
    assert img.shape == (len(FRAMES), 3, 448, 448) and 0 <= img.min() and img.max() <= 1
    assert list(config.image_features) == ["observation.images.wrist"]  # the depth video is not an image for pi0
    fake = SimpleNamespace(config=config, parameters=lambda: iter([torch.zeros(1)]))
    images, masks = PI0IphumiPolicy._preprocess_images(fake, model_in)
    assert len(images) == 1 and images[0].shape == (len(FRAMES), 3, 224, 224)
    assert -1 <= images[0].min() and images[0].max() <= 1 and masks[0].all()

    # the deploy client letterboxes straight to 224 (cv2 area average); pi0 halves the 448 frame bilinearly
    spec = importlib.util.spec_from_file_location("deploy", REPO / "scripts/06_deploy_client.py")
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    rgb = (batch["observation.images.wrist"][0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    client = deploy.letterbox(rgb, 224) * 2 - 1
    assert (client - images[0][0]).abs().max() < 1.01 * 2 / 255  # at most the client's uint8 rounding


def test_state_and_action_padded_to_32(processors, batch, config):
    pre, _ = processors
    model_in = model_input(pre, batch)
    fake = SimpleNamespace(config=config)
    state = PI0IphumiPolicy.prepare_state(fake, model_in)
    action = PI0IphumiPolicy.prepare_action(fake, model_in)
    assert state.shape == (len(FRAMES), 32) and action.shape == (len(FRAMES), 32, 32)
    assert torch.equal(state[:, :10], model_in["observation.state"]) and not state[:, 10:].any()
    assert torch.equal(action[..., :10], model_in["action"]) and not action[..., 10:].any()
    assert config.output_features["action"].shape == (10,)  # the model crops its output back to 10


def test_save_and_reload_round_trip(processors, batch, config, tmp_path):
    pre, post = processors
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    pre2, post2 = make_pre_post_processors(config, pretrained_path=str(tmp_path))
    assert [type(s) for s in pre2.steps] == [type(s) for s in pre.steps]
    assert [type(s) for s in post2.steps] == [type(s) for s in post.steps]
    a, b = model_input(pre, batch), model_input(pre2, batch)
    for k in ("observation.state", "action", "observation.images.wrist", "observation.language.tokens"):
        assert torch.equal(a[k], b[k]), k
    assert torch.equal(post(a["action"]), post2(b["action"]))


def test_from_the_pi0_base_builds_ours_from_the_dataset(config, stats, batch, tmp_path):
    """lerobot-train with pretrained_path = the pi0 base loads processors from there: plain pi0's must not come back."""
    plain_pre, plain_post = make_pi0_pre_post_processors(PI0IphumiConfig(device="cpu"), None)
    plain_pre.save_pretrained(tmp_path)
    plain_post.save_pretrained(tmp_path)
    overrides = {"normalizer_processor": {"stats": stats}}
    pre, _ = make_pre_post_processors(config, pretrained_path=str(tmp_path), dataset_stats=stats,
                                      preprocessor_overrides=overrides,
                                      postprocessor_overrides={"unnormalizer_processor": {"stats": stats}})
    assert any(isinstance(s, SE3RelativeActionStep) for s in pre.steps)
    assert not any(isinstance(s, RelativeActionsProcessorStep) for s in pre.steps)
    ref_pre, _ = make_pi0_iphumi_pre_post_processors(config, stats)
    assert torch.equal(model_input(pre, batch)["action"], model_input(ref_pre, batch)["action"])


def test_real_tokenizer():
    """Runs only with access to google/paligemma-3b-pt-224 (gated)."""
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"PaliGemma tokenizer not reachable ({type(e).__name__})")
    if isinstance(tok, StandInTokenizer):
        pytest.skip("stand-in active")
    out = tok(["put the tape in the bowl\n"], max_length=48, padding="max_length", padding_side="right",
              truncation=True, return_tensors="pt")
    assert out["input_ids"].shape == (1, 48) and 5 < int(out["attention_mask"].sum()) < 48
