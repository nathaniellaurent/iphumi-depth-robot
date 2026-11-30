"""pi0_iphumi with depth_mode "pointmap", on real batches of tape-bowl-v3-slow033-every10 and the real pi0 base.

The model tests load lerobot/pi0_base (14 GB) from the local Hugging Face cache and skip when it is not there; they
run on mps when available. The PaliGemma tokenizer is replaced by the stand-in of test_pi0_iphumi.py.
Only one full model is in memory at a time, except in the save / reload test.
"""
from __future__ import annotations

import gc
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lerobot.configs import FeatureType
from lerobot.utils.feature_utils import dataset_to_policy_features
from test_pi0_iphumi import StandInTokenizer

import lerobot_policy_evo1_depth  # noqa: F401  (registers evo1_depth and pi0_iphumi, as the scripts do)
from iphumi_vla.encoders import PointMapPicture
from lerobot_policy_pi0_iphumi.configuration_pi0_iphumi import PI0IphumiConfig
from lerobot_policy_pi0_iphumi.modeling_pi0_iphumi import ENCODER_KEYS, PI0IphumiPolicy, PI0PointMapPytorch
from lerobot_policy_pi0_iphumi.processor_pi0_iphumi import make_pi0_iphumi_pre_post_processors

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "data/lerobot/tape-bowl-v3-slow033-every10"
FRAMES = (500, 60_000, 115_000)  # three episodes (three recordings' intrinsics); the last one is held out
BASE = "lerobot/pi0_base"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

pytestmark = pytest.mark.skipif(not (ROOT / "meta/iphumi.json").is_file(), reason=f"needs the dataset at {ROOT}")


def base_weights_cached() -> bool:
    from transformers.utils import cached_file

    try:
        return cached_file(BASE, "model.safetensors", local_files_only=True) is not None
    except Exception:  # noqa: BLE001
        return False


needs_base = pytest.mark.skipif(not base_weights_cached(), reason=f"needs {BASE} in the Hugging Face cache")


@pytest.fixture(scope="module", autouse=True)
def stand_in_tokenizer():
    import lerobot.processor.tokenizer_processor as tp

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tp, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: StandInTokenizer()))
        yield


def calibration() -> dict:
    """The camera numbers 04_train.sh passes for a depth run (from meta/iphumi.json)."""
    s = json.loads((ROOT / "meta/iphumi.json").read_text())
    fxfycxcy = lambda K: [K[0][0], K[1][1], K[0][2], K[1][2]]
    return dict(
        depth_intrinsics=fxfycxcy(s["K_depth"]),
        tcp_pose_in_arkit_frame=[x for r in s["tcp_pose_in_arkit_frame"] for x in r],
        depth_intrinsics_by_episode=[fxfycxcy(s["K_depth_by_demo"][n]) for n in s["demo_by_episode"]],
    )


def make_config(depth_mode: str) -> PI0IphumiConfig:
    """As lerobot-train builds it from 04_train.sh's flags (bfloat16, gradient checkpointing) and the dataset."""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata("local/tape-bowl-v3-slow033-every10", root=ROOT)
    features = dataset_to_policy_features(meta.features)
    extra = calibration() if depth_mode == "pointmap" else {}
    cfg = PI0IphumiConfig(device=DEVICE, dtype=torch.bfloat16, gradient_checkpointing=True, depth_mode=depth_mode, **extra)
    cfg.output_features = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
    cfg.input_features = {k: f for k, f in features.items() if k not in cfg.output_features}
    cfg.validate_features()
    return cfg


@pytest.fixture(scope="module")
def stats():
    return json.loads((ROOT / "meta/stats.json").read_text())


@pytest.fixture(scope="module")
def raw_batch():
    """Real training samples, as the dataloader gives them (depth in metres, episode_index, the action chunk)."""
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps

    meta = LeRobotDatasetMetadata("local/tape-bowl-v3-slow033-every10", root=ROOT)
    ds = LeRobotDataset("local/tape-bowl-v3-slow033-every10", root=ROOT,
                        delta_timestamps=resolve_delta_timestamps(make_config("none"), meta), depth_output_unit="m")
    items = [ds[i] for i in FRAMES]
    out = {k: torch.stack([it[k] for it in items]) for k in items[0] if isinstance(items[0][k], torch.Tensor)}
    out["task"] = [it["task"] for it in items]
    return out


@pytest.fixture(scope="module")
def batch(raw_batch, stats):
    """The model's input: the whole sample through the pi0_iphumi preprocessor, as lerobot-train does."""
    pre, _ = make_pi0_iphumi_pre_post_processors(make_config("pointmap"), stats)
    return pre({k: (v.clone() if isinstance(v, torch.Tensor) else list(v)) for k, v in raw_batch.items()})


@pytest.fixture(scope="module")
def noise(batch):
    g = torch.Generator().manual_seed(0)
    return torch.randn(len(FRAMES), 32, 32, generator=g)  # (B, chunk_size, max_action_dim)


@pytest.fixture(scope="module")
def flow_time():
    return torch.tensor([0.9, 0.5, 0.2])


def free(*objs):
    del objs
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()


@contextmanager
def fixed_noise_and_time(policy, noise, time):
    """Training's random flow-matching noise and time, fixed (both the depth and the RGB model use the same)."""
    policy.model.sample_noise = lambda shape, device: noise.to(device)
    policy.model.sample_time = lambda bsize, device: time.to(device)
    try:
        yield
    finally:
        del policy.model.sample_noise, policy.model.sample_time


def outputs(policy, batch, noise, time) -> dict:
    """Per-sample training loss (eval and train mode) and the 10-step predicted chunk, all with fixed noise."""
    out = {}
    with torch.no_grad(), fixed_noise_and_time(policy, noise, time):
        for mode in ("eval", "train"):
            policy.train(mode == "train")
            out[f"loss_{mode}"] = policy.forward(batch, reduction="none")[0].float().cpu()
    policy.eval()
    out["actions"] = policy.predict_action_chunk(batch, noise=noise.to(DEVICE)).float().cpu()
    return out


def with_depth(batch, depth):
    return {**batch, "observation.depth.wrist": depth}


def shuffled_depth(batch):
    d = batch["observation.depth.wrist"]
    return with_depth(batch, d[torch.tensor([1, 2, 0])])


@contextmanager
def nonzero_depth_projector(policy, factor=0.3):
    """The zero-started projector set to a fraction of the colour projector, so the depth tokens are not zero."""
    enc = policy.model.pointmap_encoder.projector.linear
    colour = policy.model.paligemma_with_expert.paligemma.model.multi_modal_projector.linear
    with torch.no_grad():
        enc.weight.copy_(colour.weight.float() * factor)
        enc.bias.copy_(colour.bias.float() * factor)
    try:
        yield
    finally:
        with torch.no_grad():
            enc.weight.zero_()
            enc.bias.zero_()


@pytest.fixture(scope="module")
def rgb_reference(batch, noise, flow_time):
    """The RGB pi0_iphumi (depth_mode none) from the pi0 base: its outputs, then the model is freed."""
    if not base_weights_cached():
        pytest.skip(f"needs {BASE} in the Hugging Face cache")
    policy = PI0IphumiPolicy.from_pretrained(BASE, config=make_config("none"))
    assert type(policy.model).__name__ == "PI0Pytorch" and not hasattr(policy.model, "pointmap_encoder")
    out = outputs(policy, batch, noise, flow_time)
    free(policy)
    return out


@pytest.fixture(scope="module")
def depth_policy(rgb_reference):  # after the RGB model is freed
    return PI0IphumiPolicy.from_pretrained(BASE, config=make_config("pointmap"))


# ---------------------------------------------------------------------------------------------- no model needed


def test_config_and_batch_carry_depth_in_metres(batch, raw_batch):
    with pytest.raises(ValueError):
        PI0IphumiConfig(device="cpu", depth_mode="depth_tokens")
    assert PI0IphumiConfig(device="cpu").depth_mode == "none"
    cfg = make_config("pointmap")
    assert list(cfg.image_features) == ["observation.images.wrist"]  # depth is not a camera image
    assert len(cfg.depth_intrinsics_by_episode) == json.loads((ROOT / "meta/info.json").read_text())["total_episodes"]
    # the preprocessor passes the depth through untouched, in metres, and keeps episode_index for the intrinsics
    d = batch["observation.depth.wrist"]
    assert d.shape == (len(FRAMES), 1, 192, 256) and d.dtype == torch.float32
    assert torch.equal(d.cpu(), raw_batch["observation.depth.wrist"])
    assert 0.05 - 1e-4 <= float(d.min()) and float(d.max()) <= 3.0 + 1e-4 and 0.1 < float(d.median()) < 2.0
    assert torch.equal(batch["episode_index"].cpu(), raw_batch["episode_index"])


def test_pointmap_lines_up_with_the_colour_tokens(tmp_path):
    """A near block in the depth lands in the same 16x16 token cells as the same block in the colour image; pixels
    without valid depth and the letterbox bands hold the learned no-depth value."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("deploy", REPO / "scripts/06_deploy_client.py")
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    cfg = make_config("pointmap")
    pic = PointMapPicture()
    pic._init_pointmap(cfg.depth_intrinsics, cfg.tcp_pose_in_arkit_frame, cfg.image_resolution[0], cfg.pointmap_scale)
    with torch.no_grad():
        pic.mask_token.copy_(torch.tensor([7.0, 8.0, 9.0]))

    # depth frame 192 x 256 (the RGB frame's 4:3 view): background 1.0 m, a block at 0.3 m, rows 32-63, cols 96-127
    def pointmap(depth):
        return pic.pointmap_image(depth, (depth > cfg.depth_min + 1e-3) & (depth < cfg.depth_max - 1e-3))[0]

    background = torch.full((1, 1, 192, 256), 1.0)
    background[..., 150, 10] = cfg.depth_min  # clamped values: no depth
    background[..., 152, 12] = cfg.depth_max
    depth = background.clone()
    depth[..., 32:64, 96:128] = 0.3
    pm = pointmap(depth)  # (3, 224, 224)
    assert pm.shape == (3, 224, 224)
    mask = torch.tensor([7.0, 8.0, 9.0]).view(3, 1, 1)
    # letterbox: 256 x 256 canvas with 32 rows top and bottom, nearest-resized to 224 -> picture rows 28-195
    assert (pm[:, :28] == mask).all() and (pm[:, 196:] == mask).all()
    assert not (pm[:, 28:196] == mask).all(0).all(-1).any()  # every picture row has depth
    is_mask = (pm == mask).all(0)
    assert int(is_mask[28:196].sum()) == 2  # the two clamped pixels, each kept once by the 7-of-8 nearest resize
    depth_cells = (pm - pointmap(background)).abs().amax(0).view(16, 14, 16, 14).amax((1, 3)) > 0.1

    # the same block in a 480 x 640 colour frame, letterboxed to 448 as the dataset frames, then pi0's 224 resize
    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[80:160, 240:320] = 255
    img = deploy.letterbox(rgb, 448)[None]
    fake = SimpleNamespace(config=cfg, parameters=lambda: iter([torch.zeros(1)]))
    colour = PI0IphumiPolicy._preprocess_images(fake, {"observation.images.wrist": img})[0][0][0][0]
    colour = colour.reshape(16, 14, 16, 14).mean((1, 3)) > 0  # cells more than half covered (image in [-1, 1])

    expected = torch.zeros(16, 16, dtype=torch.bool)
    expected[4:6, 6:8] = True
    assert torch.equal(depth_cells, expected)
    assert torch.equal(colour, expected)


def test_real_frame_bands_match(raw_batch):
    """On a real frame: the colour image's black letterbox bands are exactly the point map's no-depth bands."""
    cfg = make_config("pointmap")
    fake = SimpleNamespace(config=cfg, parameters=lambda: iter([torch.zeros(1)]))
    images, _ = PI0IphumiPolicy._preprocess_images(fake, {"observation.images.wrist": raw_batch["observation.images.wrist"]})
    rows_black = images[0].amax((1, 3)) < -0.8  # (B, 224) rows that are black (bar video compression) everywhere
    assert rows_black[:, :28].all() and rows_black[:, 196:].all() and not rows_black[:, 28:196].any()

    pic = PointMapPicture()
    pic._init_pointmap(cfg.depth_intrinsics, cfg.tcp_pose_in_arkit_frame, cfg.image_resolution[0], cfg.pointmap_scale)
    with torch.no_grad():
        pic.mask_token.copy_(torch.tensor([7.0, 8.0, 9.0]))
    d = raw_batch["observation.depth.wrist"]
    pm = pic.pointmap_image(d, (d > cfg.depth_min + 1e-3) & (d < cfg.depth_max - 1e-3))
    rows_mask = (pm == torch.tensor([7.0, 8.0, 9.0]).view(1, 3, 1, 1)).all(1).all(-1)  # (B, 224)
    assert rows_mask[:, :28].all() and rows_mask[:, 196:].all() and not rows_mask[:, 28:196].any()


# ---------------------------------------------------------------------------------------- the pi0 base (14 GB)


@needs_base
def test_step0_equals_rgb_pi0_bit_for_bit(rgb_reference, depth_policy, batch, noise, flow_time):
    """With the projector at zero, the depth model's losses and actions are the RGB model's, whatever the depth."""
    assert isinstance(depth_policy.model, PI0PointMapPytorch)
    for b in (batch, shuffled_depth(batch)):
        out = outputs(depth_policy, b, noise, flow_time)
        for k, v in rgb_reference.items():
            assert torch.equal(out[k], v), k
    assert rgb_reference["loss_eval"].abs().sum() > 0 and rgb_reference["actions"].abs().sum() > 0


@needs_base
def test_copy_is_the_loaded_siglip_and_projector(depth_policy):
    """The trap: pi0 builds random weights, then loads the base. The copy must be of the loaded weights."""
    from safetensors import safe_open
    from transformers.utils import cached_file

    enc = depth_policy.model.pointmap_encoder
    pg = depth_policy.model.paligemma_with_expert.paligemma.model
    tower, ours = pg.vision_tower.state_dict(), enc.vision_tower.state_dict()
    assert list(tower) == list(ours) and len(ours) > 400
    for k, v in ours.items():
        assert v.dtype == torch.float32 and torch.equal(v, tower[k]), k
    assert not enc.projector.linear.weight.any() and not enc.projector.linear.bias.any()
    assert pg.multi_modal_projector.linear.weight.abs().sum() > 0
    assert not enc.mask_token.any()
    assert all(p.requires_grad and p.dtype == torch.float32 for p in enc.parameters())
    # and those are the base's weights straight from its file, not pi0's random start
    with safe_open(cached_file(BASE, "model.safetensors", local_files_only=True), "pt") as f:
        for name in ("embeddings.patch_embedding.weight", "encoder.layers.26.mlp.fc2.weight", "post_layernorm.bias"):
            saved = f.get_tensor(f"paligemma_with_expert.paligemma.model.vision_tower.vision_model.{name}")
            assert torch.equal(ours[name].cpu(), saved.float()), name
    # the camera numbers come from the config: per episode as a buffer (not saved), the median one saved
    assert torch.equal(depth_policy.intrinsics_by_episode.cpu(),
                       torch.tensor(depth_policy.config.depth_intrinsics_by_episode, dtype=torch.float32))
    assert torch.equal(enc.intrinsics.cpu(), torch.tensor(depth_policy.config.depth_intrinsics))


@needs_base
def test_loading_is_strict_except_for_a_missing_encoder(depth_policy):
    sd = depth_policy.state_dict()
    enc_keys = [k for k in sd if k.startswith(ENCODER_KEYS)]
    assert len(enc_keys) > 400 and "model.pointmap_encoder.mask_token" in enc_keys
    for bad in ({k: v for k, v in sd.items() if k != "model.action_out_proj.bias"},  # a pi0 weight missing
                {k: v for k, v in sd.items() if k != "model.pointmap_encoder.mask_token"},  # part of the encoder
                {**sd, "model.something_else": sd["model.action_out_proj.bias"]}):  # an unexpected weight
        with pytest.raises(RuntimeError):
            depth_policy.load_state_dict(bad)
    # all of the encoder missing (the pi0 base, an RGB checkpoint): allowed, and the encoder starts again
    result = depth_policy.load_state_dict({k: v for k, v in sd.items() if not k.startswith(ENCODER_KEYS)})
    assert not result.missing_keys and not result.unexpected_keys
    depth_policy.__dict__.pop("_load_problems", None)


@needs_base
def test_depth_reaches_the_actions_and_is_learned(depth_policy, batch, noise, flow_time):
    """At step 0 only the zeroed projector gets a gradient; after two optimizer steps on the encoder (the rest of the
    model frozen to fit in memory), changing or shuffling the depth changes the actions."""
    policy = depth_policy
    enc = policy.model.pointmap_encoder
    one = {k: (v[:1] if isinstance(v, (torch.Tensor, list)) else v) for k, v in batch.items()}
    others = [p for n, p in policy.named_parameters() if not n.startswith("model.pointmap_encoder.")]
    for p in others:
        p.requires_grad_(False)
    opt = torch.optim.AdamW(enc.parameters(), lr=2.5e-5)
    try:
        policy.train()
        with fixed_noise_and_time(policy, noise[:1], flow_time[:1]):
            for step in range(2):
                opt.zero_grad(set_to_none=False)
                loss, _ = policy.forward(one)
                loss.backward()
                if step == 0:
                    assert enc.projector.linear.weight.grad.abs().sum() > 0
                    assert not any(p.grad.any() for p in enc.vision_tower.parameters())  # zero projector: no signal
                    assert not enc.mask_token.grad.any()
                else:
                    assert sum(int(p.grad.any()) for p in enc.vision_tower.parameters()) > 400
                    assert enc.mask_token.grad.abs().sum() > 0  # the letterbox bands use it
                opt.step()
        assert enc.projector.linear.weight.abs().sum() > 0
        policy.eval()
        a = policy.predict_action_chunk(batch, noise=noise.to(DEVICE))
        b = policy.predict_action_chunk(shuffled_depth(batch), noise=noise.to(DEVICE))
        c = policy.predict_action_chunk(with_depth(batch, batch["observation.depth.wrist"] * 0.8 + 0.05),
                                        noise=noise.to(DEVICE))
        assert not torch.equal(a, b) and not torch.equal(a, c)
        for p in others:
            p.requires_grad_(True)
        # a larger depth projector: the same change moves the actions clearly
        with nonzero_depth_projector(policy):
            a = policy.predict_action_chunk(batch, noise=noise.to(DEVICE))
            b = policy.predict_action_chunk(shuffled_depth(batch), noise=noise.to(DEVICE))
        print(f"\nactions moved by shuffling the depth: {float((a - b).abs().mean()):.4f} (mean |change|, model space)")
        assert float((a - b).abs().mean()) > 0.01
    finally:
        for p in others:
            p.requires_grad_(True)
        enc.start_from(policy.model.paligemma_with_expert.paligemma.model)
        enc.zero_grad(set_to_none=True)
        del opt
        policy.eval()
        free()


@needs_base
def test_training_and_cached_inference_agree(depth_policy, batch, noise):
    """The velocity at t = 1 from the training path (one pass over prefix + suffix) equals the first denoising step
    of the cached-prefix inference, with the depth on; the depth's own effect is far larger than the gap."""
    policy = depth_policy
    seen = []
    hook = policy.model.action_out_proj.register_forward_hook(lambda m, i, o: seen.append(o.detach().float().cpu()))
    steps = policy.config.num_inference_steps
    try:
        with nonzero_depth_projector(policy):
            def train_v(b):
                policy.train()
                with torch.no_grad(), fixed_noise_and_time(policy, noise, torch.ones(len(FRAMES))):
                    policy.forward(b)
                policy.eval()
                return seen.pop()

            def infer_v(b):
                policy.config.num_inference_steps = 1
                policy.predict_action_chunk(b, noise=noise.to(DEVICE))
                return seen.pop()

            vt, vi, vs = train_v(batch), infer_v(batch), infer_v(shuffled_depth(batch))
    finally:
        hook.remove()
        policy.config.num_inference_steps = steps
        policy.eval()
    gap = float((vt - vi).abs().max())
    effect = float((vi - vs).abs().max())
    print(f"\ntraining vs cached inference: max |diff| {gap:.4f}; shuffling the depth: {effect:.4f}; "
          f"max |v| {float(vi.abs().max()):.2f}")
    assert gap < 0.03 * float(vi.abs().max())
    assert effect > 10 * gap


@needs_base
def test_save_and_reload_strict_and_identical(depth_policy, batch, noise, flow_time, tmp_path):
    policy = depth_policy
    with nonzero_depth_projector(policy):
        with torch.no_grad():
            policy.model.pointmap_encoder.mask_token.copy_(torch.tensor([0.1, -0.2, 0.3]))
        before = outputs(policy, batch, noise, flow_time)
        policy.save_pretrained(tmp_path)
        sd = {k: v.cpu() for k, v in policy.state_dict().items() if k.startswith(ENCODER_KEYS)}
    with torch.no_grad():
        policy.model.pointmap_encoder.mask_token.zero_()
    from safetensors import safe_open

    with safe_open(tmp_path / "model.safetensors", "pt") as f:
        assert {k for k in f.keys() if k.startswith(ENCODER_KEYS)}  # noqa: SIM118  (safe_open is not a dict) == set(sd)
    saved_cfg = json.loads((tmp_path / "config.json").read_text())
    assert saved_cfg["depth_mode"] == "pointmap" and saved_cfg["type"] == "pi0_iphumi"

    reloaded = PI0IphumiPolicy.from_pretrained(str(tmp_path))  # config from the checkpoint
    try:
        assert "_load_problems" not in reloaded.__dict__
        assert isinstance(reloaded.model, PI0PointMapPytorch)
        got = {k: v.cpu() for k, v in reloaded.state_dict().items() if k.startswith(ENCODER_KEYS)}
        assert all(torch.equal(got[k], v) for k, v in sd.items())
        reloaded.config.device = DEVICE
        after = outputs(reloaded, batch, noise, flow_time)
        for k, v in before.items():
            assert torch.equal(after[k], v), k
    finally:
        free(reloaded)


@needs_base
def test_no_depth_in_the_batch_is_an_error(depth_policy, batch):
    no_depth = {k: v for k, v in batch.items() if k != "observation.depth.wrist"}
    with pytest.raises(ValueError, match="observation.depth.wrist"):
        depth_policy.predict_action_chunk(no_depth)
    assert depth_policy.model.depth_input is None
