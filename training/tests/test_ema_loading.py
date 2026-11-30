"""Which weights Evo1DepthPolicy.from_pretrained loads: averaged (pretrained_model_ema) or live (pretrained_model)."""

from pathlib import Path

import pytest
from lerobot.policies.evo1.modeling_evo1 import Evo1Policy

from lerobot_policy_evo1_depth.modeling_evo1_depth import Evo1DepthPolicy, averaged_weights_dir

REPO = Path(__file__).resolve().parents[1]
OLD_CHECKPOINTS = [
    REPO / "outputs/ckpt_v3_none_030000/pretrained_model",
    REPO / "outputs/ckpt_v3_pointmap_015000/pretrained_model",
]


def make_checkpoint(root: Path, with_ema: bool) -> Path:
    live = root / "checkpoints/000010/pretrained_model"
    live.mkdir(parents=True)
    (live / "model.safetensors").touch()
    if with_ema:
        (live.parent / "pretrained_model_ema").mkdir()
        (live.parent / "pretrained_model_ema/model.safetensors").touch()
    return live


@pytest.fixture
def loaded_from(monkeypatch):
    """Replace Evo-1's loader with one that records the folder it was asked to load."""
    seen = []

    def fake(cls, pretrained_name_or_path, **kwargs):
        seen.append(Path(pretrained_name_or_path))

    monkeypatch.setattr(Evo1Policy, "from_pretrained", classmethod(fake))
    return seen


def test_ema_sibling_is_chosen(tmp_path):
    live = make_checkpoint(tmp_path, with_ema=True)
    assert Path(averaged_weights_dir(live)) == live.parent / "pretrained_model_ema"
    assert Path(averaged_weights_dir(str(live) + "/")) == live.parent / "pretrained_model_ema"


def test_without_ema_path_is_unchanged(tmp_path):
    live = make_checkpoint(tmp_path, with_ema=False)
    assert averaged_weights_dir(live) == live
    assert averaged_weights_dir("some-org/some-hub-repo") == "some-org/some-hub-repo"
    ema = make_checkpoint(tmp_path / "b", with_ema=True).parent / "pretrained_model_ema"
    assert averaged_weights_dir(ema) == ema  # asking for the averaged folder directly


def test_eval_and_rollout_load_the_average(tmp_path, loaded_from):
    live = make_checkpoint(tmp_path, with_ema=True)
    Evo1DepthPolicy.from_pretrained(str(live), config=None)  # how 05 and 06 call it
    assert loaded_from == [live.parent / "pretrained_model_ema"]


def test_training_keeps_the_live_weights(tmp_path, loaded_from):
    live = make_checkpoint(tmp_path, with_ema=True)
    # lerobot-train's make_policy (stage 2 start, resume) always passes dataset_meta
    Evo1DepthPolicy.from_pretrained(pretrained_name_or_path=live, config=None, dataset_meta=object())
    assert loaded_from == [live]


@pytest.mark.parametrize("ckpt", OLD_CHECKPOINTS, ids=lambda p: p.parent.name)
def test_old_checkpoints_load_as_before(ckpt, loaded_from):
    if not ckpt.is_dir():
        pytest.skip(f"{ckpt} not on this machine")
    Evo1DepthPolicy.from_pretrained(str(ckpt), config=None)
    assert loaded_from == [ckpt]
