"""pi0's own processors with LeRobot's element-wise relative / absolute action steps taken out and ours put in.

Preprocessor:  rename -> add batch dim -> [state q01/q99 scale -> SE(3) relative chunk -> per-row action scale]
               -> newline -> PaliGemma tokenizer -> device -> normalizer (identity for state and action)
Postprocessor: unnormalizer (identity) -> [per-row action unscale] -> cpu
The model itself pads state and action to 32 dims and resizes images to 224 x 224 (padding to keep the aspect).
"""
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from lerobot.policies.pi0.processor_pi0 import make_pi0_pre_post_processors
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    AddBatchDimensionProcessorStep,
    RelativeActionsProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.processor.factory import load_pretrained_policy_processors

from iphumi_vla.steps import (
    PER_ROW_KEYS,
    STATE_SCALING_KEYS,
    PerRowActionScaleStep,
    PerRowActionUnscaleStep,
    SE3RelativeActionStep,
    StateQuantileScaleStep,
    with_motion_noise,
)

OUR_STEPS = (StateQuantileScaleStep, SE3RelativeActionStep, PerRowActionScaleStep, PerRowActionUnscaleStep)


def split_scaling_stats(stats):
    """Dataset stats -> (stats without our scaling keys, per-row action (q01, q99), state (q01, q99)).

    LeRobot's normalizer gets the stats without them. Either pair is None when the stats do not have it.
    """
    found = {}
    for feature, keys in (("action", PER_ROW_KEYS), ("observation.state", STATE_SCALING_KEYS)):
        if stats and feature in stats and all(k in stats[feature] for k in keys):
            rest = dict(stats[feature])
            found[feature] = tuple(rest.pop(k) for k in keys)
            stats = {**stats, feature: rest}
    return stats, found.get("action"), found.get("observation.state")


def _scaling_steps(per_row, state_q):
    if per_row is None or state_q is None:
        raise ValueError("pi0_iphumi needs per-row action and state scaling stats in meta/stats.json: run 03_compute_stats.py")
    return (StateQuantileScaleStep.from_stats(*state_q), PerRowActionScaleStep.from_stats(*per_row),
            PerRowActionUnscaleStep.from_stats(*per_row))


def _put_our_steps(pre, post, state_step, scale, unscale):
    """Insert (or replace) our steps: right after the batch dimension is added, and right after the unnormalizer."""
    pre.steps = [s for s in pre.steps if not isinstance(s, (*OUR_STEPS, RelativeActionsProcessorStep))]
    post.steps = [s for s in post.steps if not isinstance(s, (*OUR_STEPS, AbsoluteActionsProcessorStep))]
    i = next(i for i, s in enumerate(pre.steps) if isinstance(s, AddBatchDimensionProcessorStep)) + 1
    pre.steps = [*pre.steps[:i], state_step, SE3RelativeActionStep(), scale, *pre.steps[i:]]
    j = next(j for j, s in enumerate(post.steps) if isinstance(s, UnnormalizerProcessorStep)) + 1
    post.steps = [*post.steps[:j], unscale, *post.steps[j:]]
    return pre, post


@with_motion_noise  # training-only motion noise, before the state scaling (when the config turns it on)
def make_pi0_iphumi_pre_post_processors(config, dataset_stats=None):
    stats, per_row, state_q = split_scaling_stats(dataset_stats)
    pre, post = make_pi0_pre_post_processors(config, stats)
    return _put_our_steps(pre, post, *_scaling_steps(per_row, state_q))


def _saved_step_names(pretrained_path, filename, revision):
    path = Path(pretrained_path) / filename
    if not path.is_file():
        path = Path(hf_hub_download(str(pretrained_path), filename, revision=revision))
    return {s.get("registry_name") for s in json.loads(path.read_text())["steps"]}


@with_motion_noise
def make_pi0_iphumi_pre_post_processors_from_pretrained(
    config, pretrained_path, *, revision=None, dataset_stats=None, dataset_meta=None,
    preprocessor_overrides=None, postprocessor_overrides=None,
    preprocessor_config_filename="policy_preprocessor.json", postprocessor_config_filename="policy_postprocessor.json",
):
    """Starting from the pi0 base, whose saved processors are plain pi0's (built for its own robots' data), the
    processors are built fresh from this dataset. A pi0_iphumi checkpoint brings its own back, our steps included;
    stats passed in (lerobot-train fine-tuning from it, not resuming) replace the saved ones."""
    names = _saved_step_names(pretrained_path, preprocessor_config_filename, revision)
    given_stats = dataset_stats
    overrides = {}
    for side, given, key in (("pre", preprocessor_overrides, "normalizer_processor"),
                             ("post", postprocessor_overrides, "unnormalizer_processor")):
        given = dict(given or {})
        if "stats" in given.get(key, {}):
            given_stats = given_stats or given[key]["stats"]
            given[key] = {**given[key], "stats": split_scaling_stats(given[key]["stats"])[0]}
        overrides[side] = given or None

    if SE3RelativeActionStep._registry_name not in names:
        if given_stats is None:
            raise ValueError(f"{pretrained_path} is not a pi0_iphumi checkpoint: its processors need dataset stats")
        return make_pi0_iphumi_pre_post_processors(config, given_stats)

    pre, post = load_pretrained_policy_processors(
        pretrained_path, revision=revision, preprocessor_overrides=overrides["pre"],
        postprocessor_overrides=overrides["post"], preprocessor_config_filename=preprocessor_config_filename,
        postprocessor_config_filename=postprocessor_config_filename,
    )
    if given_stats is not None:
        _, per_row, state_q = split_scaling_stats(given_stats)
        _put_our_steps(pre, post, *_scaling_steps(per_row, state_q))
    return pre, post
