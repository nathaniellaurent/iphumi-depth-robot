from lerobot.policies.evo1.processor_evo1 import (
    Evo1ActionProcessorStep,
    make_evo1_pre_post_processors,
    make_evo1_pre_post_processors_from_pretrained,
)
from lerobot.processor import AddBatchDimensionProcessorStep

from iphumi_vla.steps import (
    PER_ROW_KEYS,
    STATE_SCALING_KEYS,
    PerRowActionScaleStep,
    PerRowActionUnscaleStep,
    SE3RelativeActionStep,
    StateQuantileScaleStep,
    with_motion_noise,
)


def _split_per_row(stats):
    """Dataset stats -> (stats without the per-row action keys, (q01, q99) or None).

    LeRobot's normalizer gets the stats without them, so it holds exactly what it held before they existed.
    """
    if not stats or "action" not in stats or not any(k in stats["action"] for k in PER_ROW_KEYS):
        return stats, None
    action = dict(stats["action"])
    per_row = tuple(action.pop(k) for k in PER_ROW_KEYS)
    return {**stats, "action": action}, per_row


def _split_state_scaling(stats):
    """Dataset stats -> (stats without the state scaling keys, (q01, q99) or None). Same reason as _split_per_row."""
    key = "observation.state"
    if not stats or key not in stats or not any(k in stats[key] for k in STATE_SCALING_KEYS):
        return stats, None
    state = dict(stats[key])
    quantiles = tuple(state.pop(k) for k in STATE_SCALING_KEYS)
    return {**stats, key: state}, quantiles


def _split_extra(stats):
    stats, per_row = _split_per_row(stats)
    stats, state_q = _split_state_scaling(stats)
    return stats, per_row, state_q


def _state_step(state_q):
    if state_q is None:
        raise ValueError("state_scaling='q01_q99' needs state scaling stats: run 03_compute_stats.py")
    return StateQuantileScaleStep.from_stats(*state_q)


def _insert_state_step(pre, step):
    """Right after AddBatchDimensionProcessorStep: on the state as it comes, before Evo-1 pads it."""
    index = next(i for i, s in enumerate(pre.steps) if isinstance(s, AddBatchDimensionProcessorStep)) + 1
    pre.steps = [*pre.steps[:index], step, *pre.steps[index:]]


def _per_row_steps(per_row):
    if per_row is None:
        raise ValueError("action_scaling='per_row_q01_q99' needs per-row action stats: run 03_compute_stats.py")
    return PerRowActionScaleStep.from_stats(*per_row), PerRowActionUnscaleStep.from_stats(*per_row)


def _insert_unscale(post, unscale):
    """Right after Evo1ActionProcessorStep, which crops the model output to the real action dims."""
    index = next(i for i, s in enumerate(post.steps) if isinstance(s, Evo1ActionProcessorStep)) + 1
    post.steps = [*post.steps[:index], unscale, *post.steps[index:]]


@with_motion_noise
def make_evo1_depth_pre_post_processors(config, dataset_stats=None):
    dataset_stats, per_row, state_q = _split_extra(dataset_stats)
    pre, post = make_evo1_pre_post_processors(config, dataset_stats)
    new_steps = [SE3RelativeActionStep()]
    if config.state_scaling == "q01_q99":
        new_steps.insert(0, _state_step(state_q))
    if config.action_scaling == "per_row_q01_q99":
        scale, unscale = _per_row_steps(per_row)
        new_steps.append(scale)
        _insert_unscale(post, unscale)
    index = next(i for i, s in enumerate(pre.steps) if isinstance(s, AddBatchDimensionProcessorStep)) + 1
    pre.steps = [*pre.steps[:index], *new_steps, *pre.steps[index:]]   # longwam pattern
    return pre, post


@with_motion_noise
def make_evo1_depth_pre_post_processors_from_pretrained(
    config, pretrained_path, *, preprocessor_overrides=None, postprocessor_overrides=None, **kwargs
):
    """The saved steps come back from the checkpoint's JSON + state files, the per-row and state scaling included.

    Stats passed as overrides (lerobot-train starting from a checkpoint, not resuming) replace the saved ones,
    for the per-row and state scaling as for LeRobot's normalizer.
    """
    per_row = state_q = None
    overrides = {}
    for name, given, key in (("pre", preprocessor_overrides, "normalizer_processor"),
                             ("post", postprocessor_overrides, "unnormalizer_processor")):
        given = dict(given or {})
        if "stats" in given.get(key, {}):
            stats, found, found_state = _split_extra(given[key]["stats"])
            given[key] = {**given[key], "stats": stats}
            per_row = per_row or found
            state_q = state_q or found_state
        overrides[name] = given or None
    pre, post = make_evo1_pre_post_processors_from_pretrained(
        config, pretrained_path, preprocessor_overrides=overrides["pre"], postprocessor_overrides=overrides["post"],
        **kwargs,
    )

    saved_state = [s for s in pre.steps if isinstance(s, StateQuantileScaleStep)]
    if config.state_scaling != "q01_q99":
        if saved_state:
            raise ValueError(f"{pretrained_path} scales the state by q01 / q99 but its config says {config.state_scaling!r}")
    elif state_q is not None or not saved_state:
        # new stats, or a checkpoint trained with min / max state scaling that now continues with q01 / q99
        pre.steps = [s for s in pre.steps if not isinstance(s, StateQuantileScaleStep)]
        _insert_state_step(pre, _state_step(state_q))

    saved = [s for s in pre.steps if isinstance(s, PerRowActionScaleStep)]
    if config.action_scaling != "per_row_q01_q99":
        if saved:
            raise ValueError(f"{pretrained_path} scales actions per row but its config says {config.action_scaling!r}")
        return pre, post

    if per_row is None and saved:
        return pre, post
    # new stats, or a checkpoint trained with pooled scaling that now continues with per-row scaling
    scale, unscale = _per_row_steps(per_row)
    pre.steps = [s for s in pre.steps if not isinstance(s, PerRowActionScaleStep)]
    post.steps = [s for s in post.steps if not isinstance(s, PerRowActionUnscaleStep)]
    index = next(i for i, s in enumerate(pre.steps) if isinstance(s, SE3RelativeActionStep)) + 1
    pre.steps = [*pre.steps[:index], scale, *pre.steps[index:]]
    _insert_unscale(post, unscale)
    return pre, post
