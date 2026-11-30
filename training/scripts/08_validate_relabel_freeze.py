"""Does the policy use the gripper width in its state? (Test 1 of the relabel-and-freeze check.)

Open loop on demonstration frames, as 05_eval_open_loop.py. Only observation.state's width is changed (except in the
two controls); pictures, depth, task text and velocity stay as recorded.

Anchors are picked per close (08b_demo_close_events.py finds the closes) and labelled by phase:
  approach     width open, more than 1.25 s before the width starts to drop (up to 3 per close, evenly spaced)
  descent_1s   width open, 0 to 1 s before the width starts to drop (frames start-20, -16, ..., start)
  bottom       the hand's lowest frame of the close (the width there is usually mostly closed)
  after_grasp  width closed: from fully closed to the re-opening (up to 4 per close, evenly spaced)
Every anchor needs 32 recorded frames ahead in its episode (the chunk) and 20 (the positive control).

Variants, each against "base" (the recorded input, start noise from --seed):
  seed2        recorded input, start noise from --seed + 1: the noise floor ("no effect" looks like this)
  vel0         velocity in the state scaled to 0 (07's scale_state_speed)
  future20     picture (and depth) from 20 frames later in the same episode, state unchanged
  swap         state width set to the episode's closed value (tape-hold width of its last close) on open phases
               (approach, descent_1s), and to the episode's open value (90th pct width) on after_grasp and bottom
  dw-5 .. dw-40  descent_1s and bottom only: state width shifted by -5, -10, -20, -40 mm (floored at 0)
Start noise is drawn per anchor from (seed, global frame index), so it does not depend on batching, and every
variant of an anchor gets the same noise except seed2.

Per anchor and variant (against base): mean |change| of the predicted width over rows 0..15 (mm), the signed mean,
the row-0 width change, the first row whose predicted width is below --half-width-m (and its change), net displacement
from row 0 at rows 8 and 16 and its change (mm), and the position difference at rows 8 and 16 (mm).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

import lerobot_policy_evo1_depth  # noqa: F401  (registers evo1_depth)
from iphumi_vla.geometry import pose9_to_mat

HERE = Path(__file__).resolve().parent


def load_script(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s07 = load_script("state_speed", "07_eval_state_speed.py")
ev = load_script("close_events", "08b_demo_close_events.py")

H = 32
FUTURE = 20
DOSES_MM = (-5, -10, -20, -40)
PHASES = ("approach", "descent_1s", "bottom", "after_grasp")


def pick_anchors(root: Path, episodes: list) -> list:
    """[(global frame, episode, phase, close index, swap width m)] for the given episodes."""
    action, _, ep, index = ev.load_frames(root)
    _, ep_rows = ev.episode_table(root)
    open_by_ep = {r["episode"]: r["open90_mm"] / 1000 for r in ep_rows}
    out = []
    for e in episodes:
        m = np.nonzero(ep == e)[0]
        n = len(m)
        w, y = action[m, 9], action[m, 1]
        closes, _ = ev.close_events(w, y)
        if not closes:
            continue
        tape = closes[-1]["hold_width_mm"] / 1000
        last_ok = n - H  # the chunk [t, t+32) stays inside the episode (and so does t + 20)
        prev_reopen = 0
        for d in closes:
            tr = (d["local_open_mm"] - d["local_closed_mm"]) / 1000
            is_open = lambda t: w[t] >= d["local_open_mm"] / 1000 - 0.10 * tr  # noqa: E731
            picks = []
            ts = d["t_start"]
            for t in range(ts - 20, ts + 1, 4):
                if prev_reopen <= t <= last_ok and t >= 0 and is_open(t):
                    picks.append((t, "descent_1s", tape))
            appr = [t for t in range(prev_reopen, ts - 24) if t <= last_ok and is_open(t)]
            if appr:
                for t in np.unique(np.linspace(appr[0], appr[-1], min(3, len(appr))).round().astype(int)):
                    picks.append((int(t), "approach", tape))
            if d["t_bottom"] <= last_ok:
                picks.append((d["t_bottom"], "bottom", open_by_ep[e]))
            if d["t_closed"] >= 0:
                end = d["reopen"] if d["reopen"] >= 0 else n
                held = [t for t in range(d["t_closed"], end) if t <= last_ok]
                if held:
                    for t in np.unique(np.linspace(held[0], held[-1], min(4, len(held))).round().astype(int)):
                        picks.append((int(t), "after_grasp", open_by_ep[e]))
            for t, ph, sw in picks:
                out.append((int(index[m[t]]), int(e), ph, d["close"], float(sw)))
            prev_reopen = d["reopen"] if d["reopen"] >= 0 else n
    seen, uniq = set(), []
    for a in out:  # one frame can fall in two picks (rare): keep the first
        if a[0] not in seen:
            seen.add(a[0])
            uniq.append(a)
    return uniq


def anchor_noise(frames, seed: int) -> torch.Tensor:
    """(B, H, 10) uniform [-1, 1) start noise, one generator per anchor seeded by (seed, frame)."""
    out = []
    for f in frames:
        g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(f))
        out.append(torch.rand(H, 10, generator=g) * 2 - 1)
    return torch.stack(out)


def first_row_below(width: np.ndarray, thr: float) -> np.ndarray:
    below = width < thr
    return np.where(below.any(axis=1), below.argmax(axis=1), -1)


def run_checkpoint(name, ckpt, root, repo_id, anchors, a):
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = a.device
    cfg.num_inference_timesteps = a.denoise_steps
    policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg)
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": a.device}})
    assert cfg.chunk_size == H
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    episodes = sorted({x[1] for x in anchors})
    dataset = LeRobotDataset(repo_id, root=root, episodes=episodes,
                             delta_timestamps=resolve_delta_timestamps(cfg, meta), depth_output_unit="m")
    a2r = dataset.absolute_to_relative_idx
    rel = lambda g: g if a2r is None else a2r[g]  # noqa: E731

    depth_K = None
    if getattr(cfg, "depth_mode", "none") != "none":
        side = json.loads((Path(root) / "meta" / "iphumi.json").read_text())
        fx = lambda K: [K[0][0], K[1][1], K[0][2], K[1][2]]  # noqa: E731
        depth_K = torch.tensor([fx(side["K_depth_by_demo"][nm]) for nm in side["demo_by_episode"]])

    cache, use_cache = {}, {"on": True}
    original = type(policy)._compute_fused_tokens.__get__(policy)

    def cached(*args, **kwargs):
        if not use_cache["on"]:
            return original(*args, **kwargs)
        if "v" not in cache:
            cache["v"] = original(*args, **kwargs)
        return cache["v"]

    policy._compute_fused_tokens = cached

    def predict(obs, ep_idx, noise):
        model_in = pre(obs)
        if depth_K is not None:
            model_in["depth_intrinsics"] = depth_K[ep_idx.long()]
        with torch.no_grad():
            return post(policy.predict_action_chunk(model_in, noise=noise)).float().cpu().numpy()

    # batches of one phase each, so the dose variants only run where they apply
    order = sorted(range(len(anchors)), key=lambda i: (PHASES.index(anchors[i][2]), anchors[i][0]))
    batches = []
    for ph in PHASES:
        idx = [i for i in order if anchors[i][2] == ph]
        batches += [idx[j:j + a.batch_size] for j in range(0, len(idx), a.batch_size)]

    variants = ["base", "seed2", "vel0", "future20", "swap"] + [f"dw{d}" for d in DOSES_MM]
    preds = {v: np.full((len(anchors), H, 10), np.nan, np.float32) for v in variants}
    state_w = np.zeros(len(anchors))
    t0 = time.time()
    try:
        for bi, idx in enumerate(batches):
            items = [dataset[rel(anchors[i][0])] for i in idx]
            fut = [dataset[rel(anchors[i][0] + FUTURE)] for i in idx]
            for i, it, ft in zip(idx, items, fut):
                assert int(it["index"]) == anchors[i][0] and int(it["episode_index"]) == anchors[i][1]
                assert int(ft["episode_index"]) == anchors[i][1] and int(ft["index"]) == anchors[i][0] + FUTURE
                assert not bool(it["action_is_pad"].any())
            batch = torch.utils.data.default_collate(items)
            fbatch = torch.utils.data.default_collate(fut)
            obs = {k: v for k, v in batch.items() if k.startswith("observation.") or k == "task"}
            st = obs["observation.state"]
            state_w[idx] = st[..., 9].reshape(len(idx), -1)[:, -1].numpy()
            ep_idx = batch["episode_index"]
            frames = [anchors[i][0] for i in idx]
            nA, nB = anchor_noise(frames, a.seed), anchor_noise(frames, a.seed + 1)
            phase = anchors[idx[0]][2]
            cache.clear()

            def with_state(new_state):
                o = dict(obs)
                o["observation.state"] = new_state.to(st.dtype)
                return o

            preds["base"][idx] = predict(obs, ep_idx, nA)
            preds["seed2"][idx] = predict(obs, ep_idx, nB)
            preds["vel0"][idx] = predict(with_state(torch.from_numpy(s07.scale_state_speed(st.numpy(), 0.0))), ep_idx, nA)
            sw = torch.tensor([anchors[i][4] for i in idx], dtype=st.dtype)
            s_swap = st.clone()
            s_swap[..., 9] = sw.view(-1, *([1] * (st.dim() - 2))).expand_as(s_swap[..., 9])
            preds["swap"][idx] = predict(with_state(s_swap), ep_idx, nA)
            if phase in ("descent_1s", "bottom"):
                for d in DOSES_MM:
                    s_d = st.clone()
                    s_d[..., 9] = torch.clamp(s_d[..., 9] + d / 1000.0, min=0.0)
                    preds[f"dw{d}"][idx] = predict(with_state(s_d), ep_idx, nA)
            o = dict(obs)
            for k in fbatch:
                if k.startswith("observation.images.") or k.startswith("observation.depth."):
                    o[k] = fbatch[k]
            use_cache["on"] = False
            preds["future20"][idx] = predict(o, ep_idx, nA)
            use_cache["on"] = True
            el = time.time() - t0
            print(f"\r{name}: batch {bi + 1}/{len(batches)} ({phase})  {el:.0f} s  ({el / (bi + 1):.1f} s/batch)",
                  end="", flush=True)
    finally:
        del policy._compute_fused_tokens
    print()
    return preds, state_w, time.time() - t0


def measures(pred, base, half):
    """Per-anchor changes of one variant against base."""
    wv, wb = pred[..., 9], base[..., 9]
    pv, pb = pose9_to_mat(pred[..., :9])[..., :3, 3], pose9_to_mat(base[..., :9])[..., :3, 3]
    rv, rb = first_row_below(wv, half), first_row_below(wb, half)
    out = {
        "dw_abs_mm": 1000 * np.abs(wv[:, :16] - wb[:, :16]).mean(axis=1),
        "dw_signed_mm": 1000 * (wv[:, :16] - wb[:, :16]).mean(axis=1),
        "dw_row0_mm": 1000 * (wv[:, 0] - wb[:, 0]),
        "w_row0_mm": 1000 * wv[:, 0], "w_row15_mm": 1000 * wv[:, 15],
        "half_row": rv, "half_row_base": rb,
    }
    for k in (8, 16):
        dv = 1000 * np.linalg.norm(pv[:, k] - pv[:, 0], axis=-1)
        db = 1000 * np.linalg.norm(pb[:, k] - pb[:, 0], axis=-1)
        out[f"disp{k}_mm"] = dv
        out[f"ddisp{k}_mm"] = dv - db
        out[f"dpos{k}_mm"] = 1000 * np.linalg.norm(pv[:, k] - pb[:, k], axis=-1)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", action="append", nargs=2, metavar=("NAME", "PATH"), required=True)
    p.add_argument("--set", action="append", nargs="+", metavar="NAME_THEN_EPISODES", required=True)
    p.add_argument("--repo-id", default="local/iphumi-tape-bowl-v3")
    p.add_argument("--root", default="data/lerobot/tape-bowl-v3")
    p.add_argument("--denoise-steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--half-width-m", type=float, default=0.05)
    p.add_argument("--max-anchors", type=int, default=0, help="timing probe: keep only this many anchors per set")
    p.add_argument("--out-dir", default="outputs/eval/relabel_validation")
    p.add_argument("--tag", default="t1")
    a = p.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_anchor = out / f"{a.tag}_per_anchor.csv"
    if per_anchor.exists():
        raise SystemExit(f"{per_anchor} exists; pick another --tag (this script never overwrites).")
    root = Path(a.root)
    sets = [(s[0], [int(e) for e in s[1:]]) for s in a.set]
    rows, t_all = [], time.time()
    for cname, ckpt in a.checkpoint:
        for sname, eps in sets:
            anchors = pick_anchors(root, eps)
            if a.max_anchors:
                anchors = [anchors[i] for i in np.linspace(0, len(anchors) - 1, a.max_anchors).round().astype(int)]
            from collections import Counter
            print(f"== {cname} / {sname}: {len(anchors)} anchors {dict(Counter(x[2] for x in anchors))}")
            preds, state_w, secs = run_checkpoint(cname, ckpt, a.root, a.repo_id, anchors, a)
            print(f"   {secs:.0f} s")
            np.savez_compressed(out / f"{a.tag}_preds_{cname}_{sname}.npz",
                                frames=np.array([x[0] for x in anchors]), episodes=np.array([x[1] for x in anchors]),
                                phases=np.array([x[2] for x in anchors]), state_width=state_w,
                                **{v: x[..., [0, 1, 2, 9]].astype(np.float16) for v, x in preds.items()})
            base = preds["base"]
            mb = measures(base, base, a.half_width_m)
            for v, pr in preds.items():
                m = measures(pr, base, a.half_width_m)
                for j, (f, e, ph, c, sw) in enumerate(anchors):
                    if np.isnan(pr[j]).any():
                        continue
                    rows.append({"checkpoint": cname, "set": sname, "variant": v, "episode": e, "frame": f, "phase": ph,
                                 "close": c, "state_width_mm": 1000 * state_w[j], "swap_to_mm": 1000 * sw,
                                 "base_w_row0_mm": mb["w_row0_mm"][j], "base_half_row": int(mb["half_row"][j]),
                                 **{k: (int(val[j]) if k.startswith("half_row") else float(val[j])) for k, val in m.items()}})
    keys = list(rows[0].keys())
    with per_anchor.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([f"{v:.3f}" if isinstance(v, float) else v for v in (r[k] for k in keys)])
    print(f"per-anchor table: {per_anchor}; total {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
