"""Where, in every demonstration, the gripper closes relative to the hand's lowest point (Test 4 of the relabel check).

Height is the TCP's world y (ARKit +y is up), from the absolute action. Width is the action's width (the state's
width is the same number at the same frame).

A close is a downward crossing of the episode's half width, (open level + closed level) / 2, where the open level is
the episode's 90th percentile width and the closed level its 10th percentile, with hysteresis: before the crossing the
width was above open - 25% of the travel, after it it gets below closed + 25%. For each close:
  local open    largest width in the 3 s before the half crossing (back to the previous re-opening at most)
  local closed  20th percentile width from the half crossing to the next re-opening (2 s at most)
  start         last frame before the half crossing with width >= local open - 5% of the local travel
  half          first frame below local open - 50% of the travel
  closed        first frame after half with width <= local closed + 5% of the travel
  bottom        lowest height in [start - 1 s, closed + 1 s], inside the gap between re-openings
  dwell         the run of frames around the bottom within 3 mm of it
  lift          first frame after the bottom more than 20 mm above it
  carried       the episode's last close (the one that takes the tape to the bowl); earlier closes are misses
  on nothing    a miss whose closed width is below 3 mm (the fingers met); other misses closed on part of the tape
Flags (one simple rule cannot place the freeze): several closes in the episode; no clear bottom (bottom on the edge of
its window, or a second dip within 5 mm of it separated by a rise of more than 10 mm); closing finished more than 0.5 s
before the bottom; closing finished more than 0.5 s after the bottom; no carried close.

Writes per-close and per-episode CSVs and a per-session summary into --out-dir.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads

FPS = 20.0


def load_frames(root: Path):
    """Absolute action (N, 10), state (N, 10), episode index (N,), frame order."""
    t = pads.dataset(root / "data", format="parquet").to_table(
        columns=["index", "episode_index", "action", "observation.state"]).sort_by("index")
    n = t.num_rows
    action = np.asarray(t.column("action").combine_chunks().flatten(), dtype=np.float64).reshape(n, -1)
    state = np.asarray(t.column("observation.state").combine_chunks().flatten(), dtype=np.float64).reshape(n, -1)
    return action, state, np.asarray(t.column("episode_index")), np.asarray(t.column("index"))


def session_of(demo_name: str) -> str:
    """'2026-11-21T19-52-09.361Z_42793_11-20-tape-bowl_demonstration' -> '11-20-tape-bowl'."""
    m = re.match(r"^[^_]+_\d+_(.+?)_(demonstration|grippercalibration)", demo_name)
    return m.group(1) if m else demo_name


def sessions(root: Path) -> list:
    side = json.loads((root / "meta" / "iphumi.json").read_text())
    return [session_of(n) for n in side["demo_by_episode"]]


def close_events(w: np.ndarray, y: np.ndarray) -> tuple:
    """Closes of one episode: (list of dicts with frame numbers inside the episode, episode levels)."""
    n = len(w)
    hi, lo = np.percentile(w, 90), np.percentile(w, 10)
    travel = hi - lo
    half = 0.5 * (hi + lo)
    levels = {"open90": hi, "closed10": lo, "half": half}
    if travel < 0.02:  # never closes by 2 cm
        return [], levels
    # hysteresis state machine: open (above hi - 25%) -> closing -> closed (below lo + 25%) -> reopen above half
    downs, ups = [], []
    state, armed_open = "open" if w[0] > half else "closed", w[0] > hi - 0.25 * travel
    for i in range(1, n):
        if state == "open":
            if w[i] > hi - 0.25 * travel:
                armed_open = True
            if w[i] < half and armed_open:
                j = i
                while j < n and w[j] > lo + 0.25 * travel and w[j] < half + 0.01:
                    j += 1
                if j < n and w[j] <= lo + 0.25 * travel:
                    downs.append(i)
                    state = "closed"
                    armed_open = False
        else:
            if w[i] > half:
                ups.append(i)
                state = "open"
                armed_open = w[i] > hi - 0.25 * travel
    events = []
    for c, i_half_cross in enumerate(downs):
        prev_up = max([u for u in ups if u < i_half_cross], default=0)
        next_up = min([u for u in ups if u > i_half_cross], default=n)
        a = max(prev_up, i_half_cross - int(3 * FPS))
        local_open = w[a:i_half_cross + 1].max()
        b = min(next_up, i_half_cross + int(2 * FPS))
        local_closed = np.percentile(w[i_half_cross:b], 20)
        tr = local_open - local_closed
        t_half = a + int(np.argmax(w[a:i_half_cross + 1] < local_open - 0.5 * tr))
        above = np.nonzero(w[a:t_half + 1] >= local_open - 0.05 * tr)[0]
        t_start = a + int(above[-1]) if len(above) else a
        below = np.nonzero(w[t_half:next_up] <= local_closed + 0.05 * tr)[0]
        t_closed = t_half + int(below[0]) if len(below) else -1
        lo_w = max(prev_up, t_start - int(FPS))
        hi_w = min(next_up, (t_closed if t_closed >= 0 else t_half) + int(FPS) + 1, n)
        t_bot = lo_w + int(np.argmin(y[lo_w:hi_w]))
        ymin = y[t_bot]
        edge = (t_bot == lo_w and lo_w > 0) or (t_bot == hi_w - 1 and hi_w < n)
        # a second dip: another local minimum within 5 mm of the bottom, with a rise of > 10 mm between them
        second = False
        seg = y[lo_w:hi_w]
        for k in range(1, len(seg) - 1):
            g = lo_w + k
            if abs(g - t_bot) < 3 or not (seg[k] <= seg[k - 1] and seg[k] <= seg[k + 1]):
                continue
            if seg[k] - ymin < 0.005:
                between = y[min(g, t_bot):max(g, t_bot) + 1]
                if between.max() - max(seg[k], ymin) > 0.010:
                    second = True
        d0 = t_bot
        while d0 - 1 >= 0 and y[d0 - 1] - ymin <= 0.003:
            d0 -= 1
        d1 = t_bot
        while d1 + 1 < n and y[d1 + 1] - ymin <= 0.003:
            d1 += 1
        lift = next((k for k in range(t_bot, n) if y[k] - ymin > 0.020), -1)
        hold_end = next_up if next_up < n else n
        t_c = t_closed if t_closed >= 0 else t_half
        carried = c == len(downs) - 1
        hold = w[min(t_c + 5, hold_end - 1):hold_end]
        events.append({
            "close": c, "n_closes": len(downs), "t_start": t_start, "t_half": t_half, "t_closed": t_closed,
            "t_bottom": t_bot, "local_open_mm": 1000 * local_open, "local_closed_mm": 1000 * local_closed,
            "h_start_mm": 1000 * (y[t_start] - ymin), "h_half_mm": 1000 * (y[t_half] - ymin),
            "h_closed_mm": 1000 * (y[t_closed] - ymin) if t_closed >= 0 else np.nan,
            "dwell_frames": d1 - d0 + 1, "dwell_from": d0 - t_bot, "dwell_to": d1 - t_bot,
            "lift_after_bottom": lift - t_bot if lift >= 0 else -1,
            "edge_bottom": bool(edge), "second_dip": bool(second),
            "closed_minus_bottom": (t_closed - t_bot) if t_closed >= 0 else np.nan,
            "carried": bool(carried), "hold_width_mm": 1000 * float(np.median(hold)) if len(hold) else np.nan,
            "reopen": next_up if next_up < n else -1,
        })
    return events, levels


def episode_table(root: Path):
    """Per-close rows and per-episode rows for the whole dataset."""
    action, state, ep, _ = load_frames(root)
    sess = sessions(root)
    closes, episodes = [], []
    for e in np.unique(ep):
        m = np.nonzero(ep == e)[0]
        w, y = action[m, 9], action[m, 1]
        ev, lv = close_events(w, y)
        for d in ev:
            closes.append({"episode": int(e), "session": sess[e], "first_frame": int(m[0]), **d})
        flags = []
        if len(ev) > 1:
            flags.append("several_closes")
        if not ev:
            flags.append("no_close")
        for d in ev:
            if d["edge_bottom"] or d["second_dip"]:
                flags.append("no_clear_bottom")
            if np.isfinite(d["closed_minus_bottom"]) and d["closed_minus_bottom"] < -10:
                flags.append("closed_well_before_bottom")
            if np.isfinite(d["closed_minus_bottom"]) and d["closed_minus_bottom"] > 10:
                flags.append("closed_well_after_bottom")
            if d["t_closed"] < 0:
                flags.append("never_fully_closed")
        if ev and not any(d["carried"] for d in ev):
            flags.append("no_carried_close")
        episodes.append({"episode": int(e), "session": sess[e], "n_frames": len(m), "n_closes": len(ev),
                         "open90_mm": 1000 * lv["open90"], "closed10_mm": 1000 * lv["closed10"],
                         "flags": ";".join(sorted(set(flags))), "clean": not flags})
    return closes, episodes


def write_csv(path: Path, rows: list) -> None:
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([f"{v:.2f}" if isinstance(v, (float, np.floating)) else v for v in (r[k] for k in keys)])


def pct(x, q):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    return np.percentile(x, q) if len(x) else np.nan


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/lerobot/tape-bowl-v3")
    p.add_argument("--out-dir", default="outputs/eval/relabel_validation")
    p.add_argument("--train-last", type=int, default=195, help="last training episode (196.. are held out)")
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    closes, episodes = episode_table(Path(a.root))
    write_csv(out / "t4_closes.csv", closes)
    write_csv(out / "t4_episodes.csv", episodes)

    print(f"{len(episodes)} episodes, {len(closes)} closes")
    for label, sel in (("train 0..195", lambda e: e <= a.train_last), ("held out 196..", lambda e: e > a.train_last),
                       ("all", lambda e: True)):
        eps = [r for r in episodes if sel(r["episode"])]
        n_clean = sum(r["clean"] for r in eps)
        print(f"\n== {label}: {len(eps)} episodes, clean (one simple rule applies) {n_clean} = {100 * n_clean / len(eps):.0f}%")
        from collections import Counter
        cnt = Counter(f for r in eps for f in r["flags"].split(";") if f)
        for f, c in cnt.most_common():
            print(f"   {f:28s}{c:4d}  episodes {[r['episode'] for r in eps if f in r['flags'].split(';')]}")
        cl = [c for c in closes if sel(c["episode"])]
        first = [c for c in cl if c["close"] == 0]
        print(f"   first close of each episode (n = {len(first)}); frames relative to the bottom, heights above it:")
        print(f"   {'':26s}{'p10':>8s}{'median':>8s}{'p90':>8s}")
        for key, vals in (
            ("start - bottom (frames)", [c["t_start"] - c["t_bottom"] for c in first]),
            ("half - bottom (frames)", [c["t_half"] - c["t_bottom"] for c in first]),
            ("closed - bottom (frames)", [c["closed_minus_bottom"] for c in first]),
            ("height at start (mm)", [c["h_start_mm"] for c in first]),
            ("height at half (mm)", [c["h_half_mm"] for c in first]),
            ("height at closed (mm)", [c["h_closed_mm"] for c in first]),
            ("dwell within 3 mm (frames)", [c["dwell_frames"] for c in first]),
            ("lift (>20 mm) after bottom (fr)", [c["lift_after_bottom"] for c in first]),
        ):
            print(f"   {key:26s}{pct(vals, 10):8.1f}{pct(vals, 50):8.1f}{pct(vals, 90):8.1f}")

    sess_rows = []
    for s in dict.fromkeys(r["session"] for r in episodes):
        eps = [r for r in episodes if r["session"] == s]
        cl = [c for c in closes if c["session"] == s]
        car = [c["hold_width_mm"] for c in cl if c["carried"]]
        miss = [c["local_closed_mm"] for c in cl if not c["carried"]]
        nothing = [m for m in miss if m < 3.0]
        sess_rows.append({
            "session": s, "episodes": f"{eps[0]['episode']}-{eps[-1]['episode']}", "n_episodes": len(eps),
            "open_mm_median": pct([r["open90_mm"] for r in eps], 50), "open_mm_p10": pct([r["open90_mm"] for r in eps], 10),
            "open_mm_p90": pct([r["open90_mm"] for r in eps], 90),
            "local_open_mm_median": pct([c["local_open_mm"] for c in cl], 50),
            "n_carried": len(car), "tape_hold_mm_median": pct(car, 50), "tape_hold_mm_p10": pct(car, 10),
            "tape_hold_mm_p90": pct(car, 90),
            "n_not_carried": len(miss), "not_carried_closed_mm_median": pct(miss, 50),
            "n_on_nothing": len(nothing), "on_nothing_closed_mm_median": pct(nothing, 50),
        })
    write_csv(out / "t4_sessions.csv", sess_rows)
    print("\nper session: open width (episode 90th pct), width while carrying the tape, closed width of closes not carried")
    for r in sess_rows:
        print(f"   {r['session']:34s} eps {r['episodes']:>8s} n {r['n_episodes']:3d}  open {r['open_mm_median']:6.1f} "
              f"[{r['open_mm_p10']:.1f}, {r['open_mm_p90']:.1f}]  tape {r['tape_hold_mm_median']:5.1f} "
              f"[{r['tape_hold_mm_p10']:.1f}, {r['tape_hold_mm_p90']:.1f}] (n {r['n_carried']})  "
              f"misses {r['not_carried_closed_mm_median']:5.1f} (n {r['n_not_carried']}), of which on nothing "
              f"{r['on_nothing_closed_mm_median']:4.1f} (n {r['n_on_nothing']})")


if __name__ == "__main__":
    main()
