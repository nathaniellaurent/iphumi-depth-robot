"""Write a mock policy rollout for the console's Policy tab: a recorded handheld demo played as RTC action chunks,
decoded on the arm with the real IK, as if a policy had produced it.

    .venv-i2rt/bin/python -m yam_console.mock_rollout ~/Downloads/<IphUMI recording folder>
    .venv-i2rt/bin/python -m yam_console.mock_rollout <demo> --phase 1 --exec-horizon 15 --note "s = 15"
    .venv-i2rt/bin/python -m yam_console.mock_rollout <demo> --latency 0.35,0.9 --note "slow GPU"

Each run writes runs/rollouts/<id>.json and rewrites runs/rollouts/index.json, one summary row per rollout (the
console's Demonstrations and Policy tabs list those). The web console's dev server serves the folder at /mock/rollouts/ and plays a
rollout with ?mock=policy. Nothing touches the bridge or the arm.

What it simulates, step by step at the bridge's action rate f (--hz, 20 by default, same as the bridge):

  1. Every s steps (step t = k·s) the "policy" observes the arm's measured joints and starts an inference.
  2. Its output is the demo's next H grip poses relative to the gripper now (the window replay.py sends), plus a
     smooth error that grows along the chunk, standing in for a model that is not perfect.
  3. RTC inpainting: actions that overlap the previous chunk's plan are pulled towards it by the guidance weight
     W(i) (1 for the first d, decaying to 0 at H - s). Both the raw and the inpainted positions are kept, so the
     console can show what inpainting moved.
  4. The inpainted chunk is decoded on the arm (decode.decode: IK per action, seeded with the last).
  5. It lands d steps after t, d = ceil(t_inference · f) with a made-up inference time, and the bridge plays it
     from index d until the next chunk lands.
  6. The measured arm follows the commanded target with a first-order lag, like the PD loop does.

Every action's arm pose (one per mesh geom) is precomputed so the browser can draw ghost arms without FK. Every
step also names the camera frame the policy had then (``camera.frame``): the newest frame a camera at
--camera-fps had captured, so a slower camera shows the same observation for more than one step.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from yam_console import decode as dc
from yam_console import handheld as hh
from yam_console import kinematics_core as kc
from yam_console import meshes
from yam_console import replay as rp

REPO = Path(__file__).resolve().parent.parent
ROLLOUTS = REPO / "runs" / "rollouts"
LAG = 0.55  # measured += LAG · (target - measured) per step: the PD loop trailing its target
SLOW_CHUNKS = {6: 0.62}  # default --slow: chunk index -> inference seconds, so one chunk lands late


def rtc_weight(i: int, H: int, d: int, s: int) -> float:
    if i < d:
        return 1.0
    if i >= H - s:
        return 0.0
    c = (H - s - i) / (H - s - d + 1)
    return c * (math.exp(c) - 1) / (math.e - 1)


def pose7(T: np.ndarray) -> list:
    return [round(float(v), 5) for v in (*T[:3, 3], *kc.R_to_quat(T[:3, :3]))]


def r4(a) -> list:
    return np.round(np.asarray(a, dtype=float), 4).tolist()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("demo", help="IphUMI recording folder (or its .json)")
    p.add_argument("--end-effector", default="umi_phone_plate_20deg")
    p.add_argument("--hz", type=float, default=20.0, help="the bridge's action rate f; the policy's actions are this far apart")
    p.add_argument("--chunk", type=int, default=50, help="H, actions per chunk")
    p.add_argument("--exec-horizon", type=int, default=25, help="s, steps between inferences")
    p.add_argument("--phase", type=int, default=0, help="which interleaved --hz sequence of the 60 Hz recording (0, 1, 2)")
    p.add_argument("--latency", default="0.11,0.19", help="inference time range, seconds: each chunk draws one uniformly")
    p.add_argument("--slow", default="6:0.62", help="chunks forced slow, 'index:seconds,...' ('' for none)")
    p.add_argument("--camera-fps", type=float, default=15.0, help="the policy camera's frame rate (the console's "
                                                                      "camera stream sends up to 15); 0 = every recorded frame")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--note", default="", help="what is different about this rollout, shown in the Policy tab's Rollouts list")
    p.add_argument("--id", default="", help="file name in runs/rollouts (default: the time now)")
    a = p.parse_args()
    lat_lo, lat_hi = (float(v) for v in a.latency.split(","))
    slow = {int(k): float(v) for k, v in (x.split(":") for x in a.slow.split(",") if x)}

    rng = np.random.default_rng(a.seed)
    H, s, hz = a.chunk, a.exec_horizon, a.hz
    demo = rp.load_demo(a.demo)
    arm = kc.load_arm(end_effector=a.end_effector)
    n = arm.n
    geoms = meshes.mesh_geoms(arm)
    X = dc.grip_in_site(arm)
    offsets = rp.phase_offsets(demo.times, hz)
    t_res, T = rp.resample(demo.times, rp.grip_poses(demo, hh.HANDHELD_FOR[a.end_effector]), hz, offsets[a.phase % len(offsets)])
    q0 = np.append(rp.auto_start(arm, T)[0], arm.opening)

    def grip(q: np.ndarray) -> np.ndarray:
        return kc.fk(arm, q[:n]) @ X

    def geom_poses(q: np.ndarray) -> list:
        arm.set_opening(float(q[n]))
        arm.set_q(q[:n])
        return [[round(v, 4) for v in g] for g in meshes.geom_poses(arm, geoms)]

    steps = len(T) + H // 2
    measured = np.zeros((steps + 1, n + 1))
    measured[0] = q0
    target = q0.copy()
    chunks, pending, active = [], None, None
    prev_plan: dict = {}  # absolute step -> inpainted grip pose of the previous chunk

    for t in range(steps):
        if t % s == 0 and t < len(T) - 1:  # 1. observe and start an inference
            k = len(chunks)
            infer = slow.get(k, float(rng.uniform(lat_lo, lat_hi)))
            d = math.ceil(infer * hz)
            q_obs = measured[t]
            G_obs = grip(q_obs)
            T_rel = rp.window_at(T, t, H)  # 2. the demo's next H poses, relative to now
            # A smooth error growing along the chunk, in a random direction per chunk (up to about 2 cm).
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            G_raw, G_fin, W = [], [], []
            for i in range(H):
                G = G_obs @ T_rel[i]
                G[:3, 3] += direction * 0.02 * (i / (H - 1)) ** 1.5
                G_raw.append(G.copy())
                w = rtc_weight(i, H, d, s) if prev_plan else 0.0
                old = prev_plan.get(t + i)
                if old is not None and w > 0:  # 3. inpainting towards the previous chunk's plan
                    G[:3, 3] = w * old[:3, 3] + (1 - w) * G[:3, 3]
                    if w > 0.5:
                        G[:3, :3] = old[:3, :3]
                W.append(w if old is not None else 0.0)
                G_fin.append(G)
            G_fin = np.array(G_fin)
            dec = dc.decode(arm, q_obs, np.linalg.inv(G_obs) @ G_fin, X=X)  # 4. IK per action
            achieved = [grip(q)[:3, 3] for q in dec.joints]
            chunk = {
                "id": k + 1,
                "obs_step": t,
                "d": d,
                "land_step": t + d,
                "infer_ms": round(infer * 1000, 1),
                "q": r4(dec.joints),
                "grip": [pose7(G) for G in G_fin],
                "grip_raw": r4([G[:3, 3] for G in G_raw]),
                "achieved": r4(achieved),
                "weights": r4(W),
                "ik_ok": dec.ik_ok.tolist(),
                "ghosts": [geom_poses(q) for q in dec.joints],
            }
            chunks.append(chunk)
            pending = (chunk, dec.joints)
            prev_plan = {t + i: G_fin[i] for i in range(H)}
        if pending and t >= pending[0]["land_step"]:  # 5. it lands
            active, pending = pending, None
        if active:
            i = min(t - active[0]["obs_step"], H - 1)
            target = active[1][i]
        measured[t + 1] = measured[t] + LAG * (target - measured[t])  # 6. the arm follows (no sensor noise: it read as a
        # vibration that isn't there; real encoder noise arrives with real runs)

    measured = measured[:steps]
    camera = observations(demo, t_res, steps, a.camera_fps)
    grip_measured = [grip(q)[:3, 3] for q in measured]
    created = datetime.now().astimezone()
    rid = a.id or created.strftime("%Y-%m-%dT%H-%M-%S")
    summary = summarise(rid, chunks, grip_measured, H, s, hz, steps, created.isoformat(timespec="seconds"),
                        demo.name, a.end_effector, a.note, a.phase, a.latency)
    out = {
        "summary": summary,
        "source": f"mock: {demo.name} replayed as RTC chunks",
        "end_effector": a.end_effector,
        "hz": hz,
        "H": H,
        "s": s,
        "steps": steps,
        "geoms": len(geoms),
        "chunks": chunks,
        "measured": r4(measured),
        "solid": [geom_poses(q) for q in measured],
        "grip_measured": r4(grip_measured),
        "camera": camera,
    }
    ROLLOUTS.mkdir(parents=True, exist_ok=True)
    path = ROLLOUTS / f"{rid}.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    write_index()
    print(f"{rid}: {len(chunks)} chunks over {steps} steps ({steps / hz:.1f} s) -> {path} "
          f"({path.stat().st_size / 1e6:.1f} MB)")


def observations(demo, t_res: np.ndarray, steps: int, fps: float) -> Optional[dict]:
    """The camera frame the policy had at each bridge step: the newest one a camera running at ``fps`` had
    captured by then. At 15 fps against 20 Hz steps, about one step in four sees the same frame again."""
    folder = rp.extract_frames(demo)
    n = len(list(folder.glob("*.jpg"))) if folder else 0
    if not n:
        return None
    t = t_res[np.minimum(np.arange(steps), len(t_res) - 1)]  # seconds into the recording, per step
    if fps > 0:
        t = np.floor(t * fps + 1e-9) / fps  # when the camera last captured
    frame = np.clip(np.searchsorted(demo.times, t, side="right") - 1, 0, n - 1)
    return {"name": "phone", "demo": demo.name, "fps": fps or None, "frame": [int(f) for f in frame]}


def summarise(rid, chunks, grip_measured, H, s, hz, steps, created, demo, end_effector, note, phase, latency) -> dict:
    """The numbers the Policy tab lists for a rollout, so it can show many without loading each one."""
    # Tracking error per step, the same way the console computes it (lib/rollout.ts trackingError): the playing
    # chunk's action at this step (FK of its IK joints) against FK of the measured joints.
    track = []
    for t in range(steps):
        k = max([j for j, c in enumerate(chunks) if c["land_step"] <= t], default=None)
        if k is None:
            continue
        c, nxt = chunks[k], chunks[k + 1] if k + 1 < len(chunks) else None
        row0 = c.get("start_step", c["obs_step"])  # row i is the target for step row0 + i
        end = min(H, nxt["land_step"] - row0) if nxt else H
        i = t - row0
        if i < end:
            track.append(1000 * float(np.linalg.norm(np.asarray(c["achieved"][i]) - grip_measured[t])))
    dry = sum(max(0, c["land_step"] - (p.get("start_step", p["obs_step"]) + H)) for p, c in zip(chunks, chunks[1:]))
    infer = [c["infer_ms"] for c in chunks]
    return {
        "id": rid,
        "created": created,
        "kind": "mock",
        "demo": demo,
        "end_effector": end_effector,
        "note": note,
        "phase": phase,
        "latency_s": latency,
        "hz": hz,
        "H": H,
        "s": s,
        "steps": steps,
        "duration_s": round(steps / hz, 2),
        "chunks": len(chunks),
        "infer_ms_median": round(float(np.median(infer)), 1),
        "infer_ms_max": round(float(np.max(infer)), 1),
        "d_max": max(c["d"] for c in chunks),
        "late_chunks": sum(c["d"] > H - s for c in chunks),
        "dry_steps": int(dry),
        "ik_failed": int(sum(not ok for c in chunks for ok in c["ik_ok"])),
        "tracking_mm_median": round(float(np.median(track)), 1) if track else None,
        "tracking_mm_max": round(float(np.max(track)), 1) if track else None,
    }


def write_index(folder: Optional[Path] = None) -> None:
    """runs/rollouts/index.json (or ``folder``/index.json): every rollout's summary, newest first."""
    folder = Path(folder) if folder is not None else ROLLOUTS
    rows = []
    for f in folder.glob("*.json"):
        if f.name == "index.json":
            continue
        try:
            rows.append(json.loads(f.read_text())["summary"])
        except (KeyError, ValueError):
            continue
    rows.sort(key=lambda r: r["created"], reverse=True)
    (folder / "index.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
