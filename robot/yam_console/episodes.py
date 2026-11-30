"""A LeRobot dataset's episodes, by number, and one of them rolled out from wherever the arm is.

    .venv-lerobot/bin/python -m yam_console.episodes list                            # the dataset's episodes
    .venv-lerobot/bin/python -m yam_console.episodes rollout 37 --start-q 0,0.3,0.5,-0.4,0,0

The Policy tab's Episodes list shows every episode of the dataset (--episodes on the server; a training/
dataset: ``action`` is the handheld's TCP pose and finger width at every 20 Hz tick). "Roll out from the arm's pose"
then makes a rollout file (runs/rollouts/<id>.json, the format mock_rollout.py writes) that starts at the joints the
arm has now, and loads it: the figure draws it, and the tab's "On the arm" section runs it on the arm (rerun.py).

The motion is the demonstration's own, applied the way a policy trained on it would apply it: relative to the gripper.

    T_k = FK(q_now) @ X @ inv(D_0) @ D_k          D_k: the demonstration's TCP pose at tick k (any fixed frame)
                                                  X:   the dataset's TCP seen from the arm's IK site

X comes from bridge/iphumi_rollout.py (tcp_in_site), with the limits of that script: every s steps a chunk of H
actions is decoded from where the arm then is (decode.decode: IK per action), and stops at the first action IK cannot
reach, that brings any part of the arm to the table (TableGuard), or that leaves the reach sphere. The arm holds the
action before it, and the next chunk carries on from there, so a limit shifts the rest of the path as it would shift
a policy's. Each chunk records the limit that stopped it. Tracking is taken as perfect: the "measured" joints are the
commanded ones, and a chunk lands the step it was asked for.

Needs pandas and pyarrow to read the dataset (the environment the policies run in has them).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from yam_console import decode as dc
from yam_console import kinematics_core as kc
from yam_console import meshes
from yam_console import mock_rollout as mr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "bridge"))
import iphumi_rollout as ir  # noqa: E402  (tcp_in_site, WidthMap, TableGuard, hold_from: one copy of the conversions)

DATASET = REPO.parent / "training" / "data" / "lerobot" / "tape-bowl-v2"  # the server's --episodes
H, S = 32, 8  # actions per chunk and steps between chunks: what the policy was trained with and replans at
TABLE_Z, TABLE_CLEARANCE = 0.0, 0.010  # m: iphumi_rollout.py's defaults (the arm's base stands on the table)
# iphumi_rollout.py's default reach is 0.35 m, for a first careful run of a policy. The demonstrations themselves
# travel 0.33 m at the median and up to 0.63 m, so replaying them needs more: this only stops a runaway.
MAX_REACH = 0.70
# The width map's two estimates (iphumi_rollout.py --width-open, --hand-gap-open): dataset width with the handheld
# fully open, and its true finger gap then.
WIDTH_OPEN, HAND_GAP_OPEN = 0.1027, 0.080
LIMIT_ORDER = ("table", "reach", "ik")

_lock = threading.Lock()  # one build at a time: they share the arm models below
_arms: Dict[str, kc.Arm] = {}
_tables: Dict[str, tuple] = {}  # dataset folder -> (files' mtimes, per-episode poses and widths)


# ------------------------------------------------------------------ the dataset


def poses_from_actions(action: np.ndarray) -> np.ndarray:
    """[N, >=9] rows of [p, R row 0, R row 1] -> [N,4,4]. The dataset's 6-D rotation is the first two ROWS of R
    (training/src/iphumi_vla/geometry.py; decode.py's own 6-D is columns), orthonormalised in case they are not quite."""
    a = np.asarray(action, dtype=float)
    r0 = a[:, 3:6] / np.linalg.norm(a[:, 3:6], axis=1, keepdims=True)
    r1 = a[:, 6:9] - np.sum(r0 * a[:, 6:9], axis=1, keepdims=True) * r0
    r1 /= np.linalg.norm(r1, axis=1, keepdims=True)
    T = np.tile(np.eye(4), (len(a), 1, 1))
    T[:, 0, :3], T[:, 1, :3], T[:, 2, :3] = r0, r1, np.cross(r0, r1)
    T[:, :3, 3] = a[:, :3]
    return T


def _read(root: Path) -> dict:
    """The dataset's low-dimensional data, read once and again only when its files change:
    {"hz", "tcp", "names", "episodes": {index: (poses [N,4,4], widths [N])}}."""
    files = sorted((root / "data").glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No dataset at {root}: start the console server with --episodes <LeRobot dataset folder>.")
    stamp = tuple((str(f), f.stat().st_mtime) for f in files)
    cached = _tables.get(str(root))
    if cached and cached[0] == stamp:
        return cached[1]
    try:
        import pandas as pd

        df = pd.concat([pd.read_parquet(f, columns=["episode_index", "action"]) for f in files], ignore_index=True)
    except ImportError as exc:
        raise ImportError("Reading the dataset needs pandas and pyarrow in the console's environment "
                          f"(pip install pandas pyarrow): {exc}")
    ep = df["episode_index"].to_numpy()
    action = np.stack(df["action"].to_numpy()).astype(float)
    if action.shape[1] < 10:
        raise ValueError(f"{root.name}: expected 10 numbers per action (TCP pose and width), found {action.shape[1]}")
    T, width = poses_from_actions(action), action[:, 9]
    meta_file, info_file = root / "meta" / "iphumi.json", root / "meta" / "info.json"
    meta = json.loads(meta_file.read_text()) if meta_file.is_file() else {}
    info = json.loads(info_file.read_text()) if info_file.is_file() else {}
    indices = [int(i) for i in np.unique(ep)]
    # The converter lists the recordings in episode order (K_depth_by_demo): use their names when the count agrees.
    names = list(meta.get("K_depth_by_demo") or [])
    out = {
        "hz": float(info.get("fps", 20.0)),
        "tcp": meta.get("tcp_pose_in_arkit_frame"),
        "names": dict(zip(indices, names)) if len(names) == len(indices) else {},
        "episodes": {i: (T[ep == i], width[ep == i]) for i in indices},
    }
    _tables[str(root)] = (stamp, out)
    return out


def listing(root: Optional[Path] = None) -> dict:
    """What the Episodes list shows: every episode's number, length and recording name, or why there are none."""
    root = Path(root or DATASET)
    try:
        d = _read(root)
    except (OSError, ImportError, ValueError, KeyError) as exc:
        return {"dataset": root.name, "folder": str(root), "error": str(exc), "episodes": []}
    hz = d["hz"]
    rows = [{"index": i, "steps": len(T), "duration_s": round(len(T) / hz, 2), "name": d["names"].get(i, "")}
            for i, (T, _) in d["episodes"].items()]
    return {"dataset": root.name, "folder": str(root), "error": "", "hz": hz, "episodes": rows}


# ------------------------------------------------------------------ the rollout


def build(arm: kc.Arm, q_start: np.ndarray, T: np.ndarray, widths: np.ndarray, tcp_in_arkit: np.ndarray, hz: float = 20.0,
          chunk: int = H, exec_horizon: int = S, table_z: float = TABLE_Z, clearance: float = TABLE_CLEARANCE,
          max_reach: float = MAX_REACH, step_limit: Optional[np.ndarray] = None) -> dict:
    """The demonstration ``T`` (TCP poses [N,4,4], any fixed frame) and ``widths`` [N] rolled out from ``q_start``
    (arm joints, then the gripper 0..1) as a rollout in mock_rollout.py's format, without its summary.

    ``step_limit``: the bridge's largest joint change per step, for ``fit_speed`` (default 1 rad/s at ``hz``).
    """
    n, Hn, s = arm.n, chunk, exec_horizon
    q_start = np.asarray(q_start, dtype=float)
    if len(q_start) == n:
        q_start = np.append(q_start, arm.opening)
    X = ir.tcp_in_site(arm, np.asarray(tcp_in_arkit, dtype=float))  # the dataset's TCP seen from the IK site
    X_grip = dc.grip_in_site(arm)  # the console draws the grip frame
    wm = ir.WidthMap(scale=WIDTH_OPEN / HAND_GAP_OPEN, offset=0.0, gap_range=dc.arm_gap_range(arm))
    guard = ir.TableGuard(arm, table_z, clearance)
    geoms = meshes.mesh_geoms(arm)
    steps = len(T)

    def grip(q: np.ndarray) -> np.ndarray:
        return kc.fk(arm, q[:n]) @ X_grip

    def geom_poses(q: np.ndarray) -> list:
        arm.set_opening(float(q[n]))
        arm.set_q(q[:n])
        return [[round(v, 4) for v in g] for g in meshes.geom_poses(arm, geoms)]

    T_start = kc.fk(arm, q_start[:n]) @ X
    commanded = np.tile(q_start, (steps, 1))
    followed = np.ones(steps, dtype=bool)  # the arm did at this step what the demonstration did
    chunks: List[dict] = []
    q_obs = q_start
    for t in range(0, max(steps - 1, 1), s):
        idx = np.minimum(np.arange(t, t + Hn), steps - 1)
        T_rel = np.linalg.inv(T[t]) @ T[idx]  # the demonstration's next H poses, seen from its pose now
        T_now = kc.fk(arm, q_obs[:n]) @ X
        dec = dc.decode(arm, q_obs, T_rel, widths=wm.gap(widths[idx]), X=X, gap_range=wm.gap_range)
        joints, tcp = dec.joints, ir.tcp_poses(arm, X, dec.joints)
        asked = T_now @ T_rel  # where the chunk asks the TCP to be, arm base frame
        # The same three limits as iphumi_rollout.py, the earliest one wins: the chunk holds the action before it.
        stops = []
        if dec.first_fail is not None:
            i = dec.first_fail
            z_tip = asked[i, 2, 3] - table_z  # the TCP is the point between the fingertips
            if z_tip < clearance:  # IK gave up on a pose that is itself at or under the table: say so, not "IK"
                stops.append((i, "table", f"Table limit: action {i} asks for the fingertips at {z_tip * 1000:+.0f} mm "
                                          f"from the table (limit {clearance * 1000:.0f} mm)."))
            else:
                stops.append((i, "ik", f"IK could not follow from action {i} ({dec.status[i]})."))
        far = np.linalg.norm(tcp[:, :3, 3] - T_start[:3, 3], axis=1)
        if np.any(far > max_reach):
            i = int(np.argmax(far > max_reach))
            stops.append((i, "reach", f"Reach limit: action {i} is {far[i] * 100:.0f} cm from the start pose "
                                      f"(limit {max_reach * 100:.0f} cm)."))
        i, part, h = guard.first_bad(joints, q_obs)
        if i is not None:
            stops.append((i, "table", f"Table limit: action {i} would bring the {part} to {h * 1000:+.1f} mm from the "
                                      f"table (limit {clearance * 1000:.0f} mm)."))
        limit, ok = None, np.ones(Hn, dtype=bool)
        if stops:
            cut, kind, text = min(stops, key=lambda x: (x[0], LIMIT_ORDER.index(x[1])))
            joints = ir.hold_from(joints, cut, q_obs)
            ok[cut:] = False
            limit = {"kind": kind, "row": cut, "step": t + cut, "text": text + " The arm holds the action before it."}
        G = np.einsum("nij,jk->nik", asked, np.linalg.inv(X) @ X_grip)  # the asked grip-frame poses
        k = len(chunks)
        chunks.append({
            "id": k + 1, "obs_step": t, "d": 0, "land_step": t, "infer_ms": 0.0,
            "q": mr.r4(joints), "grip": [mr.pose7(g) for g in G], "grip_raw": mr.r4(G[:, :3, 3]),
            "achieved": mr.r4([grip(q)[:3, 3] for q in joints]), "weights": [0.0] * Hn,
            # "Followed", not only "IK reached": actions held by the table or reach limit are False too (see limit).
            "ik_ok": ok.tolist(), "ghosts": [geom_poses(q) for q in joints], "limit": limit,
        })
        end = min(t + s, steps)
        commanded[t:end] = joints[: end - t]
        followed[t:end] = ok[: end - t]
        if end < steps:
            commanded[end:] = joints[min(end - t, Hn - 1)]  # until the next chunk says otherwise
            q_obs = joints[min(s, Hn - 1)]  # perfect tracking: the next chunk starts where this one put the arm
    limits = {k: sum(1 for c in chunks if c["limit"] and c["limit"]["kind"] == k) for k in LIMIT_ORDER}
    first = next((c["limit"] for c in chunks if c["limit"]), None)
    lim = np.asarray(step_limit, dtype=float) if step_limit is not None else np.full(n + 1, 1.0 / hz)
    dq = np.abs(np.diff(commanded[:, :n], axis=0))
    from yam_console import rerun  # here, not at the top: rerun.py is the arm's side, this file also runs without one

    return {
        "source": "episode: a dataset demonstration rolled out from the arm's pose",
        "end_effector": arm.end_effector, "hz": hz, "H": Hn, "s": s, "steps": steps, "geoms": len(geoms),
        "chunks": chunks, "measured": mr.r4(commanded), "solid": [geom_poses(q) for q in commanded],
        "grip_measured": mr.r4([grip(q)[:3, 3] for q in commanded]), "camera": None,
        "episode": {
            "q_start": mr.r4(q_start), "limits": limits, "first_limit": first,
            "followed": round(float(followed.mean()), 4),
            "peak_rad_s": round(float(dq.max() * hz), 2) if len(dq) else 0.0,
            "fit_speed": round(rerun.fit_speed(commanded, lim, n), 3),
            "table_z": table_z, "clearance": clearance, "max_reach": max_reach,
        },
    }


def rollout(index: int, q_start: np.ndarray, end_effector: str = "umi_phone_plate_20deg", start: str = "arm",
            root: Optional[Path] = None, step_limit: Optional[np.ndarray] = None, save: bool = True) -> dict:
    """Roll episode ``index`` of the dataset out from ``q_start`` and write runs/rollouts/<id>.json. Returns the run's
    summary (the row the Policy tab lists). ``start``: where q_start came from, "arm" or "model", for the row's note.

    Raises ValueError / FileNotFoundError / ImportError with a sentence the console can show.
    """
    root = Path(root or DATASET)
    d = _read(root)
    if index not in d["episodes"]:
        raise ValueError(f"{root.name} has no episode {index}")
    if d["tcp"] is None:
        raise ValueError(f"{root.name}/meta/iphumi.json has no tcp_pose_in_arkit_frame: not an iPhUMI training dataset")
    T, widths = d["episodes"][index]
    with _lock:
        if end_effector not in _arms:
            _arms[end_effector] = kc.load_arm(end_effector=end_effector)  # its own model: the session's is the UI's
        out = build(_arms[end_effector], q_start, T, widths, np.array(d["tcp"], dtype=float), d["hz"], step_limit=step_limit)
    created = datetime.now().astimezone()
    rid = f"ep{index:03d}-{created.strftime('%Y-%m-%dT%H-%M-%S')}"
    e = out["episode"]
    e.update({"dataset": root.name, "index": index, "name": d["names"].get(index, ""), "start": start})
    note = f"episode {index} from the {'arm' if start == 'arm' else 'model'}'s pose"
    summary = mr.summarise(rid, out["chunks"], np.asarray(out["grip_measured"]), out["H"], out["s"], out["hz"], out["steps"],
                           created.isoformat(timespec="seconds"), f"{root.name} episode {index:03d}", end_effector, note, 0, "0")
    # A chunk's ik_ok is "followed": count as IK failures only the actions a chunk stopped at IK left unfollowed.
    summary.update({"kind": "episode", "episode": index, "limits": e["limits"], "followed": e["followed"],
                    "peak_rad_s": e["peak_rad_s"], "fit_speed": e["fit_speed"],
                    "ik_failed": int(sum(sum(not ok for ok in c["ik_ok"]) for c in out["chunks"]
                                         if c["limit"] and c["limit"]["kind"] == "ik"))})
    out = {"summary": summary, **out}
    if save:
        mr.ROLLOUTS.mkdir(parents=True, exist_ok=True)
        (mr.ROLLOUTS / f"{rid}.json").write_text(json.dumps(out, separators=(",", ":")))
        mr.write_index()
    return summary


def describe(summary: dict) -> str:
    """One line on how a rollout went: for the terminal, and the console's event log."""
    lim = summary["limits"]
    stopped = ", ".join(f"{lim[k]} by the {k} limit" if k != "ik" else f"{lim[k]} by IK" for k in LIMIT_ORDER if lim[k])
    return (f"{summary['id']}: {summary['chunks']} chunks over {summary['duration_s']:.1f} s, "
            f"{summary['followed'] * 100:.0f}% of the demonstration followed"
            + (f" (chunks stopped: {stopped})" if stopped else "")
            + f"; fastest joint {summary['peak_rad_s']:.1f} rad/s, fit speed {summary['fit_speed']:.2f}")


def main() -> None:
    global DATASET
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", default=str(DATASET), help="LeRobot dataset folder")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="every episode: number, length, recording")
    r = sub.add_parser("rollout", help="roll one episode out from a joint pose into runs/rollouts/")
    r.add_argument("episode", type=int)
    r.add_argument("--start-q", default="home", help="'home' or six comma-separated arm joints in rad")
    r.add_argument("--end-effector", default="umi_phone_plate_20deg")
    a = p.parse_args()
    DATASET = Path(a.episodes)
    if a.cmd == "list":
        out = listing()
        if out["error"]:
            sys.exit(out["error"])
        for e in out["episodes"]:
            print(f"{e['index']:4d}  {e['duration_s']:5.1f} s  {e['name']}")
        return
    arm = kc.load_arm(end_effector=a.end_effector)
    q = kc.home_q(arm) if a.start_q == "home" else np.array([float(v) for v in a.start_q.split(",")])
    print(describe(rollout(a.episode, q, a.end_effector, "model")))


if __name__ == "__main__":
    main()
