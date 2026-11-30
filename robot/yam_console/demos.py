"""The demonstration library: handheld UMI recordings imported into the repo, beside the teleop demonstrations the
console records, all listed in the console's Demonstrations tab.

    .venv-i2rt/bin/python -m yam_console.demos scan                       # IphUMI recordings in ~/Downloads, not imported
    .venv-i2rt/bin/python -m yam_console.demos import ~/Downloads/<recording folder> [...]
    .venv-i2rt/bin/python -m yam_console.demos rebuild <name>             # remake one run file from runs/umi/<name>
    .venv-i2rt/bin/python -m yam_console.demos title <run id> "pick the red cup, left"

Importing copies the IphUMI folder (poses, RGB and ultrawide video, depth) into runs/umi/<name>/, so the library
does not depend on ~/Downloads, and writes runs/rollouts/umi-<name>.json: a demonstration run the console plays like
a teleop one. Its path is the handheld's grip frame resampled to the action rate (--hz, phase 0) and set down in the
arm's workspace where the arm could follow it (replay.auto_start, the same placement the mock rollouts use). It has
no arm joints: IK of a demonstration is a rollout's job. Camera frames are the recording's own, as 480 px previews in
runs/frames/<name>/ (replay.extract_frames).

Every run file can carry a title (``summary.title``) that the console shows instead of its default name.

Deleting moves a run to runs/trash/<time>_<id>/ (its run file, its camera frames, and for a UMI one its imported
recording), so a deletion can be undone; empty runs/trash/ by hand to free the space.

    .venv-i2rt/bin/python -m yam_console.demos delete <run id>
    .venv-i2rt/bin/python -m yam_console.demos restore <trash folder name>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
UMI = RUNS / "umi"
TRASH = RUNS / "trash"  # deleted runs, kept until removed by hand (restore() puts one back)
ROLLOUTS = RUNS / "rollouts"
SEARCH = [Path.home() / "Downloads"]  # where scan() looks for recordings to import
DEFAULT_END_EFFECTOR = "umi_phone_plate_20deg"
TITLE_MAX = 120


# ------------------------------------------------------------------ finding recordings


def recording_json(folder: Path) -> Optional[Path]:
    """The IphUMI recording .json in ``folder`` (the one beside its _rgb.mp4), or None."""
    if not folder.is_dir():
        return None
    for js in sorted(folder.glob("*.json")):
        if (folder / (js.stem + "_rgb.mp4")).is_file():
            return js
    return None


def read_meta(js: Path) -> dict:
    """The recording's scalar fields (session, side, device, type, start time...), without the per-frame lists."""
    meta = json.loads(js.read_text())
    return {k: v for k, v in meta.items() if not isinstance(v, (list, dict))}


def run_id(name: str) -> str:
    return f"umi-{name}"


def imported(name: str) -> bool:
    return (UMI / name).is_dir() and (ROLLOUTS / f"{run_id(name)}.json").is_file()


def scan(search: Sequence[Path] = SEARCH) -> List[dict]:
    """IphUMI demonstrations in the search folders (one level down) not imported yet, newest first. Gripper
    calibration runs and other non-demonstrations are left out."""
    out = []
    for root in search:
        if not root.is_dir():
            continue
        for folder in root.iterdir():
            js = recording_json(folder)
            if js is None or imported(js.stem):
                continue
            try:
                meta = read_meta(js)
            except (OSError, ValueError):
                continue
            if meta.get("type", "demonstration") != "demonstration":
                continue
            out.append({"name": js.stem, "path": str(folder), "session": meta.get("sessionName", ""),
                        "side": meta.get("side", ""), "frames": meta.get("frameCount"),
                        "recorded": _recorded(js.stem, meta), "error_correction": bool(meta.get("isErrorCorrection")),
                        "mb": round(sum(f.stat().st_size for f in folder.iterdir() if f.is_file()) / 1e6, 1)})
    out.sort(key=lambda c: c["recorded"], reverse=True)
    return out


def _recorded(name: str, meta: dict) -> str:
    """When it was recorded, as a local ISO time: recordingStartTime, else the time at the front of its name."""
    raw = meta.get("recordingStartTime") or ""
    if not raw:
        stamp = name.split("_", 1)[0]  # 2026-11-10T23-43-02.126Z
        try:
            raw = datetime.strptime(stamp, "%Y-%m-%dT%H-%M-%S.%fZ").replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            return ""
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone().isoformat(timespec="seconds")
    except ValueError:
        return ""


# ------------------------------------------------------------------ importing


def import_recording(src: Path, end_effector: str = DEFAULT_END_EFFECTOR, hz: float = 20.0, log=print) -> str:
    """Copy an IphUMI recording into runs/umi/ and write its run file. Returns the run id. Already imported: the
    copy is kept and the run file remade."""
    src = Path(os.path.expanduser(str(src)))
    js = recording_json(src)
    if js is None:
        raise FileNotFoundError(f"{src} is not an IphUMI recording (no <name>.json beside a <name>_rgb.mp4)")
    dest = UMI / js.stem
    if not dest.is_dir():
        log(f"copying {src} -> {_rel(dest)}")
        tmp = dest.with_name(dest.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src, tmp)
        tmp.rename(dest)
    return build_run(dest, end_effector, hz, imported_from=str(src), log=log)


def build_run(folder: Path, end_effector: str = DEFAULT_END_EFFECTOR, hz: float = 20.0, imported_from: str = "",
              log=print) -> str:
    """runs/rollouts/umi-<name>.json from an imported recording folder. Keeps a title given earlier."""
    from yam_console import decode as dc
    from yam_console import handheld as hh
    from yam_console import kinematics_core as kc
    from yam_console import mock_rollout as mr
    from yam_console import replay as rp

    js = recording_json(folder)
    if js is None:
        raise FileNotFoundError(f"no IphUMI recording in {folder}")
    meta = read_meta(js)
    demo = rp.load_demo(str(folder))
    arm = kc.load_arm(end_effector=end_effector)
    t_res, T = rp.resample(demo.times, rp.grip_poses(demo, hh.HANDHELD_FOR[end_effector]), hz, 0.0)
    log(f"{demo.name}: {len(demo.times)} poses over {demo.times[-1]:.1f} s -> {len(T)} steps at {hz:g} Hz; placing it")
    placed, reachable = _place(arm, T, rp, dc, kc)
    steps = len(placed)
    camera = mr.observations(demo, t_res, steps, 0.0)
    if camera is not None:
        camera.update(fps=round(1.0 / float(np.median(np.diff(demo.times))), 1))
    rid = run_id(demo.name)
    old = _read(ROLLOUTS / f"{rid}.json")
    summary = {
        "id": rid, "created": _recorded(demo.name, meta) or datetime.now().astimezone().isoformat(timespec="seconds"),
        "kind": "umi", "demo": demo.name, "end_effector": end_effector,
        "note": " · ".join(x for x in (meta.get("sessionName", ""), meta.get("side", "")) if x),
        "title": (old or {}).get("summary", {}).get("title", ""),
        "phase": 0, "latency_s": "", "hz": hz, "H": 0, "s": 0, "steps": steps, "duration_s": round(steps / hz, 2),
        "chunks": 0, "segments": 1, "frames": max(camera["frame"]) + 1 if camera else 0,
        "infer_ms_median": 0.0, "infer_ms_max": 0.0, "d_max": 0, "late_chunks": 0, "dry_steps": 0, "ik_failed": 0,
        "tracking_mm_median": None, "tracking_mm_max": None,
        "reachable": round(min(1.0, reachable / max(1, steps)), 3),
        "error_correction": bool(meta.get("isErrorCorrection")),
    }
    out = {
        "summary": summary,
        "kind": "demo",
        "source": f"umi: {demo.name}",
        "end_effector": end_effector, "hz": hz, "H": 0, "s": 0, "steps": steps, "geoms": 0, "chunks": [],
        "measured": [], "solid": [],
        "grip_measured": mr.r4(placed[:, :3, 3]),
        "grip_pose": [mr.pose7(G) for G in placed],
        "camera": camera,
        "segments": [{"kind": "umi", "start": 0, "end": steps}],
        "umi": {
            "folder": _rel(folder),
            "imported_from": imported_from or (old or {}).get("umi", {}).get("imported_from", ""),
            "poses": int(len(demo.times)), "pose_hz": camera["fps"] if camera else None,
            "session": meta.get("sessionName", ""), "side": meta.get("side", ""), "device": meta.get("deviceName", ""),
            "gripper": meta.get("gripperID", ""), "depth": bool(meta.get("hasDepth")),
            "ultrawide": bool(meta.get("hasUltrawideRGB")), "reachable_steps": int(reachable),
        },
    }
    ROLLOUTS.mkdir(parents=True, exist_ok=True)
    _write(ROLLOUTS / f"{rid}.json", out)
    mr.write_index()
    log(f"{rid}: {steps} steps ({steps / hz:.1f} s), {summary['frames']} camera frames, "
        f"{reachable}/{steps} steps reachable -> runs/rollouts/{rid}.json")
    return rid


def _place(arm, T: np.ndarray, rp, dc, kc):
    """(the demo's grip poses set down in the arm's base frame, steps the arm can follow from the start): the same
    search, order and scoring as replay.auto_start, which returns the arm's joints instead of the poses."""
    Xi = np.linalg.inv(dc.grip_in_site(arm))
    home = kc.home_q(arm)
    best = (-1, -np.inf, None)
    for x in (0.25, 0.3, 0.35, 0.4, 0.2, 0.45):
        for z in (0.25, 0.15, 0.35, 0.05, 0.45):
            for y in (0.0, -0.1, 0.1):
                P = rp.place_demo(T, 0.0, (x, y, z))
                n, q0 = rp.reachable_prefix(arm, P @ Xi, home)
                score = (n, -np.linalg.norm(q0 - home) if q0 is not None else -np.inf)
                if score > best[:2]:
                    best = (n, score[1], P)
                if n == len(T):
                    return P, n
    return best[2], best[0]


# ------------------------------------------------------------------ titles


def set_title(rid: str, title: str) -> dict:
    """Give a run a title (blank: back to its default name). Returns its new summary."""
    _check_id(rid)
    path = ROLLOUTS / f"{rid}.json"
    run = _read(path)
    if run is None or "summary" not in run:
        raise FileNotFoundError(f"no run {rid}")
    run["summary"]["title"] = " ".join(str(title).split())[:TITLE_MAX]
    _write(path, run)
    from yam_console import mock_rollout as mr

    mr.write_index()
    return run["summary"]


# ------------------------------------------------------------------ deleting


def _frame_folder(run: dict) -> Optional[Path]:
    """The run's camera previews, runs/frames/<folder>: a teleop run's own id, otherwise the demonstration's name."""
    from yam_console import replay as rp

    s = run.get("summary", {})
    name = s.get("id") if s.get("kind") == "demo" else s.get("demo")
    return rp.FRAME_CACHE / name if name else None


def _check_id(rid: str) -> None:
    if not rid or "/" in rid or ".." in rid or rid == "index" or rid.startswith("."):
        raise ValueError(f"bad run id {rid!r}")


def delete_run(rid: str) -> dict:
    """Move a run to runs/trash/: its run file, its camera frames (unless another run shows the same ones, as mock
    rollouts of a UMI demonstration do), and an imported recording's folder. Returns the trash entry's record."""
    _check_id(rid)
    path = ROLLOUTS / f"{rid}.json"
    run = _read(path)
    if run is None:
        raise FileNotFoundError(f"no run {rid}")
    others = [_read(f) or {} for f in ROLLOUTS.glob("*.json") if f.name not in ("index.json", path.name)]
    frames = _frame_folder(run)
    shared = frames is not None and any(_frame_folder(o) == frames for o in others if o.get("summary"))
    moves = [(path, "run.json")]
    if frames is not None and frames.is_dir() and not shared:
        moves.append((frames, "frames"))
    if run.get("summary", {}).get("kind") == "umi" and (UMI / run["summary"]["demo"]).is_dir():
        moves.append((UMI / run["summary"]["demo"], "umi"))
    entry = TRASH / f"{datetime.now().strftime('%Y-%m-%dT%H-%M-%S')}_{rid}"
    entry.mkdir(parents=True)
    record = {"id": rid, "title": run.get("summary", {}).get("title", ""), "deleted": datetime.now().astimezone().isoformat(timespec="seconds"),
              "moved": []}
    for src, name in moves:
        shutil.move(str(src), str(entry / name))
        record["moved"].append([str(src), name])
    (entry / "trash.json").write_text(json.dumps(record, indent=1))
    from yam_console import mock_rollout as mr

    mr.write_index()
    return {**record, "trash": entry.name}


def restore(entry_name: str) -> str:
    """Put a deleted run back where it was. Returns its run id."""
    if not entry_name or "/" in entry_name or ".." in entry_name:
        raise ValueError(f"bad trash entry {entry_name!r}")
    entry = TRASH / entry_name
    record = _read(entry / "trash.json")
    if record is None:
        raise FileNotFoundError(f"nothing in the trash called {entry_name}")
    for src, name in record["moved"]:
        if Path(src).exists():
            raise FileExistsError(f"{_rel(Path(src))} exists again; not overwriting it")
    for src, name in record["moved"]:
        Path(src).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(entry / name), src)
    shutil.rmtree(entry)
    from yam_console import mock_rollout as mr

    mr.write_index()
    return record["id"]


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def _read(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    tmp.replace(path)


# ------------------------------------------------------------------ CLI


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan", help="IphUMI demonstrations in ~/Downloads not imported yet")
    p = sub.add_parser("import", help="copy recordings into runs/umi/ and make their run files")
    p.add_argument("folders", nargs="+")
    p.add_argument("--end-effector", default=DEFAULT_END_EFFECTOR)
    p.add_argument("--hz", type=float, default=20.0)
    p = sub.add_parser("rebuild", help="remake the run file of an imported recording")
    p.add_argument("names", nargs="+")
    p.add_argument("--end-effector", default=DEFAULT_END_EFFECTOR)
    p = sub.add_parser("title", help="give a run a title ('' for its default name)")
    p.add_argument("run")
    p.add_argument("title")
    p = sub.add_parser("delete", help="move a run to runs/trash/")
    p.add_argument("run")
    p = sub.add_parser("restore", help="put a deleted run back (its folder name in runs/trash/)")
    p.add_argument("entry")
    a = ap.parse_args(argv)
    if a.cmd == "scan":
        found = scan()
        for c in found:
            print(f"{c['name']}  {c['session']} {c['side']}  {c['frames']} frames  {c['mb']} MB  {c['path']}")
        print(f"{len(found)} recording{'s' if len(found) != 1 else ''} not imported")
    elif a.cmd == "import":
        for f in a.folders:
            import_recording(Path(f), a.end_effector, a.hz)
    elif a.cmd == "rebuild":
        for n in a.names:
            build_run(UMI / n, a.end_effector)
    elif a.cmd == "delete":
        print(f"moved to runs/trash/{delete_run(a.run)['trash']}")
    elif a.cmd == "restore":
        print(f"restored {restore(a.entry)}")
    else:
        print(json.dumps(set_title(a.run, a.title), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
