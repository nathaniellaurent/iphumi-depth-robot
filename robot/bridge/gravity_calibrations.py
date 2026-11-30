"""Saved gravity calibrations (the console's Arm tab runs gravity_check.calibrate) and what the next bridge start uses.

Everything lives in the repo's calibration/ folder, which git ignores:

    phone-mass-<UTC time>-<label>.json
                      one finished calibration: its label, the end effector, the phone on or off and its mass, the
                      gravity factors in force, the table height, the date, the verdict, the sag left and the
                      friction, and any gravity factors it suggests
    next_start.json   the calibration marked current, and gravity factors saved for the next start (in place of
                      the current calibration's own); macctl's Start passes them to the bridge
    console.json      the calibration panel's fields: table height and label

Only files named like these are read or written here.

Needs only the standard library: macctl imports it.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

DIR = Path(__file__).resolve().parent.parent / "calibration"
PREFIX = "phone-mass-"
NEXT_START = "next_start.json"
PREFS = "console.json"


def _folder(folder: Optional[Path]) -> Path:
    return Path(folder) if folder is not None else DIR


def _read(path: Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def save(record: dict, folder: Optional[Path] = None) -> str:
    """Write one calibration; returns its file name. ``record["date"]`` is set here if missing."""
    record = dict(record)
    now = datetime.now(timezone.utc)
    record.setdefault("date", now.astimezone().isoformat(timespec="seconds"))
    slug = re.sub(r"[^a-z0-9]+", "-", str(record.get("label", "")).lower()).strip("-")[:40] or "calibration"
    name = f"{PREFIX}{now.strftime('%Y%m%d-%H%M%S')}-{slug}.json"
    _write(_folder(folder) / name, record)
    return name


def load(name: str, folder: Optional[Path] = None) -> Optional[dict]:
    """One saved calibration by file name, with "file" added; None if missing or unreadable."""
    if not name or "/" in name or not name.startswith(PREFIX):
        return None
    data = _read(_folder(folder) / name)
    return None if data is None else {**data, "file": name}


def all_saved(folder: Optional[Path] = None) -> List[dict]:
    """Every saved calibration, newest first, each with "file"."""
    d = _folder(folder)
    out = [load(p.name, d) for p in sorted(d.glob(f"{PREFIX}*.json"), reverse=True)]
    return [r for r in out if r is not None]


def next_start(folder: Optional[Path] = None) -> dict:
    """{"file": the calibration marked current or None, "gravity_factor": factors saved for the next start or None,
    "factor_from": the calibration that suggested them}."""
    data = _read(_folder(folder) / NEXT_START) or {}
    return {"file": data.get("file"), "gravity_factor": data.get("gravity_factor"), "factor_from": data.get("factor_from")}


def mark_current(name: Optional[str], folder: Optional[Path] = None) -> None:
    """Make ``name`` the calibration the next start uses (None: none). Factors saved for the next start are dropped:
    the calibration's phone mass was fitted with its own."""
    if name is not None and load(name, folder) is None:
        raise ValueError(f"no saved calibration {name}")
    _write(_folder(folder) / NEXT_START, {"file": name, "gravity_factor": None, "factor_from": None})


def save_start_factors(factors: List[float], from_name: Optional[str], folder: Optional[Path] = None) -> None:
    """Gravity factors for the next start, in place of the current calibration's."""
    factors = [float(v) for v in factors]
    if len(factors) != 6:
        raise ValueError("gravity factors take 6 values, one per arm joint")
    nxt = next_start(folder)
    _write(_folder(folder) / NEXT_START, {"file": nxt["file"], "gravity_factor": factors, "factor_from": from_name})


def start_plan(folder: Optional[Path] = None) -> dict:
    """What the next bridge start will be given: {"args": [...], "label", "date", "phone_kg", "gravity_factor",
    "factor_from", "problem"}. With nothing marked, args is [] and the bridge starts with its own defaults."""
    nxt = next_start(folder)
    out = {"args": [], "file": nxt["file"], "label": None, "date": None, "phone_kg": None, "gravity_factor": None,
           "factor_from": None, "problem": ""}
    cal = load(nxt["file"], folder) if nxt["file"] else None
    if nxt["file"] and cal is None:
        out["problem"] = f"the calibration marked current ({nxt['file']}) is missing or unreadable"
    factors = nxt["gravity_factor"]
    if factors is not None:
        out["factor_from"] = nxt["factor_from"] or "saved for the next start"
    elif cal is not None:
        factors = cal.get("gravity_factor")
    if cal is not None:
        out.update(label=cal.get("label"), date=cal.get("date"))
        if cal.get("phone_kg") is not None:
            out["phone_kg"] = float(cal["phone_kg"])
            out["args"] += ["--phone-kg", f"{out['phone_kg']:.3f}"]
    if factors is not None and len(factors) == 6:
        out["gravity_factor"] = [float(v) for v in factors]
        out["args"] += ["--gravity-factor", ",".join(f"{v:g}" for v in out["gravity_factor"])]
    return out


def prefs(folder: Optional[Path] = None) -> dict:
    return _read(_folder(folder) / PREFS) or {}


def set_pref(key: str, value, folder: Optional[Path] = None) -> None:
    p = prefs(folder)
    p[key] = value
    _write(_folder(folder) / PREFS, p)
