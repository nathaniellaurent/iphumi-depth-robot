"""Give unlabelled raw iPhUMI recordings one task label covering the whole recording.

    python scripts/label_raw_demos.py <folder of raw recordings> [--task "put the tape in the bowl"] [--dry-run]

A recording made with the app's label type set to "None" has no task. iPhUMI then puts it in the zarr without a
task segment, and 02_convert.py (one episode per labelled segment) leaves it out of the dataset. This writes the
same four fields the app writes for a predefined task, into each <recording>/<recording>.json:

    "labelType": "Predefined"
    "taskNames": ["<task>"]
    "taskStartTimestamps": ["<time of the first pose>"]
    "taskEndTimestamps": ["<time of the last pose>"]

Only those four values are changed, as text, so every other character of the file stays as the phone wrote it.
Each file is checked before it is written: it must still parse, and everything except the four fields must be
equal to the original. Recordings that already have a label, and gripper calibrations, are left alone.
"""

import argparse
import json
import re
import sys
from pathlib import Path


def relabel(text: str, task: str):
    """(new text, why not) for one recording's json text."""
    old = json.loads(text)
    if old.get("type") != "demonstration":
        return None, "not a demonstration"
    if old.get("labelType") not in (None, "None") or old.get("taskNames"):
        return None, f"already labelled ({old.get('labelType')}: {old.get('taskNames')})"
    times = old.get("poseTimes") or []
    if len(times) < 2:
        return None, "has no pose times"
    values = {
        "labelType": json.dumps("Predefined"),
        "taskNames": json.dumps([task]),
        "taskStartTimestamps": json.dumps([times[0]]),
        "taskEndTimestamps": json.dumps([times[-1]]),
    }
    patterns = {
        "labelType": r'("labelType"\s*:\s*)"None"',
        "taskNames": r'("taskNames"\s*:\s*)\[\s*\]',
        "taskStartTimestamps": r'("taskStartTimestamps"\s*:\s*)\[\s*\]',
        "taskEndTimestamps": r'("taskEndTimestamps"\s*:\s*)\[\s*\]',
    }
    new = text
    for key, pattern in patterns.items():
        new, n = re.subn(pattern, lambda m, v=values[key]: m.group(1) + v, new)
        if n != 1:
            return None, f"expected one empty {key} field, found {n}"
    check = json.loads(new)
    want = dict(old, labelType="Predefined", taskNames=[task], taskStartTimestamps=[times[0]],
                taskEndTimestamps=[times[-1]])
    if check != want:
        return None, "the edited file does not match the original outside the four fields"
    return new, ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", help="folder that holds the raw recording folders")
    p.add_argument("--task", default="put the tape in the bowl")
    p.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    args = p.parse_args()

    recordings = sorted(d for d in Path(args.folder).iterdir() if d.is_dir() and "_demonstration" in d.name)
    if not recordings:
        sys.exit(f"no *_demonstration* folders in {args.folder}")
    done, skipped = 0, {}
    for d in recordings:
        path = d / f"{d.name}.json"
        if not path.exists():
            skipped.setdefault("no json file", []).append(d.name)
            continue
        new, why = relabel(path.read_text(), args.task)
        if new is None:
            skipped.setdefault(why, []).append(d.name)
            continue
        if not args.dry_run:
            path.write_text(new)
        done += 1
    print(f"{'Would label' if args.dry_run else 'Labelled'} {done} of {len(recordings)} recordings with "
          f"\"{args.task}\"")
    for why, names in skipped.items():
        print(f"  left alone, {why}: {len(names)}" + (f" (first: {names[0]})" if names else ""))


if __name__ == "__main__":
    main()
