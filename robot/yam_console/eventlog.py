"""The console's event log on the Mac: logs/console-<UTC date>.log in the repo.

It records what the console saw and did: the bridge's status and CAN link changes (Bridge tab), every Arm tab
message (arm, stop, sends, refusals, failures), and the bridge going quiet or reporting a fault. Line it up with
the bridge's own run logs (logs/bridge-<UTC time>.log) by the UTC timestamps.

Every write is flushed and fsynced. A failure to log is swallowed: logging must never break the console.
The newest entries are also kept in memory (``recent``) for the console's Activity drawer.
"""

from __future__ import annotations

import os
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

LOG_DIR = Path(os.environ.get("YAM_CONSOLE_LOG_DIR", Path(__file__).resolve().parent.parent / "logs"))
_lock = threading.Lock()
KEEP = 300  # entries kept in memory for the Activity drawer
_recent: deque = deque(maxlen=KEEP)
_seq = 0


def path_for(now: Optional[datetime] = None) -> Path:
    now = now or datetime.now(timezone.utc)
    return LOG_DIR / f"console-{now:%Y%m%d}.log"


def log(source: str, text: str, level: str = "info") -> None:
    global _seq
    now = datetime.now(timezone.utc)
    line = f"{now:%Y-%m-%dT%H:%M:%S.%f}"[:-3] + f"Z {level.upper():5s} [{source}] {' '.join(str(text).split())}\n"
    with _lock:
        _seq += 1
        # Multi-line text (command output) is kept whole in memory; the file gets it on one line.
        _recent.append({"seq": _seq, "t": now.isoformat(timespec="milliseconds"), "source": source,
                        "level": level, "text": str(text)})
    try:
        with _lock:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(path_for(now), "a") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
    except OSError:
        pass


def recent(n: int = 150) -> tuple:
    """(sequence number of the newest entry, the newest ``n`` entries, oldest first)."""
    with _lock:
        return _seq, list(_recent)[-n:]


class Changes:
    """Remembers the last value per key, so a poll loop logs only what changed."""

    def __init__(self):
        self._last: dict = {}

    def changed(self, key, value) -> bool:
        if key in self._last and self._last[key] == value:
            return False
        self._last[key] = value
        return True

    def new_items(self, key, items) -> list:
        """Items not seen under key before (kernel log lines, problems), in order."""
        seen = self._last.setdefault(key, set())
        fresh = [i for i in items if i not in seen]
        seen.update(fresh)
        return fresh
