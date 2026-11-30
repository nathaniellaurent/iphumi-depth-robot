"""eventlog.py: the console's Mac-side event log."""

import re

from yam_console import eventlog


def _lines():
    return eventlog.path_for().read_text().splitlines()


def test_lines_are_utc_stamped_and_single_line():
    eventlog.log("arm", "Arm refused:\n  CAN link not usable", "error")
    (line,) = _lines()
    assert re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z ERROR \[arm\] Arm refused: CAN link not usable$", line)
