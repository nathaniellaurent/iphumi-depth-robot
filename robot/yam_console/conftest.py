"""Keep tests from writing into the real console event log (logs/console-*.log)."""

import pytest

from yam_console import eventlog


@pytest.fixture(autouse=True)
def _event_log_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(eventlog, "LOG_DIR", tmp_path / "logs")
