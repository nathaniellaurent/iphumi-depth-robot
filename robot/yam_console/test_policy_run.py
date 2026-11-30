"""The live rollout record of a policy run (policy_run.py): what its background writes read while the run is going."""

import json
from pathlib import Path

from yam_console import kinematics_core as kc
from yam_console import mock_rollout as mr
from yam_console.policy_run import PolicyRunRecord


def _library(tmp_path, index=True):
    """runs/rollouts with one older saved rollout, and its index unless ``index`` is False."""
    rollouts = tmp_path / "rollouts"
    rollouts.mkdir()
    (rollouts / "older.json").write_text(json.dumps({"summary": {"id": "older", "created": "2026-11-01T00:00:00"}}))
    if index:
        mr.write_index(rollouts)
    return rollouts


def _reads(monkeypatch):
    """The names of the files read from here on."""
    names, read = [], Path.read_text

    def read_text(self, *a, **k):
        names.append(self.name)
        return read(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", read_text)
    return names


def test_writes_during_the_run_read_no_other_rollout(tmp_path, monkeypatch):
    """Reading every saved rollout takes seconds once there are many, and the writer thread then holds up the
    policy's inference: while running, only this run's row of the index is replaced."""
    rollouts = _library(tmp_path)
    rec = PolicyRunRecord(kc.load_arm(end_effector="umi_phone_plate_20deg"), 20.0, 32, 8, runs=tmp_path)
    reads = _reads(monkeypatch)
    rec.write()
    rec.write()
    assert "older.json" not in reads
    assert [r["id"] for r in json.loads((rollouts / "index.json").read_text())] == [rec.id, "older"]
    rec.finish()  # the run is over: the whole index is rebuilt
    assert "older.json" in reads
    index = json.loads((rollouts / "index.json").read_text())
    assert [r["id"] for r in index] == [rec.id, "older"] and index[0]["running"] is False


def test_first_write_builds_a_missing_index(tmp_path):
    rollouts = _library(tmp_path, index=False)
    rec = PolicyRunRecord(kc.load_arm(end_effector="umi_phone_plate_20deg"), 20.0, 32, 8, runs=tmp_path)
    rec.write()
    assert [r["id"] for r in json.loads((rollouts / "index.json").read_text())] == [rec.id, "older"]
