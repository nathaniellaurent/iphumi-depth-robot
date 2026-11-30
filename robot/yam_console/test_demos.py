"""The demonstration library (demos.py): finding IphUMI recordings, importing one, renaming runs."""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from yam_console import demos, mock_rollout, replay


@pytest.fixture
def lib(tmp_path, monkeypatch):
    """runs/ in a temp folder, so the tests never touch the real library."""
    runs = tmp_path / "runs"
    monkeypatch.setattr(demos, "UMI", runs / "umi")
    monkeypatch.setattr(demos, "ROLLOUTS", runs / "rollouts")
    monkeypatch.setattr(mock_rollout, "ROLLOUTS", runs / "rollouts")
    monkeypatch.setattr(replay, "FRAME_CACHE", runs / "frames")
    return tmp_path


def _recording(root, name="2026-11-10T23-43-02.126Z_72561_11-4---test_demonstration_right", kind="demonstration", n=90):
    """A small IphUMI recording: the phone moving 15 cm sideways over 1.5 s at 60 Hz, level, camera forward."""
    folder = root / "Downloads" / name
    folder.mkdir(parents=True)
    t0 = datetime(2026, 11, 10, 23, 43, 2, tzinfo=timezone.utc)
    poses = []
    for i in range(n):
        T = np.eye(4)
        T[0, 3] = 0.15 * i / (n - 1)
        poses.append(T.tolist())  # row-major 4x4, as the IphUMI app writes them
    meta = {"type": kind, "sessionName": "11-4---test", "side": "right", "deviceName": "iPhone 13 Pro",
            "gripperID": "fastumi-iph13pro", "hasDepth": True, "hasUltrawideRGB": True, "isErrorCorrection": False,
            "recordingStartTime": "2026-11-10T23:43:02.126Z", "frameCount": n, "poseTransforms": poses,
            "poseTimes": [(t0 + timedelta(seconds=i / 60)).isoformat().replace("+00:00", "Z") for i in range(n)]}
    (folder / f"{name}.json").write_text(json.dumps(meta))
    (folder / f"{name}_rgb.mp4").write_bytes(b"")
    return folder


def test_scan_lists_demonstrations_not_yet_imported(lib):
    _recording(lib)
    _recording(lib, "2026-11-10T23-42-11.806Z_94159_11-4---test_grippercalibration_right", kind="grippercalibration")
    (lib / "Downloads" / "not-a-recording").mkdir()
    found = demos.scan([lib / "Downloads"])
    assert [c["name"] for c in found] == ["2026-11-10T23-43-02.126Z_72561_11-4---test_demonstration_right"]
    assert found[0]["session"] == "11-4---test" and found[0]["side"] == "right" and found[0]["frames"] == 90


def test_import_copies_the_recording_and_writes_a_playable_run(lib):
    src = _recording(lib)
    rid = demos.import_recording(src, log=lambda *_: None)
    name = src.name
    assert rid == f"umi-{name}"
    assert (demos.UMI / name / f"{name}.json").is_file()  # copied: the library no longer needs ~/Downloads
    run = json.loads((demos.ROLLOUTS / f"{rid}.json").read_text())
    s = run["summary"]
    assert s["kind"] == "umi" and s["demo"] == name and s["note"] == "11-4---test · right"
    assert s["steps"] == len(run["grip_measured"]) == len(run["grip_pose"]) == 30  # 1.5 s at 20 Hz
    assert run["chunks"] == [] and run["measured"] == [] and run["segments"][0]["kind"] == "umi"
    # Set down rigidly: the path keeps its 15 cm length, wherever it was put.
    p = np.asarray(run["grip_measured"])
    assert np.linalg.norm(p[-1] - p[0]) == pytest.approx(0.15 * 29 / 29.5, abs=0.01)
    assert s["reachable"] == 1.0
    index = json.loads((demos.ROLLOUTS / "index.json").read_text())
    assert [r["id"] for r in index] == [rid]
    assert demos.scan([lib / "Downloads"]) == []  # imported: no longer offered


def test_titles_are_kept_trimmed_and_survive_a_rebuild(lib):
    src = _recording(lib)
    rid = demos.import_recording(src, log=lambda *_: None)
    demos.set_title(rid, "  pick the   red cup  ")
    index = json.loads((demos.ROLLOUTS / "index.json").read_text())
    assert index[0]["title"] == "pick the red cup"
    demos.build_run(demos.UMI / src.name, log=lambda *_: None)
    assert json.loads((demos.ROLLOUTS / f"{rid}.json").read_text())["summary"]["title"] == "pick the red cup"
    demos.set_title(rid, "")
    assert json.loads((demos.ROLLOUTS / "index.json").read_text())[0]["title"] == ""


def test_set_title_refuses_paths_and_unknown_runs(lib):
    with pytest.raises(ValueError):
        demos.set_title("../etc/passwd", "x")
    with pytest.raises(FileNotFoundError):
        demos.set_title("demo-nope", "x")


@pytest.fixture
def trash(lib, monkeypatch):
    monkeypatch.setattr(demos, "TRASH", lib / "runs" / "trash")
    return lib


def test_delete_moves_a_umi_run_to_the_trash_and_restore_puts_it_back(trash):
    src = _recording(trash)
    rid = demos.import_recording(src, log=lambda *_: None)
    frames = replay.FRAME_CACHE / src.name
    frames.mkdir(parents=True, exist_ok=True)
    (frames / "00000.jpg").write_bytes(b"jpg")
    demos.set_title(rid, "kept through the trash")
    out = demos.delete_run(rid)
    entry = demos.TRASH / out["trash"]
    assert not (demos.ROLLOUTS / f"{rid}.json").exists() and not (demos.UMI / src.name).exists() and not frames.exists()
    assert {name for _, name in out["moved"]} == {"run.json", "frames", "umi"} and (entry / "trash.json").is_file()
    assert json.loads((demos.ROLLOUTS / "index.json").read_text()) == []
    assert [c["name"] for c in demos.scan([trash / "Downloads"])] == [src.name]  # offered for import again
    assert demos.restore(out["trash"]) == rid
    assert not entry.exists() and (frames / "00000.jpg").is_file() and (demos.UMI / src.name).is_dir()
    assert json.loads((demos.ROLLOUTS / "index.json").read_text())[0]["title"] == "kept through the trash"


def test_delete_keeps_camera_frames_another_run_still_shows(trash):
    src = _recording(trash)
    rid = demos.import_recording(src, log=lambda *_: None)
    frames = replay.FRAME_CACHE / src.name
    frames.mkdir(parents=True, exist_ok=True)
    mock = {"summary": {"id": "2026-11-18T00-03-17", "kind": "mock", "demo": src.name, "created": "2026-11-18T00:03:17"}}
    (demos.ROLLOUTS / "2026-11-18T00-03-17.json").write_text(json.dumps(mock))
    out = demos.delete_run(rid)
    assert frames.is_dir() and {name for _, name in out["moved"]} == {"run.json", "umi"}


def test_delete_refuses_bad_ids_and_restore_never_overwrites(trash):
    with pytest.raises(ValueError):
        demos.delete_run("../index")
    with pytest.raises(FileNotFoundError):
        demos.delete_run("demo-nope")
    src = _recording(trash)
    rid = demos.import_recording(src, log=lambda *_: None)
    out = demos.delete_run(rid)
    demos.import_recording(src, log=lambda *_: None)  # imported again meanwhile
    with pytest.raises(FileExistsError):
        demos.restore(out["trash"])
    assert (demos.TRASH / out["trash"] / "run.json").is_file()  # nothing half-restored
