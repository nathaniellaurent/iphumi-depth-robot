"""Offline frames: presets crop and size as promised, and an export from a recorded video writes every frame a run
uses, with reproducible augmented copies. Needs OpenCV: run in .venv-lerobot (skipped elsewhere)."""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from yam_console import frames, imageproc  # noqa: E402


def test_presets_crop_without_stretching():
    img = np.zeros((1440, 1920, 3), np.uint8)
    img[:, :240] = 255  # a white band on the left, cropped away by a centre square crop
    out = imageproc.preprocess(img, "policy_224")
    assert out.shape == (224, 224, 3) and out.max() == 0
    assert imageproc.preprocess(img, "preview_480").shape == (360, 480, 3)


def test_augment_is_reproducible():
    img = np.random.default_rng(0).integers(0, 255, (96, 96, 3), dtype=np.uint8)
    a = imageproc.augment(img, ["color_jitter", "shift", "blur"], np.random.default_rng(3))
    b = imageproc.augment(img, ["color_jitter", "shift", "blur"], np.random.default_rng(3))
    assert np.array_equal(a, b) and not np.array_equal(a, img)
    with pytest.raises(ValueError):
        imageproc.augment(img, ["nope"], np.random.default_rng())


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(frames, "ROLLOUTS", tmp_path / "rollouts")
    monkeypatch.setattr(frames, "FRAMES", tmp_path / "frames")
    folder = tmp_path / "frames" / "demo-x"
    folder.mkdir(parents=True)
    w = cv2.VideoWriter(str(folder / "full.mp4"), cv2.VideoWriter_fourcc(*"avc1"), 30, (640, 480))
    for i in range(12):
        img = np.full((480, 640, 3), 20 * i, np.uint8)
        w.write(img)
    w.release()
    (tmp_path / "rollouts").mkdir()
    per_step = [0, 0, 1, 3, 3, 5, 8, 11]  # frames used, with repeats and gaps
    (tmp_path / "rollouts" / "demo-x.json").write_text(json.dumps(
        {"hz": 20, "steps": len(per_step), "camera": {"demo": "demo-x", "video": "full.mp4", "size": [640, 480],
                                                       "frame": per_step}}))
    return tmp_path, per_step


def test_export_writes_used_frames_and_augmented_copies(run):
    tmp, per_step = run
    dest = frames.export("demo-x", "act_96", ["color_jitter", "shift"], copies=2, seed=7, out=tmp / "ds")
    meta = json.loads((dest / "meta.json").read_text())
    assert meta["frame"] == per_step and meta["source"] == "full.mp4" and meta["source_size"] == [640, 480]
    assert sorted(int(p.stem) for p in dest.glob("[0-9]*.jpg")) == sorted(set(per_step)) and not meta["missing"]
    img = cv2.imread(str(dest / "00005.jpg"))
    assert img.shape == (96, 96, 3) and abs(int(img.mean()) - 100) < 6  # frame 5 is grey level 100
    first = (dest / "aug-1" / "00008.jpg").read_bytes()
    frames.export("demo-x", "act_96", ["color_jitter", "shift"], copies=2, seed=7, out=tmp / "ds")
    assert (dest / "aug-1" / "00008.jpg").read_bytes() == first  # same seed, same copy


def test_step_frames_follow_the_run(run):
    _, per_step = run
    got = list(frames.step_frames(frames.load_run("demo-x"), "act_96"))
    assert [s for s, _ in got] == list(range(len(per_step)))
    assert abs(int(got[3][1].mean()) - 60) < 6  # step 3 shows frame 3
