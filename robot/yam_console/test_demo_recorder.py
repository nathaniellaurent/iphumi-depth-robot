"""Recording a demonstration: steps from the bridge's log without gaps or doubles, frames matched to steps, segments
from pause/resume, and the saved run in the Runs format. Against a fake bridge and hub: no arm, no camera."""

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from yam_console import demo_recorder as dr
from yam_console.arm_link import LinkState


class FakeLink:
    def __init__(self):
        self.step = 100
        self.state = LinkState(connected=True, armed=True, teleop=True, info={"hz": 20.0})

    def snapshot(self):
        self.state.step = self.step
        return self.state

    def bridge_log(self, last_n=0):
        steps = np.arange(max(0, self.step - 40), self.step + 1)
        q = np.stack([np.full(7, 0.01 * k) for k in steps])
        return {"step": steps, "measured": q, "target": q + 0.001, "leader": q + 0.002, "teleop": np.ones(len(steps), bool)}


class FakeHub:
    def __init__(self, link):
        self.link, self.seq = link, 0

    def snapshot(self):
        self.seq += 1
        f = SimpleNamespace(obs_step=self.link.step, t_recv=time.monotonic(), jpeg=b"\xff\xd8jpeg")
        return SimpleNamespace(frame_seq=self.seq, frames={"phone": f})


def model():
    return "umi_phone_plate_20deg", lambda q: ([[0.0] * 7] * 3, np.asarray(q[:3]))


@pytest.fixture
def rec(tmp_path, monkeypatch):
    monkeypatch.setattr(dr, "ROLLOUTS", tmp_path / "rollouts")
    monkeypatch.setattr(dr, "FRAMES", tmp_path / "frames")
    import yam_console.mock_rollout as mr

    monkeypatch.setattr(mr, "ROLLOUTS", tmp_path / "rollouts")
    link = FakeLink()
    r = dr.DemoRecorder(link, FakeHub(link), model)
    yield r, link
    r.close()


def advance(r, link, steps):
    for _ in range(steps):
        link.step += 1
        r._pull_steps()
        r._pull_frame()


def test_records_every_step_once_with_frames(rec):
    r, link = rec
    assert r.start()
    advance(r, link, 30)
    bs = r.rows["bridge_step"]
    assert bs == list(range(101, 131))  # after the start step, none missed, none twice
    live = r.live()
    assert live["recording"] and live["steps"] == 30 and live["camera"]["frame"][-1] == len(r.frames) - 1


def test_pause_leaves_a_gap_and_a_new_segment(rec):
    r, link = rec
    r.start()
    advance(r, link, 10)
    r.pause()
    advance(r, link, 15)  # not recorded
    r.resume()
    advance(r, link, 5)
    assert len(r.rows["bridge_step"]) == 15
    rid = r.stop()
    saved = json.loads((dr.ROLLOUTS / f"{rid}.json").read_text())
    assert saved["kind"] == "demo" and saved["chunks"] == [] and saved["steps"] == 15
    assert [(s["start"], s["end"]) for s in saved["segments"]] == [(0, 10), (10, 15)]
    assert saved["summary"]["segments"] == 2 and len(saved["commanded"]) == 15
    index = json.loads((dr.ROLLOUTS / "index.json").read_text())
    assert index[0]["id"] == rid and index[0]["kind"] == "demo"


def test_nothing_recorded_is_not_saved(rec):
    r, link = rec
    r.start()
    assert r.stop() is None and "no steps" in r.message


class FakeCapture:
    """The camera stream's side of full-resolution recording: writes the frame index as camera_stream.py does."""

    def __init__(self, link):
        self.link, self.folder, self.n, self.closed = link, None, 0, False

    def ready(self):
        return True

    def capture_status(self):
        return {"size": [1920, 1440], "fps": 30.0}

    def record_start(self, rid, folder):
        self.folder = folder
        self.index = open(folder / "full.jsonl", "w")

    def frame(self):  # one captured frame at the bridge's current step
        self.index.write(json.dumps({"i": self.n, "t": time.monotonic(), "step": self.link.step}) + "\n")
        self.index.flush()
        (self.folder / f"{self.n:05d}.jpg").write_bytes(b"\xff\xd8jpeg")
        self.n += 1

    def record_stop(self):
        if self.folder is not None and not self.closed:
            self.index.close()
            (self.folder / "capture.json").write_text(json.dumps(
                {"frames": self.n, "size": [1920, 1440], "fps_measured": 29.5, "codec": "avc1", "done": True}))
            self.closed = True


def test_full_resolution_capture_maps_frames_to_steps(rec):
    r, link = rec
    cap = FakeCapture(link)
    r.capture = cap
    assert r.start() and r._full
    for _ in range(20):  # a 30 fps camera against 20 Hz steps: 3 frames per 2 steps
        link.step += 2
        cap.frame(), cap.frame(), cap.frame()
        r._pull_steps()
        r._pull_index()
    assert len(r.frames) == 60
    rid = r.stop()
    saved = json.loads((dr.ROLLOUTS / f"{rid}.json").read_text())
    cam = saved["camera"]
    assert cam["video"] == "full.mp4" and cam["size"] == [1920, 1440] and cam["fps"] == 29.5
    # each step shows the newest frame captured by it
    steps = saved["bridge_step"]
    obs = [f[0] for f in r.frames]
    for s, i in zip(steps, cam["frame"]):
        assert (obs[i] <= s or i == 0) and (i == len(obs) - 1 or obs[i + 1] > s)  # before the first frame: frame 0


def test_discard_removes_the_frames(rec):
    r, link = rec
    r.capture = FakeCapture(link)
    r.start()
    r.capture.frame()
    folder = dr.FRAMES / r.id
    assert folder.exists()
    r.discard()
    assert not folder.exists() and r.status == "idle"


def test_grip_parts_takes_a_frame_or_a_position():
    T = np.eye(4)
    T[:3, 3] = [0.1, 0.2, 0.3]
    pos, pose = dr.grip_parts(T)
    assert np.allclose(pos, [0.1, 0.2, 0.3]) and pose == [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]
    pos, pose = dr.grip_parts([0.1, 0.2, 0.3])
    assert pose is None and np.allclose(pos, [0.1, 0.2, 0.3])


def test_saved_demo_carries_grip_poses_when_fk_gives_frames(rec):
    r, link = rec
    r.model = lambda: ("umi_phone_plate_20deg", lambda q: ([[0.0] * 7] * 3, np.eye(4)))
    r.start()
    advance(r, link, 5)
    saved = json.loads((dr.ROLLOUTS / f"{r.stop()}.json").read_text())
    assert len(saved["grip_pose"]) == 5 and saved["grip_pose"][0][3:] == [1.0, 0.0, 0.0, 0.0]
