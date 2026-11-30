"""Telemetry round trip: bridge/telemetry_client.py -> TelemetryHub -> MCAP file, read back.

    .venv-i2rt/bin/python -m pytest yam_console/test_telemetry.py -q
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bridge"))
from telemetry_client import Telemetry, encode_jpeg  # noqa: E402

from yam_console.telemetry import TelemetryHub  # noqa: E402

PORT = 11593


def _wait(cond, timeout=10.0):
    t0 = time.monotonic()
    while not cond():
        assert time.monotonic() - t0 < timeout, "timed out"
        time.sleep(0.02)


def test_client_never_blocks_without_a_console():
    tel = Telemetry(f"127.0.0.1:{PORT + 1}")  # nothing listens here
    t0 = time.monotonic()
    for i in range(50):
        tel.frame("cam", i, b"\xff\xd8 not really a jpeg")
        tel.chunk(i, i, 0.0, 0.0, 0.1, 50.0, 25, np.zeros((50, 7)))
    assert time.monotonic() - t0 < 0.1
    tel.close()


def test_round_trip_and_recording(tmp_path):
    hub = TelemetryHub(PORT, runs_dir=str(tmp_path))
    assert hub.listening, hub.error
    path = hub.start_recording()
    tel = Telemetry(f"127.0.0.1:{PORT}", source="test")
    rgb = np.zeros((360, 640, 3), np.uint8)
    rgb[:, :320] = (200, 40, 40)
    jpeg = encode_jpeg(rgb, max_width=320)
    assert jpeg[1:] == (320, 180)
    tel.frame("iphone", 7, jpeg)
    poses = np.tile(np.eye(4), (50, 1, 1))
    poses[:, 0, 3] = np.linspace(0.3, 0.4, 50)
    t = time.monotonic()
    ik_ok = np.ones(50, bool)
    ik_ok[-3:] = False
    tel.chunk(3, 7, t - 0.5, t - 0.45, t, 50.0, 25, np.ones((50, 7)) * 0.1, poses=poses, ik_ok=ik_ok,
              actions=np.zeros((50, 10)),
              submit={"accepted": True, "delay": np.int64(24)}, prev_id=2)
    _wait(lambda: hub.snapshot().chunk_count == 1 and "iphone" in hub.snapshot().frames)

    snap = hub.snapshot()
    f = snap.frames["iphone"]
    assert f.obs_step == 7 and f.width == 320 and f.jpeg[:2] == b"\xff\xd8"
    c = snap.chunks[-1]
    assert (c.id, c.prev_id, c.obs_step, c.H, c.s, c.delay, c.source) == (3, 2, 7, 50, 25, 24, "test")
    assert c.poses.shape == (50, 4, 4) and c.actions.shape == (50, 10) and abs(c.infer_s - 0.45) < 1e-6
    assert c.ik_ok.sum() == 47

    _wait(lambda: hub.snapshot().recorded >= 3)
    assert hub.stop_recording() == path
    hub.close()
    tel.close()

    from mcap.reader import make_reader

    with open(path, "rb") as fh:
        reader = make_reader(fh)
        topics = {}
        for schema, channel, message in reader.iter_messages():
            topics.setdefault(channel.topic, []).append((schema.name, json.loads(message.data)))
    assert set(topics) == {"/camera/iphone", "/camera/iphone/meta", "/policy/chunk"}
    assert topics["/camera/iphone"][0][0] == "foxglove.CompressedImage"
    chunk = topics["/policy/chunk"][0][1]
    assert chunk["d"] == 24 and len(chunk["joints"]) == 50 and len(chunk["poses"][0]) == 4
    assert chunk["ik_ok"][-1] is False and len(chunk["actions"][0]) == 10


def test_chunk_limit_reaches_the_snapshot(tmp_path):
    """A limit the policy runner reports with a chunk (the table, say) is kept for the console's banner."""
    hub = TelemetryHub(PORT + 2, runs_dir=str(tmp_path))
    assert hub.listening, hub.error
    tel = Telemetry(f"127.0.0.1:{PORT + 2}", source="test")
    tel.chunk(1, 10, 0.0, 0.0, 0.1, 20.0, 8, np.zeros((32, 7)))
    _wait(lambda: hub.snapshot().chunk_count == 1)
    assert hub.snapshot().limit is None and hub.snapshot().chunks[-1].limit is None
    tel.chunk(2, 18, 0.4, 0.4, 0.5, 20.0, 8, np.zeros((32, 7)),
              limit={"kind": "table", "row": np.int64(12), "text": "Table limit: row 12", "held_mm": np.float64(5.2)})
    _wait(lambda: hub.snapshot().chunk_count == 2)
    snap = hub.snapshot()
    assert snap.limit == {"kind": "table", "row": 12, "text": "Table limit: row 12", "held_mm": 5.2, "source": "test", "chunk": 2}
    assert snap.limit_count == 1 and time.monotonic() - snap.limit_t < 5.0
    json.dumps(snap.limit)  # plain values: the session sends it to the browser as JSON
    tel.chunk(3, 26, 0.8, 0.8, 0.9, 20.0, 8, np.zeros((32, 7)))  # the next chunk is clear: the last limit is kept
    _wait(lambda: hub.snapshot().chunk_count == 3)
    assert hub.snapshot().chunks[-1].limit is None and hub.snapshot().limit["chunk"] == 2
    tel.close()
    hub.close()
