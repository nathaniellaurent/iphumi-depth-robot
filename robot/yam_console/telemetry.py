"""The console's end of the policy telemetry feed: a portal server, ring buffers and the MCAP recorder.

The policy runner pushes camera frames and action chunks with ``bridge/telemetry_client.py``
(the message contract is in that file's docstring). ``TelemetryHub`` keeps only what the UI
draws: the newest frame per camera and the last few chunks. Everything, when recording, also
goes to one MCAP file per run.

MCAP is an open log format for robotics (it is ROS 2's default bag format): one file holds
many timestamped channels, each with its own schema, chunked, compressed and indexed so a
player can seek. Every channel here is JSON, and camera frames use Foxglove's
``foxglove.CompressedImage`` schema, so a run also opens in Foxglove with no conversion.

Times: policy-side times are ``time.monotonic()`` seconds on the Mac. MCAP log times are
wall-clock nanoseconds, converted with one offset taken when the hub starts.
"""

from __future__ import annotations

import base64
import json
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import portal

DEFAULT_PORT = 11500
KEEP_CHUNKS = 4
RECORD_QUEUE = 2000  # messages waiting for the writer; past this the recorder drops and counts

_IMAGE_SCHEMA = {
    "title": "foxglove.CompressedImage",
    "type": "object",
    "properties": {
        "timestamp": {"type": "object", "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}},
        "frame_id": {"type": "string"},
        "data": {"type": "string", "contentEncoding": "base64"},
        "format": {"type": "string"},
    },
}
_CHUNK_SCHEMA = {"title": "yam.ActionChunk", "type": "object"}
_STATE_SCHEMA = {"title": "yam.BridgeState", "type": "object"}


@dataclass
class Frame:
    camera: str
    obs_step: int
    t_capture: float
    t_recv: float
    jpeg: bytes
    width: int
    height: int


@dataclass
class Chunk:
    """One inference: what the policy produced, how it was decoded, and when. ``joints`` are in bridge units."""

    id: int
    obs_step: int
    t_obs: float
    t_infer_start: float
    t_infer_end: float
    t_recv: float
    hz: float
    s: int
    joints: np.ndarray  # [H, 7] the decoded chunk as submitted
    actions: Optional[np.ndarray] = None  # [H, A] raw policy output (UMI: relative pose + width, A = 10)
    poses: Optional[np.ndarray] = None  # [H, 4, 4] decoded grip-frame targets, what IK was asked for
    ik_ok: Optional[np.ndarray] = None  # [H] IK reached the pose
    weights: Optional[np.ndarray] = None  # [H]
    submit: Optional[dict] = None
    prev_id: Optional[int] = None
    source: str = ""
    limit: Optional[dict] = None  # what cut the chunk short on the runner's side: {"kind", "row", "text", ...}

    @property
    def H(self) -> int:
        return len(self.joints)

    @property
    def infer_s(self) -> float:
        return self.t_infer_end - self.t_infer_start

    @property
    def delay(self) -> int:
        """d: steps that went by between the observation and the chunk landing at the bridge."""
        if self.submit and "delay" in self.submit and self.submit.get("accepted", True):
            return int(self.submit["delay"])
        return int(np.ceil((self.t_infer_end - self.t_obs) * self.hz))


@dataclass
class CameraStats:
    count: int = 0
    fps: float = 0.0  # exponential average of the arrival rate
    last_recv: float = 0.0
    bytes: int = 0


@dataclass
class HubSnapshot:
    listening: bool
    port: int
    error: str
    frames: Dict[str, Frame]
    cameras: Dict[str, CameraStats]
    chunks: List[Chunk]  # oldest first
    chunk_count: int
    infer_recent: List[float]  # seconds, last 20 inferences
    recording: Optional[str]
    recorded: int
    record_dropped: int
    record_bytes: int
    frame_seq: int  # bumps on every frame, so the UI redraws only when something new came in
    chunk_seq: int
    limit: Optional[dict] = None  # the newest limit a chunk reported (a table, reach or IK limit), if any yet
    limit_t: float = 0.0  # time.monotonic() when it arrived
    limit_count: int = 0  # chunks that reported one since the console started


class Recorder:
    """Writes one MCAP file from a queue on its own thread, so handlers never wait on disk."""

    def __init__(self, path: str, wall_offset: float) -> None:
        from mcap.writer import CompressionType, Writer

        self.path = path
        self.count = 0
        self.dropped = 0
        self._wall = wall_offset
        self._q: "queue.Queue" = queue.Queue(maxsize=RECORD_QUEUE)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._f = open(path, "wb")
        self._w = Writer(self._f, compression=CompressionType.ZSTD)
        self._w.start(profile="", library="yam_console")
        self._schemas: Dict[str, int] = {}
        self._channels: Dict[str, int] = {}
        self._thread = threading.Thread(target=self._run, name="Recorder", daemon=True)
        self._thread.start()

    def put(self, topic: str, schema: dict, t_mono: float, msg: dict) -> None:
        try:
            self._q.put_nowait((topic, schema, t_mono, msg))
        except queue.Full:
            self.dropped += 1

    def size(self) -> int:
        try:
            return os.path.getsize(self.path)
        except OSError:
            return 0

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=5.0)

    def _channel(self, topic: str, schema: dict) -> int:
        if topic not in self._channels:
            name = schema["title"]
            if name not in self._schemas:
                self._schemas[name] = self._w.register_schema(
                    name=name, encoding="jsonschema", data=json.dumps(schema).encode()
                )
            self._channels[topic] = self._w.register_channel(
                topic=topic, message_encoding="json", schema_id=self._schemas[name]
            )
        return self._channels[topic]

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                break
            topic, schema, t_mono, msg = item
            ns = int((t_mono + self._wall) * 1e9)
            self._w.add_message(
                channel_id=self._channel(topic, schema), log_time=ns, publish_time=ns,
                data=json.dumps(msg, default=_json_default).encode(),
            )
            self.count += 1
        self._w.finish()
        self._f.close()


class TelemetryHub:
    def __init__(self, port: int = DEFAULT_PORT, runs_dir: str = "runs") -> None:
        self.port = port
        self.runs_dir = runs_dir
        self._lock = threading.Lock()
        self._frames: Dict[str, Frame] = {}
        self._cameras: Dict[str, CameraStats] = {}
        self._chunks: deque = deque(maxlen=KEEP_CHUNKS)
        self._chunk_count = 0
        self._infer: deque = deque(maxlen=20)
        self._frame_seq = 0
        self._chunk_seq = 0
        self._limit: Optional[dict] = None
        self._limit_t = 0.0
        self._limit_count = 0
        self._recorder: Optional[Recorder] = None
        self._wall = time.time() - time.monotonic()
        self.error = ""
        self.listening = False
        self._server = None
        if port:
            try:
                self._server = portal.Server(port, name="Telemetry", errors=False)
                self._server.bind("frame", self._on_frame)
                self._server.bind("chunk", self._on_chunk)
                self._server.start(block=False)
                self.listening = True
            except Exception as e:  # port taken, most likely: run without telemetry rather than not at all
                self.error = f"telemetry port {port}: {e}"

    # ------------------------------------------------------------- handlers

    def _on_frame(self, msg: dict) -> bool:
        now = time.monotonic()
        f = Frame(
            camera=str(msg["camera"]), obs_step=int(msg["obs_step"]), t_capture=float(msg["t_capture"]),
            t_recv=now, jpeg=bytes(msg["jpeg"]), width=int(msg.get("width", 0)), height=int(msg.get("height", 0)),
        )
        with self._lock:
            stats = self._cameras.setdefault(f.camera, CameraStats())
            if stats.last_recv:
                # Frames that arrive in a burst (a stream starting, a network hiccup) would read as hundreds of fps.
                rate = 1.0 / max(now - stats.last_recv, 1.0 / 60.0)
                stats.fps = rate if stats.count < 2 else 0.8 * stats.fps + 0.2 * rate
            stats.count += 1
            stats.last_recv = now
            stats.bytes += len(f.jpeg)
            self._frames[f.camera] = f
            self._frame_seq += 1
            rec = self._recorder
        if rec is not None:
            sec, nsec = divmod(int((f.t_capture + self._wall) * 1e9), 1_000_000_000)
            rec.put(
                f"/camera/{f.camera}", _IMAGE_SCHEMA, f.t_capture,
                {"timestamp": {"sec": sec, "nsec": nsec}, "frame_id": f.camera, "format": "jpeg",
                 "data": base64.b64encode(f.jpeg).decode("ascii")},
            )
            rec.put(f"/camera/{f.camera}/meta", {"title": "yam.FrameMeta", "type": "object"}, f.t_capture,
                    {"obs_step": f.obs_step, "t_capture": f.t_capture, "t_recv": now, "width": f.width, "height": f.height})
        return True

    def _on_chunk(self, msg: dict) -> bool:
        now = time.monotonic()
        c = Chunk(
            id=int(msg["id"]), obs_step=int(msg["obs_step"]), t_obs=float(msg["t_obs"]),
            t_infer_start=float(msg["t_infer_start"]), t_infer_end=float(msg["t_infer_end"]), t_recv=now,
            hz=float(msg["hz"]), s=int(msg["s"]), joints=np.asarray(msg["joints"], dtype=float),
            actions=None if msg.get("actions") is None else np.asarray(msg["actions"], dtype=float),
            poses=None if msg.get("poses") is None else np.asarray(msg["poses"], dtype=float),
            ik_ok=None if msg.get("ik_ok") is None else np.asarray(msg["ik_ok"], dtype=bool),
            weights=None if msg.get("weights") is None else np.asarray(msg["weights"], dtype=float),
            submit=msg.get("submit"), prev_id=msg.get("prev_id"), source=str(msg.get("source", "")),
            limit=_plain_limit(msg.get("limit")),
        )
        with self._lock:
            self._chunks.append(c)
            self._chunk_count += 1
            self._chunk_seq += 1
            self._infer.append(c.infer_s)
            if c.limit is not None:
                self._limit, self._limit_t = dict(c.limit, source=c.source, chunk=c.id), now
                self._limit_count += 1
            rec = self._recorder
        if rec is not None:
            rec.put("/policy/chunk", _CHUNK_SCHEMA, c.t_infer_end, {
                "id": c.id, "prev_id": c.prev_id, "obs_step": c.obs_step, "t_obs": c.t_obs,
                "t_infer_start": c.t_infer_start, "t_infer_end": c.t_infer_end, "t_recv": c.t_recv, "hz": c.hz,
                "H": c.H, "s": c.s, "d": c.delay, "joints": c.joints, "actions": c.actions, "poses": c.poses, "ik_ok": c.ik_ok, "weights": c.weights,
                "submit": c.submit, "source": c.source, "limit": c.limit,
            })
        return True

    # ------------------------------------------------------------ UI side

    def record_state(self, st) -> None:
        """One bridge state() sample (an ``arm_link.LinkState``), while recording."""
        rec = self._recorder
        if rec is None or not st.connected:
            return
        rec.put("/bridge/state", _STATE_SCHEMA, time.monotonic(), {
            "step": st.step, "armed": st.armed, "joint_pos": st.joint_pos, "target": st.target,
            "rtt_ms": st.rtt_ms,
        })

    def start_recording(self) -> str:
        with self._lock:
            if self._recorder is not None:
                return self._recorder.path
            path = os.path.join(self.runs_dir, time.strftime("%Y-%m-%d_%H-%M-%S") + ".mcap")
            self._recorder = Recorder(path, self._wall)
            return path

    def stop_recording(self) -> Optional[str]:
        with self._lock:
            rec, self._recorder = self._recorder, None
        if rec is None:
            return None
        rec.close()
        return rec.path

    def snapshot(self) -> HubSnapshot:
        with self._lock:
            rec = self._recorder
            return HubSnapshot(
                listening=self.listening, port=self.port, error=self.error, frames=dict(self._frames),
                cameras={k: CameraStats(**vars(v)) for k, v in self._cameras.items()}, chunks=list(self._chunks),
                chunk_count=self._chunk_count, infer_recent=list(self._infer),
                recording=rec.path if rec else None, recorded=rec.count if rec else 0,
                record_dropped=rec.dropped if rec else 0, record_bytes=rec.size() if rec else 0,
                frame_seq=self._frame_seq, chunk_seq=self._chunk_seq,
                limit=self._limit, limit_t=self._limit_t, limit_count=self._limit_count,
            )

    def close(self) -> None:
        self.stop_recording()
        if self._server is not None:
            try:
                self._server.close()
            except Exception:
                pass


def _plain_limit(d) -> Optional[dict]:
    """A chunk's limit report with plain JSON values (portal hands numbers over as numpy scalars)."""
    if not d:
        return None
    return {str(k): v.item() if isinstance(v, np.generic) else v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in dict(d).items()}


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, bytes):
        return base64.b64encode(o).decode("ascii")
    raise TypeError(type(o))
