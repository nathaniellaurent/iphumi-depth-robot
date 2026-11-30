"""Fire-and-forget telemetry from the policy runner to the YAM console. Needs only portal + numpy.

    tel = Telemetry("127.0.0.1:11500")                  # the console's --telemetry-port
    tel.frame("iphone", obs_step, encode_jpeg(rgb))      # each camera frame the policy sees
    tel.chunk(chunk_id, obs_step, t_obs, t0, t1, hz, s, joints, submit=res)    # once per inference

Nothing here ever blocks the caller. Each call drops its message into a slot (newest frame per
camera, last few chunks) and returns; a background thread sends the slots to the console. A
console that is missing, slow or restarting only means messages are dropped, never that
inference waits. ``portal.Client.call`` blocks until it is connected, which is why the
sending happens on that thread and not here.

Message contract (the console's ``yam_console/telemetry.py`` reads exactly this):

frame: camera (str), obs_step (bridge step at capture), t_capture (time.monotonic() s),
       jpeg (bytes), width, height
chunk: id, prev_id, obs_step (= the start_step given to submit_chunk), t_obs, t_infer_start,
       t_infer_end (time.monotonic() s), hz, H, s (execution horizon),
       joints [H, 7] (the decoded chunk as submitted: six joints in rad, gripper 0..1),
       actions [H, A] or None (the policy's raw output before decoding; for a UMI policy A = 10:
               position, 6-D rotation relative to the grip frame at step t, and width),
       poses [H, 4, 4] or None (the decoded grip-frame targets in the arm base frame, what IK was asked for),
       ik_ok [H] or None (whether IK reached each pose),
       weights [H] or None (RTC guidance weights), submit (submit_chunk's reply or None), source,
       limit: None, or what cut this chunk short on the policy runner's side, for the console's banner:
              {"kind": "table" | "reach" | "ik", "row": first row not sent as asked, "text": one sentence, ...}
"""

import threading
import time
from collections import deque

import numpy as np
import portal

try:  # portal 3.7.3's client spins a CPU core between messages (portal_fix.py); patch it before any client exists
    from portal_fix import apply as _fix_portal
except ImportError:  # imported from somewhere without bridge/ on the path
    from bridge.portal_fix import apply as _fix_portal
_fix_portal()

DEFAULT_PORT = 11500
MAX_QUEUED_CHUNKS = 4


def encode_jpeg(rgb, max_width=480, quality=80):
    """RGB uint8 [h, w, 3] -> (jpeg bytes, width, height), downscaled to max_width. Uses cv2, else Pillow."""
    rgb = np.asarray(rgb)
    h, w = rgb.shape[:2]
    try:
        import cv2

        if w > max_width:
            rgb = cv2.resize(rgb, (max_width, int(round(h * max_width / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        assert ok
        data = buf.tobytes()
    except ImportError:
        import io

        from PIL import Image

        img = Image.fromarray(rgb)
        if w > max_width:
            img = img.resize((max_width, int(round(h * max_width / w))))
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=quality)
        data = out.getvalue()
    h2, w2 = (int(round(h * max_width / w)), max_width) if w > max_width else (h, w)
    return data, w2, h2


class Telemetry:
    def __init__(self, addr=f"127.0.0.1:{DEFAULT_PORT}", source="policy"):
        host, _, port = str(addr).partition(":")
        self.addr = f"{host or '127.0.0.1'}:{port or DEFAULT_PORT}"
        self.source = source
        self.sent = 0
        self.dropped = 0
        self._frames = {}  # camera -> newest frame message not yet sent
        self._chunks = deque(maxlen=MAX_QUEUED_CHUNKS)
        self._cv = threading.Condition()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="Telemetry", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- calls

    def frame(self, camera, obs_step, jpeg, width=0, height=0, t_capture=None):
        """jpeg: bytes, or a (bytes, width, height) tuple from encode_jpeg."""
        if isinstance(jpeg, tuple):
            jpeg, width, height = jpeg
        msg = {"camera": str(camera), "obs_step": int(obs_step), "jpeg": bytes(jpeg), "width": int(width),
               "height": int(height), "t_capture": time.monotonic() if t_capture is None else float(t_capture)}
        with self._cv:
            if camera in self._frames:
                self.dropped += 1
            self._frames[camera] = msg
            self._cv.notify()

    def chunk(self, chunk_id, obs_step, t_obs, t_infer_start, t_infer_end, hz, s, joints,
              poses=None, actions=None, ik_ok=None, weights=None, submit=None, prev_id=None, limit=None):
        joints = np.asarray(joints, dtype=np.float64)
        msg = {
            "id": int(chunk_id), "prev_id": None if prev_id is None else int(prev_id), "obs_step": int(obs_step),
            "t_obs": float(t_obs), "t_infer_start": float(t_infer_start), "t_infer_end": float(t_infer_end),
            "hz": float(hz), "H": int(len(joints)), "s": int(s), "joints": joints,
            "actions": None if actions is None else np.asarray(actions, dtype=np.float64),
            "poses": None if poses is None else np.asarray(poses, dtype=np.float64),
            "ik_ok": None if ik_ok is None else np.asarray(ik_ok, dtype=bool),
            "weights": None if weights is None else np.asarray(weights, dtype=np.float64),
            "submit": _plain(submit), "source": self.source, "limit": _plain(limit),
        }
        with self._cv:
            if len(self._chunks) == self._chunks.maxlen:
                self.dropped += 1
            self._chunks.append(msg)
            self._cv.notify()

    def close(self):
        with self._cv:
            self._closed = True
            self._cv.notify()

    # --------------------------------------------------------------- sender

    def _run(self):
        client = portal.Client(self.addr, name="Telemetry", logging=False)
        while True:
            with self._cv:
                while not (self._closed or self._frames or self._chunks):
                    self._cv.wait()
                if self._closed:
                    break
                # Chunks first: they are rarer and the console needs every one it can get.
                if self._chunks:
                    method, msg = "chunk", self._chunks.popleft()
                else:
                    camera = next(iter(self._frames))
                    method, msg = "frame", self._frames.pop(camera)
            try:
                client.call(method, msg).result(timeout=2.0)
                self.sent += 1
            except Exception:
                self.dropped += 1
                time.sleep(0.2)  # the console is gone or busy; let the slots refill with newer messages
        client.close()


def _plain(d):
    """submit_chunk's reply with numpy scalars made plain, so it survives JSON in the recorder."""
    if d is None:
        return None
    out = {}
    for k, v in dict(d).items():
        if isinstance(v, np.generic):
            v = v.item()
        elif isinstance(v, np.ndarray):
            v = v.tolist()
        out[str(k)] = v
    return out
