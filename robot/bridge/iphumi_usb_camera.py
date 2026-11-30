"""The iPhUMI app's Deployment screen as a camera: the phone's main camera, streamed over the USB cable.

    cam = IphumiUsbCamera()             # waits for the first frame; RuntimeError says what to check on the phone
    ok, bgr = cam.read()                # the newest frame, BGR uint8 (ok False if the stream has stopped)
    cam.release()

The same app that recorded the demonstrations sends JPEG frames of the main (wide) camera, 4:3, at 960 x 720 ("High")
or 320 x 240 ("Low"), to port 5555 on the phone; pypeertalk reads them through the cable. No Apple account, Wi-Fi or
Continuity Camera is involved: the phone only has to trust this Mac, be unlocked, and show the app's Deployment screen
with Connection Type USB.

The phone sends to ONE program at a time: a second reader takes the stream from the first. So only one of
bridge/camera_stream.py --camera iphumi and bridge/iphumi_rollout.py --camera iphumi can run; the rollout script
shows the same view in the console itself while it runs.

pypeertalk runs in a process of its own (USB_READER) and hands the frames over a pipe. Inside this process it would
hold Python's lock in C++ while it waits for a frame, connects, or shuts down: a thread waiting for frames left a
policy a few percent of the processor (inference 5 s for 0.2 s), and a stream that stopped froze the program. A
separate process can do neither, and can be killed when it is stuck.

pypeertalk has no macOS wheel on PyPI: it is built from its repository (see iPhUMI's python_package/environment.yml).
Needs numpy and OpenCV besides.
"""

from __future__ import annotations

import importlib.util
import os
import struct
import subprocess
import sys
import threading
import time

import numpy as np

# The reader, run as: python -c USB_READER <pipe fd> <port>. Each frame goes to the pipe as a 4-byte little-endian
# length and the JPEG bytes. When the stream goes quiet it leaves with os._exit, without running pypeertalk's
# destructor: that joins a thread which may be blocked reading.
USB_READER = r"""
import os, struct, sys, time
import pypeertalk
out = os.fdopen(int(sys.argv[1]), "wb")
port = int(sys.argv[2])
while True:
    devices = pypeertalk.get_connected_devices()
    if not devices:
        time.sleep(0.5)
        continue
    try:
        client = pypeertalk.PeerTalkClient(devices[0], port, 1)
    except Exception:
        time.sleep(1.0)
        continue
    last = time.monotonic()
    while True:
        msg = client.get_latest_message(1000)
        if msg:
            out.write(struct.pack("<I", len(msg)) + msg)
            out.flush()
            last = time.monotonic()
        elif time.monotonic() - last > 2.0:
            os._exit(3)
"""


class IphumiUsbCamera:
    """read() -> (ok, BGR uint8): the newest frame, waiting for the next one if the newest is older than FRESH_S.
    With ``new_frames_only`` every read() waits for a frame this camera has not returned yet, like a
    cv2.VideoCapture (for a loop that should run once per frame). Safe to read from several threads."""

    PORT = 5555  # the app's main-camera stream (5556 ultrawide, 5557 depth)
    FRESH_S = 0.15
    NEEDS = "pypeertalk"
    READER = [sys.executable, "-u", "-c", USB_READER]
    shared = True  # read() can be called by a second thread (a preview) without taking frames from the first

    def __init__(self, wait: float = 15.0, log=print, new_frames_only: bool = False):
        if self.NEEDS and importlib.util.find_spec(self.NEEDS) is None:
            raise RuntimeError(
                "pypeertalk is not installed in this environment (on macOS it is built from its repository; see "
                "iPhUMI's python_package/environment.yml)")
        import cv2

        self._cv2 = cv2
        self._cond = threading.Condition()
        self._jpeg, self._t, self._seq, self._stop = None, 0.0, 0, False
        self._decoded = (-1, None)  # (seq, BGR) of the last frame decoded, so one frame is never decoded twice
        self._new_only, self._returned = bool(new_frames_only), 0
        self._proc = None
        self._rate = (time.monotonic(), 0, 0.0)  # (since, frames then, frames per second over the last second)
        self.frames = 0
        self.width = self.height = 0
        self._thread = threading.Thread(target=self._run, name="iphumi-usb-camera", daemon=True)
        self._thread.start()
        ok, frame = False, None
        with self._cond:
            got = self._cond.wait_for(lambda: self._jpeg is not None, wait)
        if got:
            ok, frame = self.read()
        if not ok:
            self.release()
            raise RuntimeError(
                f"No frame from the iPhUMI app within {wait:.0f} s{self.MISSING}. On the phone: plugged into this Mac by USB, "
                "unlocked, iPhUMI open on its Deployment screen (the one with the camera's frame rate on it, not "
                "its settings) with Connection Type USB. If the phone asked whether to trust this computer, tap "
                "Trust. If another program is reading the phone (the console's camera, another rollout), stop it: "
                "the phone sends to one program at a time. If it was streaming a moment ago, leave the Deployment "
                "screen and open it again.")
        self._returned = 0  # the frame read above was for the size: a new_frames_only reader gets it again
        log(self._hello())

    MISSING = ""  # added to the no-frame message

    def _hello(self) -> str:
        return (f"Camera: iPhUMI app over USB, {self.width} x {self.height}"
                + ("" if self.width >= 900 else " (the app is on its Low resolution: set RGB resolution to High in "
                                                "its Deployment Settings for 960 x 720)"))

    def _run(self) -> None:
        while not self._stop:
            r, w = os.pipe()
            proc = subprocess.Popen(self.READER + [str(w), str(self.PORT)], pass_fds=[w])
            os.close(w)
            self._proc = proc
            try:
                with os.fdopen(r, "rb") as pipe:
                    while not self._stop:
                        head = pipe.read(4)  # blocks here, with Python's lock released
                        if len(head) < 4:
                            break  # the reader left (the stream went quiet): start another
                        n = struct.unpack("<I", head)[0]
                        data = pipe.read(n)
                        if len(data) < n:
                            break
                        with self._cond:
                            now = time.monotonic()
                            self._jpeg, self._t = data, now
                            self._seq += 1
                            self.frames += 1
                            since, then, _ = self._rate
                            if now - since >= 1.0:
                                self._rate = (now, self.frames, (self.frames - then) / (now - since))
                            self._cond.notify_all()
            finally:
                self._end(proc)
            if not self._stop:
                time.sleep(0.5)

    @staticmethod
    def _end(proc) -> None:
        if proc.poll() is None:
            proc.kill()  # it may be stuck inside pypeertalk: do not ask, end it
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass

    def read(self):
        with self._cond:
            if self._new_only:
                if not self._cond.wait_for(lambda: self._seq > self._returned, 2.0):
                    return False, None
            elif time.monotonic() - self._t > self.FRESH_S:
                seq = self._seq
                if not self._cond.wait_for(lambda: self._seq > seq, 2.0):
                    return False, None  # the stream has stopped: never hand out a stale picture
            seq, jpeg = self._seq, self._jpeg
            self._returned = seq
            if self._decoded[0] == seq:
                return True, self._decoded[1]
        bgr = self._cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), self._cv2.IMREAD_COLOR)
        if bgr is None:
            return False, None
        with self._cond:
            self._decoded = (seq, bgr)
            self.height, self.width = bgr.shape[:2]
        return True, bgr

    def get(self, prop: int) -> float:
        """cv2.VideoCapture.get for the three properties bridge/camera_stream.py asks for."""
        cv2 = self._cv2
        return {cv2.CAP_PROP_FRAME_WIDTH: self.width, cv2.CAP_PROP_FRAME_HEIGHT: self.height,
                cv2.CAP_PROP_FPS: self._rate[2]}.get(prop, 0.0)

    def isOpened(self) -> bool:
        return not self._stop

    def release(self):
        self._stop = True
        proc = self._proc
        if proc is not None:
            self._end(proc)  # the reading thread then sees the pipe close and ends


DEPTH_SHAPES = ((240, 320), (192, 256), (360, 480), (480, 640))  # (rows, columns) the app may send, 4:3
ARKD = struct.Struct("<4sIIQdIIIIffff16fII")  # the ARKit frame info header (iPhUMI's arkit_frame_info.py)


class ARKitFrame:
    """One ARKit frame info message (Capture Source "ARKit": iPhUMI's ARKitStreamer.swift), sent on the depth port
    right after its frame's JPEG on the main port: ARKit's sceneDepth, the intrinsics of that frame, and more."""

    def __init__(self, data: bytes):
        f = ARKD.unpack_from(data)
        magic, version, header, self.frame_index, self.timestamp, img_w, img_h, dw, dh = f[:9]
        if magic != b"ARKD" or version != 1:
            raise ValueError(f"not an ARKit frame info message version 1 ({magic!r}, version {version})")
        self.image_size = (int(img_w), int(img_h))  # ARKit's full color image, which fx, fy, cx, cy refer to
        self.fx, self.fy, self.cx, self.cy = (float(v) for v in f[9:13])
        self.camera_to_world = np.array(f[13:29], dtype=np.float32).reshape(4, 4).T  # sent column by column
        self.tracking_state, has_conf = int(f[29]), int(f[30])
        n = dw * dh
        if len(data) != header + 4 * n + (n if has_conf else 0):
            raise ValueError(f"ARKit frame info of {len(data)} bytes does not match its header")
        self.depth = (np.frombuffer(data, dtype="<f4", count=n, offset=header).reshape(dh, dw).copy() if n else None)

    def intrinsics_at(self, width: int, height: int) -> np.ndarray:
        """fx, fy, cx, cy for the same view resized to width x height, with pixel centres at integer coordinates:
        the convention the training data's intrinsics were scaled with (training/src/iphumi_vla/data/convert.py scale_K)."""
        sx, sy = width / self.image_size[0], height / self.image_size[1]
        return np.array([self.fx * sx, self.fy * sy, (self.cx + 0.5) * sx - 0.5, (self.cy + 0.5) * sy - 0.5],
                        dtype=np.float32)


def decode_depth(data: bytes) -> np.ndarray:
    """The app's depth message -> (rows, columns) float32 metres. It is the raw DepthFloat32 pixel buffer, rows padded
    to bytesPerRow, with no header: the shape is the one of DEPTH_SHAPES whose rows the byte count divides into."""
    n = len(data)
    for h, w in DEPTH_SHAPES:
        if n % h == 0 and 4 * w <= n // h < 4 * w + 256 and (n // h) % 4 == 0:
            rows = np.frombuffer(data, dtype=np.float32).reshape(h, n // h // 4)
            return np.ascontiguousarray(rows[:, :w])
    raise ValueError(f"a depth message of {n} bytes is none of the shapes {DEPTH_SHAPES}")


class IphumiUsbDepth(IphumiUsbCamera):
    """The app's depth stream (port 5557): read() -> (ok, depth float32 metres, rows x columns), the newest map.
    ``age()``: seconds since the newest map arrived.

    Two kinds, told apart by the message itself:
      Capture Source "ARKit": ARKit's sceneDepth (256 x 192, the pipeline the demonstrations were recorded with) in an
        ARKitFrame message, with that frame's intrinsics: ``frame`` is the newest one, ``intrinsics_at(w, h)`` its
        fx, fy, cx, cy for the depth map at w x h. Use this one.
      Capture Source "Camera": AVFoundation's LiDAR depth (320 x 240, filtered), raw floats with no intrinsics
        (``frame`` None): not what the policy was trained on, and on the phone it read objects nearer than about
        0.4 m as farther away than they are.
    The app sends depth only with Depth Capture on in its Deployment Settings, at up to 30 maps a second."""

    PORT = 5557
    FRESH_S = 0.1
    MISSING = " on the depth stream (port 5557): turn depth on in the app's Deployment Settings"
    shared = True

    def read(self):
        with self._cond:
            if time.monotonic() - self._t > self.FRESH_S:
                seq = self._seq
                if not self._cond.wait_for(lambda: self._seq > seq, 2.0):
                    return False, None
            seq, data = self._seq, self._jpeg
            if self._decoded[0] == seq:
                return True, self._decoded[1]
        try:
            if data[:4] == b"ARKD":
                frame = ARKitFrame(data)
                depth = frame.depth
                if depth is None:
                    return False, None  # Depth Capture is off: the header comes with no depth
            else:
                frame, depth = None, decode_depth(data)
        except (ValueError, struct.error):
            return False, None
        with self._cond:
            self._decoded = (seq, depth)
            self.frame = frame
            self.height, self.width = depth.shape
        return True, depth

    frame = None  # the newest ARKitFrame (Capture Source "ARKit"), else None

    def intrinsics_at(self, width: int, height: int):
        """fx, fy, cx, cy of the newest depth map's view at width x height, or None if the app sent none."""
        f = self.frame
        return None if f is None else f.intrinsics_at(width, height)

    def age(self) -> float:
        return time.monotonic() - self._t

    def _hello(self) -> str:
        if self.frame is not None:
            K = self.intrinsics_at(self.width, self.height)
            return (f"Depth: iPhUMI app over USB, ARKit sceneDepth {self.width} x {self.height} metres with live "
                    f"intrinsics (fx {K[0]:.1f} px at that size; tracking "
                    f"{('not available', 'limited', 'normal')[min(self.frame.tracking_state, 2)]})")
        return (f"Depth: iPhUMI app over USB, {self.width} x {self.height} metres from the Camera (AVFoundation) capture "
                "source: NOT the pipeline the policy was trained on, no intrinsics, and wrong for anything nearer than "
                "about 0.4 m. Set Capture Source to ARKit in the app's Deployment Settings")
