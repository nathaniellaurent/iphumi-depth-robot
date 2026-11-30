"""Open the iPhone (Continuity Camera) by its device ID through AVFoundation, never by an OpenCV index.

OpenCV can only open a camera by its position in a list, and its list is not the one we can read names from: on
2026-11-18 the stream asked for "the iPhone's index" and got the MacBook Pro camera (1552 x 1552, a format only the
Mac's camera has). So here the camera list is read from AVFoundation, the phone is chosen by name (or by being an
iPhone model), checked to be connected and not suspended, and opened by its unique ID. Nothing else is ever opened:
if the phone is missing the caller gets an error that lists what was seen.

    cams = cameras()                      # [{name, id, model, type, connected, suspended, formats}]
    dev = find_phone()                    # the phone's AVCaptureDevice, or PhoneNotFound
    cap = PhoneCamera(dev, 1920, 1440, 30)
    ok, bgr = cap.read()                  # like cv2.VideoCapture.read(): BGR uint8, waits for the next frame
    cap.release()

Needs PyObjC's AVFoundation, CoreMedia, Quartz and libdispatch frameworks (.venv-lerobot has them), and camera
access for the app running it (Terminal.app; see scripts/iphone_camera.py ensure_camera_access).
"""

from __future__ import annotations

import threading
import time
from typing import List, Optional

import numpy as np


class PhoneNotFound(RuntimeError):
    pass


def _devices():
    """Every video device AVFoundation knows, each once (the discovery session plus the older list OpenCV uses)."""
    import AVFoundation as AVF

    types = [AVF.AVCaptureDeviceTypeBuiltInWideAngleCamera]
    for name in ("AVCaptureDeviceTypeExternal", "AVCaptureDeviceTypeContinuityCamera"):
        if hasattr(AVF, name):
            types.append(getattr(AVF, name))
    found = list(AVF.AVCaptureDeviceDiscoverySession.discoverySessionWithDeviceTypes_mediaType_position_(
        types, AVF.AVMediaTypeVideo, AVF.AVCaptureDevicePositionUnspecified).devices())
    found += list(AVF.AVCaptureDevice.devicesWithMediaType_(AVF.AVMediaTypeVideo))
    seen, out = set(), []
    for d in found:
        if str(d.uniqueID()) not in seen:
            seen.add(str(d.uniqueID()))
            out.append(d)
    return out


def _formats(d) -> List[tuple]:
    import CoreMedia

    out = set()
    for f in d.formats():
        dm = CoreMedia.CMVideoFormatDescriptionGetDimensions(f.formatDescription())
        out.add((int(dm.width), int(dm.height), round(max(r.maxFrameRate() for r in f.videoSupportedFrameRateRanges()))))
    return sorted(out, reverse=True)


def _describe(d) -> dict:
    return {"name": str(d.localizedName()), "id": str(d.uniqueID()), "model": str(d.modelID()),
            "type": str(d.deviceType()).replace("AVCaptureDeviceType", ""), "connected": bool(d.isConnected()),
            "suspended": bool(d.isSuspended()) if hasattr(d, "isSuspended") else False, "formats": _formats(d)}


def cameras() -> List[dict]:
    return [_describe(d) for d in _devices()]


def is_phone(d, name_substr: str = "iPhone") -> bool:
    """The phone: its name contains ``name_substr``, or it is an iPhone model, or a Continuity Camera."""
    return (name_substr.lower() in str(d.localizedName()).lower() or str(d.modelID()).startswith("iPhone")
            or "Continuity" in str(d.deviceType()))


def find_phone(name_substr: str = "iPhone", wait: float = 5.0, log=print):
    """The connected phone's AVCaptureDevice. Waits up to ``wait`` s for it to appear (Continuity Camera attaches
    a moment after it is asked for). Prints the camera list with the choice marked. Raises PhoneNotFound."""
    deadline = time.monotonic() + wait
    while True:
        devs = _devices()
        phones = [d for d in devs if is_phone(d, name_substr) and d.isConnected()
                  and not (hasattr(d, "isSuspended") and d.isSuspended())]
        if phones or time.monotonic() >= deadline:
            break
        time.sleep(0.5)
    chosen = phones[0] if phones else None
    log("Cameras:")
    for d in devs:
        c = _describe(d)
        state = "connected" if c["connected"] else "not connected"
        if c["suspended"]:
            state += ", suspended"
        best = c["formats"][0] if c["formats"] else None
        log(f"  {'->' if d is chosen else '  '} {c['name']} ({c['model']}, {c['type']}, {state}"
            + (f", up to {best[0]}x{best[1]}" if best else "") + ")")
    if chosen is None:
        seen = ", ".join(f"{d.localizedName()}" for d in devs) or "none"
        raise PhoneNotFound(
            f"No connected camera matching {name_substr!r} (seen: {seen}). Not opening any other camera. "
            "Is the iPhone near the Mac (or on USB-C), locked, on the same Apple ID, with Wi-Fi and Bluetooth on?")
    return chosen


def _pick_format(d, width: int, height: int, fps: float):
    """The device format closest to width x height (exact size first, then nearest area) that can run at ``fps``."""
    import CoreMedia

    best, best_key = None, None
    for f in d.formats():
        dm = CoreMedia.CMVideoFormatDescriptionGetDimensions(f.formatDescription())
        ranges = f.videoSupportedFrameRateRanges()
        if not any(r.minFrameRate() - 1e-3 <= fps <= r.maxFrameRate() + 1e-3 for r in ranges):
            continue
        key = (dm.width != width or dm.height != height, abs(dm.width * dm.height - width * height),
               max(r.maxFrameRate() for r in ranges))
        if best_key is None or key < best_key:
            best, best_key = f, key
    return best


class PhoneCamera:
    """A cv2.VideoCapture-like reader for one AVFoundation device: ``read()`` -> (ok, BGR uint8), ``get``,
    ``isOpened``, ``release``. Frames arrive on a dispatch queue; ``read`` returns the newest one not yet read."""

    def __init__(self, device, width: int = 1920, height: int = 1440, fps: float = 30.0, read_timeout: float = 3.0):
        import AVFoundation as AVF
        import CoreMedia
        import libdispatch
        import objc
        import Quartz

        self.device = device
        self.read_timeout = read_timeout
        self._cond = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._read_seq = 0
        self.width = self.height = 0
        self.fps = float(fps)

        inp, err = AVF.AVCaptureDeviceInput.deviceInputWithDevice_error_(device, None)
        if inp is None:
            raise RuntimeError(f"Could not open {device.localizedName()}: {err}")
        session = AVF.AVCaptureSession.alloc().init()
        session.beginConfiguration()
        session.addInput_(inp)
        out = AVF.AVCaptureVideoDataOutput.alloc().init()
        out.setVideoSettings_({Quartz.kCVPixelBufferPixelFormatTypeKey: Quartz.kCVPixelFormatType_32BGRA})
        out.setAlwaysDiscardsLateVideoFrames_(True)
        self._delegate = _delegate_class().alloc().initWithCamera_(self)
        self._queue = libdispatch.dispatch_queue_create(b"phone-camera", None)
        out.setSampleBufferDelegate_queue_(self._delegate, self._queue)
        if not session.canAddOutput_(out):
            raise RuntimeError("AVFoundation refused the video output")
        session.addOutput_(out)
        session.commitConfiguration()

        # Setting the device's format switches the session to the "input priority" preset, which keeps it; the lock
        # is held until the session runs so starting it does not reset the format.
        fmt = _pick_format(device, width, height, fps)
        ok, err = device.lockForConfiguration_(None)
        if not ok:
            raise RuntimeError(f"Could not configure {device.localizedName()}: {err}")
        try:
            if fmt is not None:
                device.setActiveFormat_(fmt)
                frame = CoreMedia.CMTimeMake(1, int(round(fps)))
                device.setActiveVideoMinFrameDuration_(frame)
                device.setActiveVideoMaxFrameDuration_(frame)
            session.startRunning()
        finally:
            device.unlockForConfiguration()
        dm = CoreMedia.CMVideoFormatDescriptionGetDimensions(device.activeFormat().formatDescription())
        self.width, self.height = int(dm.width), int(dm.height)
        self.session = session
        self._objc = objc

    # called on the dispatch queue
    def _on_sample(self, sbuf) -> None:
        import CoreMedia
        import Quartz

        pb = CoreMedia.CMSampleBufferGetImageBuffer(sbuf)
        if pb is None:
            return
        Quartz.CVPixelBufferLockBaseAddress(pb, Quartz.kCVPixelBufferLock_ReadOnly)
        try:
            h, w = Quartz.CVPixelBufferGetHeight(pb), Quartz.CVPixelBufferGetWidth(pb)
            bpr = Quartz.CVPixelBufferGetBytesPerRow(pb)
            raw = Quartz.CVPixelBufferGetBaseAddress(pb).as_buffer(bpr * h)
            bgr = np.frombuffer(raw, np.uint8).reshape(h, bpr)[:, : w * 4].reshape(h, w, 4)[:, :, :3].copy()
        finally:
            Quartz.CVPixelBufferUnlockBaseAddress(pb, Quartz.kCVPixelBufferLock_ReadOnly)
        with self._cond:
            self._frame = bgr
            self._seq += 1
            self._cond.notify_all()

    def read(self):
        """(True, BGR frame) with the newest frame not yet returned, waiting for one; (False, None) on a timeout."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._read_seq, self.read_timeout):
                return False, None
            self._read_seq = self._seq
            return True, self._frame

    def isOpened(self) -> bool:
        return bool(self.session.isRunning())

    def get(self, prop: int) -> float:
        import cv2

        return {cv2.CAP_PROP_FRAME_WIDTH: self.width, cv2.CAP_PROP_FRAME_HEIGHT: self.height,
                cv2.CAP_PROP_FPS: self.fps}.get(prop, 0.0)

    def release(self) -> None:
        if getattr(self, "session", None) is not None:
            self.session.stopRunning()
            self.session = None


_DELEGATE = None


def _delegate_class():
    """The sample-buffer delegate, defined once (an Objective-C class can only be registered once per process)."""
    global _DELEGATE
    if _DELEGATE is None:
        import objc
        from Foundation import NSObject

        proto = objc.protocolNamed("AVCaptureVideoDataOutputSampleBufferDelegate")

        class PhoneCameraDelegate(NSObject, protocols=[proto]):
            def initWithCamera_(self, camera):
                self = objc.super(PhoneCameraDelegate, self).init()
                if self is not None:
                    self.camera = camera
                return self

            def captureOutput_didOutputSampleBuffer_fromConnection_(self, output, sbuf, connection):
                try:
                    self.camera._on_sample(sbuf)
                except Exception as exc:  # never let an exception cross into AVFoundation's queue
                    print(f"camera frame dropped: {exc}")

        _DELEGATE = PhoneCameraDelegate
    return _DELEGATE


if __name__ == "__main__":
    import sys

    try:
        find_phone(sys.argv[1] if len(sys.argv) > 1 else "iPhone", wait=1.0)
    except PhoneNotFound as exc:
        print(exc)
