"""Stream a camera to the YAM console's camera panel, with no policy running. Run it from Terminal.app.

    .venv-lerobot/bin/python bridge/camera_stream.py                        # the iPhone (Continuity Camera)
    .venv-lerobot/bin/python bridge/camera_stream.py --index 0 --name mac   # any OpenCV camera by index
    .venv-lerobot/bin/python bridge/camera_stream.py --camera synthetic     # a test card, no camera needed
    .venv-lerobot/bin/python bridge/camera_stream.py --camera iphumi        # the iPhUMI app's Deployment screen, over USB

Frames go to the console's telemetry port (--telemetry, default 127.0.0.1:11500) exactly as a policy
runner would send them (bridge/telemetry_client.py), so the console cannot tell the difference. With
--bridge, each frame is tagged with the bridge's current control step; without it, step 0.

macOS only gives camera access to apps that ask for it, such as Terminal.app; Claude's shell is
refused without a prompt. The iPhone is opened by its AVFoundation device ID (scripts/phone_camera.py), after listing
the cameras and checking it is connected, never by an OpenCV index: an index once opened the MacBook's own camera.
If the phone is not there the stream stops with the list of cameras it saw; it never falls back to another camera.

--camera iphumi (bridge/iphumi_usb_camera.py) reads the iPhUMI app instead: the phone only has to be plugged in,
unlocked and on the app's Deployment screen, with no Apple account or camera permission involved. The app sends
960 x 720 at most, so that is what "full resolution" means for it, and it sends to one program at a time: stop this
stream before bridge/iphumi_rollout.py --camera iphumi, which shows the same view in the console itself.

Recording (--record-control, which the console's Start camera passes): the camera is then captured at its full
resolution and rate (the iPhone's whole 1920 x 1440 sensor at up to 30 fps), and a small JSON control file says
when to record and where. While it says so, every captured frame goes to <dir>/full.mp4 (H.264, the Mac's
encoder), a 480 px preview of it to <dir>/NNNNN.jpg (what the console scrubs), and a line to <dir>/full.jsonl with
its capture time and bridge step. <dir>/capture.json is written when the recording closes. The console still only
gets small preview frames at --fps: full-resolution frames never leave this process. Anything smaller for a model
is made from full.mp4 afterwards (python -m yam_console.frames), with the same preprocessing inference uses.
"""

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from telemetry_client import DEFAULT_PORT, Telemetry, encode_jpeg  # noqa: E402


def follow_bridge_step(addr, latest, stop):
    """Keep latest['step'] at the bridge's control step, 20 times a second."""
    from yam_bridge_client import YamBridge

    host, _, port = addr.partition(":")
    bridge = YamBridge(host or "127.0.0.1", int(port or 11400))
    while not stop.is_set():
        try:
            latest["step"] = int(bridge.state()["step"])
        except Exception:
            time.sleep(1.0)
        time.sleep(0.05)


class Recording:
    """One recording: full-resolution video, preview JPEGs and a per-frame index, all in ``folder``."""

    def __init__(self, rid, folder, fps):
        self.id, self.folder, self.fps = rid, Path(folder), fps
        self.folder.mkdir(parents=True, exist_ok=True)
        self.writer = None
        self.size = None
        self.n = 0
        self.t_first = self.t_last = None
        self.index = open(self.folder / "full.jsonl", "w")

    def write(self, rgb, t, step, preview_jpeg):
        import cv2
        import numpy as np

        h, w = rgb.shape[:2]
        if self.writer is None:
            self.size = (w, h)
            for fourcc in ("avc1", "mp4v"):  # H.264 by the Mac's encoder; MPEG-4 part 2 if that is missing
                self.writer = cv2.VideoWriter(str(self.folder / "full.mp4"), cv2.VideoWriter_fourcc(*fourcc), self.fps, (w, h))
                if self.writer.isOpened():
                    self.codec = fourcc
                    break
            print(f"  recording {self.id}: {w}x{h} {self.codec} to {self.folder}", flush=True)
        self.writer.write(np.ascontiguousarray(rgb[:, :, ::-1]))
        (self.folder / f"{self.n:05d}.jpg").write_bytes(preview_jpeg)
        self.index.write(json.dumps({"i": self.n, "t": round(t, 6), "wall": round(time.time(), 6), "step": int(step)}) + "\n")
        if self.n % 15 == 0:
            self.index.flush()
        self.t_first = self.t_first if self.t_first is not None else t
        self.t_last = t
        self.n += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()
        self.index.close()
        span = (self.t_last - self.t_first) if self.n > 1 else 0.0
        info = {"id": self.id, "frames": self.n, "size": self.size, "video": "full.mp4", "index": "full.jsonl",
                "codec": getattr(self, "codec", None), "fps_nominal": self.fps,
                "fps_measured": round((self.n - 1) / span, 2) if span > 0 else None, "done": True}
        (self.folder / "capture.json").write_text(json.dumps(info, indent=1))
        print(f"  recording {self.id} closed: {self.n} frames"
              + (f", {info['fps_measured']} fps" if info["fps_measured"] else ""), flush=True)


def write_json(path, obj):
    """Write a JSON file whole (via a temporary file and a rename), so a reader never sees half of it."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def status_path(control):
    """Where this process says what it is doing, next to the control file: the console checks it before recording."""
    return Path(control).with_suffix(".status.json")


def read_control(path):
    """The console's recording request: {"record": id or null, "dir": folder}. Missing or half-written: no change."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="iphone",
                   help="'iphone' (Continuity Camera), 'iphumi' (the iPhUMI app over USB), 'index' (with --index) or "
                        "'synthetic'")
    p.add_argument("--device", default="iPhone", help="substring of the camera name to open, for --camera iphone")
    p.add_argument("--index", type=int, help="OpenCV index to open instead of matching by name")
    p.add_argument("--name", default="", help="name shown in the console (default: iphone, cam<index> or sim)")
    p.add_argument("--telemetry", default=f"127.0.0.1:{DEFAULT_PORT}", help="host:port of the console's telemetry")
    p.add_argument("--bridge", default="", help="host:port of the bridge, to tag frames with its control step")
    p.add_argument("--fps", type=float, default=15.0, help="frames sent per second")
    p.add_argument("--width", type=int, default=480, help="frames are downscaled to this width before sending")
    p.add_argument("--capture-width", type=int, default=1280,
                   help="size asked of the camera (it picks its nearest mode). 1080p only to shrink every frame to "
                        "480 px cost a whole CPU core; 720p is plenty for 480 px frames")
    p.add_argument("--capture-height", type=int, default=720)
    p.add_argument("--capture-fps", type=float, default=0.0,
                   help="rate asked of the camera (default: --fps, or 30 with --record-control)")
    p.add_argument("--record-control", default="",
                   help="JSON file the console writes to start and stop recordings (it also asks for full resolution)")
    args = p.parse_args()
    if args.record_control:
        # Recording keeps the camera's full sensor and rate; smaller images are made from it afterwards.
        if "--capture-width" not in sys.argv:
            args.capture_width, args.capture_height = 1920, 1440
        args.capture_fps = args.capture_fps or 30.0
    capture_fps = args.capture_fps or args.fps

    def interrupt(signum, frame):  # closing the Terminal window or kill: end like Ctrl+C, so a recording is closed
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)

    stop = threading.Event()
    latest = {"step": 0}
    if args.bridge:
        threading.Thread(target=follow_bridge_step, args=(args.bridge, latest, stop), daemon=True).start()

    cap = None
    reopen = None  # the phone's way back after a stall
    if args.camera == "synthetic":
        from sim_inference import test_card

        name = args.name or "sim"
    elif args.camera == "iphumi":
        import cv2
        from iphumi_usb_camera import IphumiUsbCamera

        try:  # every read() waits for a frame not yet seen, as a cv2 camera does: this loop runs once per frame
            cap = IphumiUsbCamera(new_frames_only=True, log=lambda *a: None)
        except RuntimeError as exc:
            sys.exit(str(exc))
        name = args.name or "iphone"
        print(f"Opened the iPhUMI app over USB as '{name}': capturing {cap.width}x{cap.height}")
    else:
        import cv2
        from iphone_camera import ensure_camera_access, open_camera

        ensure_camera_access()
        # Without recording, capture at the rate frames are sent: decoding frames that are then dropped is wasted work.
        if args.index is not None:  # an explicit OpenCV index: whatever camera that is
            cap = open_camera(args.index, args.capture_width, args.capture_height, max(1, round(capture_fps)))
            label, name = f"index {args.index}", args.name or f"cam{args.index}"
        else:
            from phone_camera import PhoneCamera, PhoneNotFound, find_phone

            try:
                dev = find_phone(args.device)
            except PhoneNotFound as exc:
                sys.exit(str(exc))
            cap = PhoneCamera(dev, args.capture_width, args.capture_height, max(1, round(capture_fps)))
            label, name = f"{dev.localizedName()} ({dev.modelID()})", args.name or "iphone"

            def reopen(old):
                """The phone stopped sending frames (Continuity Camera can drop the session while it still shows as
                connected): close it and open it again by its ID. None while it is not back yet."""
                old.release()
                try:
                    dev = find_phone(args.device, wait=3.0, log=lambda *a: None)
                    return PhoneCamera(dev, args.capture_width, args.capture_height, max(1, round(capture_fps)))
                except Exception as exc:
                    print(f"  phone not back yet: {exc}")
                    return None
        # The first frames can take a few seconds (the phone wakes its camera) and can be black: wait for a real one.
        t_wait = time.monotonic() + 15
        while True:
            ok, bgr = cap.read()
            if ok and bgr is not None and bgr.mean() > 1:
                break
            if time.monotonic() > t_wait:
                cap.release()
                sys.exit(f"{label} opened but sent no image within 15 s. Is the phone still connected?")
        print(f"Opened {label} as '{name}': capturing {bgr.shape[1]}x{bgr.shape[0]} "
              f"at {cap.get(cv2.CAP_PROP_FPS):.0f} fps")

    tel = Telemetry(args.telemetry, source="camera_stream")
    print(f"Streaming '{name}' to {tel.addr} at {args.fps:.0f} fps, {args.width} px wide. Ctrl+C to stop.")
    if args.record_control:
        print(f"Recording on request ({args.record_control}): full resolution at up to {capture_fps:.0f} fps.")
    sent, captured, t_report = 0, 0, time.monotonic()
    next_send, next_control = 0.0, 0.0
    rec = None
    size = None
    stalled_since = None  # when the camera last stopped sending frames
    rec_box = [None]

    def poll_control(now, stalled):
        """The console's recording request, 4 times a second, and this process's status. Runs while the camera
        sends nothing too, so Stop always closes a recording (an unclosed MP4 cannot be played)."""
        nonlocal next_control
        if not args.record_control or now < next_control:
            return
        next_control = now + 0.25
        rec = rec_box[0]
        c = read_control(args.record_control)
        want = c.get("record") if c else (rec.id if rec else None)
        if rec is not None and want != rec.id:
            rec.close()
            rec = None
        if want and rec is None:
            rec = Recording(want, c["dir"], capture_fps)
        rec_box[0] = rec
        write_json(status_path(args.record_control),
                   {"t": time.time(), "pid": os.getpid(), "size": size, "fps": capture_fps, "stalled": stalled,
                    "recording": rec.id if rec else None, "frames": rec.n if rec else 0})

    try:
        while True:
            t0 = time.monotonic()
            if cap is None:
                rgb = test_card(latest["step"] or int(t0 * 50), 50.0, args.capture_width, args.capture_height)
            else:
                ok, bgr = cap.read() if cap is not None else (False, None)
                if not ok:
                    stalled_since = stalled_since or t0
                    print(f"camera sent no frame for {time.monotonic() - stalled_since:.0f} s"
                          + (f" (recording {rec_box[0].id} waits)" if rec_box[0] else ""), flush=True)
                    poll_control(time.monotonic(), True)
                    if reopen is not None and time.monotonic() - stalled_since > 5:
                        print("  reopening the phone", flush=True)
                        cap = reopen(cap) or cap
                    time.sleep(0.25)
                    continue
                if stalled_since is not None:
                    print(f"  frames are back after {t0 - stalled_since:.0f} s", flush=True)
                    stalled_since = None
                rgb = bgr[:, :, ::-1]
            captured += 1
            step = latest["step"]
            size = [int(rgb.shape[1]), int(rgb.shape[0])]
            poll_control(t0, False)
            rec = rec_box[0]
            preview = None
            if rec is not None:
                preview = encode_jpeg(rgb, max_width=args.width)
                rec.write(rgb, t0, step, preview[0])
            if t0 >= next_send:  # the console's live preview, at --fps
                next_send = max(next_send + 1.0 / args.fps, t0 - 0.5 / args.fps)  # keep the average rate
                tel.frame(name, step, preview or encode_jpeg(rgb, max_width=args.width), t_capture=t0)
                sent += 1
            if t0 - t_report >= 5.0:
                print(f"  {captured / (t0 - t_report):.1f} fps captured, {sent / (t0 - t_report):.1f} sent, "
                      f"{tel.dropped} dropped so far" + (f", recording {rec.n} frames" if rec else ""))
                sent, captured, t_report = 0, 0, t0
            if cap is None:  # the test card paces itself; a camera's read() waits for the next frame
                time.sleep(max(0.0, 1.0 / capture_fps - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if rec_box[0] is not None:
            rec_box[0].close()
        if cap is not None:
            cap.release()
        tel.close()


if __name__ == "__main__":
    main()
