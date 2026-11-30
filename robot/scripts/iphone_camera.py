"""Open the iPhone as a Continuity Camera on macOS and check it delivers frames.

Run it from Terminal.app: `sh scripts/open_iphone_camera.sh` opens a Terminal
window that sets up .venv if needed and streams the live preview.

    .venv/bin/python scripts/iphone_camera.py --list
    .venv/bin/python scripts/iphone_camera.py --save /tmp/iphone.jpg
    .venv/bin/python scripts/iphone_camera.py --preview

Notes:
The phone is opened by its AVFoundation device ID (scripts/phone_camera.py),
never by an OpenCV index: OpenCV's camera order is not the order AVFoundation
lists names in, and an index once opened the MacBook's own camera instead.
--index still opens an OpenCV index directly, for other cameras.
"""

import argparse
import sys
import time

import cv2


LAUNCHER = "scripts/open_iphone_camera.sh"


def ensure_camera_access(timeout=120):
    """Ask macOS for camera access and wait for the answer before OpenCV opens a device.

    OpenCV fires the same request but gives up straight away, so the first run
    always failed while the permission prompt was still on screen.
    """
    import AVFoundation as AVF
    from Foundation import NSDate, NSRunLoop

    media = AVF.AVMediaTypeVideo
    status = AVF.AVCaptureDevice.authorizationStatusForMediaType_(media)
    if status == AVF.AVAuthorizationStatusAuthorized:
        return
    if status == AVF.AVAuthorizationStatusNotDetermined:
        answer = {}

        def on_answer(granted):  # must return None: the ObjC block is void
            answer["granted"] = bool(granted)

        AVF.AVCaptureDevice.requestAccessForMediaType_completionHandler_(media, on_answer)
        print("Waiting for the macOS camera prompt... click Allow.")
        deadline = time.time() + timeout
        while "granted" not in answer and time.time() < deadline:
            NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.1))
        if answer.get("granted"):
            return
    sys.exit(
        "Camera access is not granted to the app running this script.\n"
        "  - Run it from Terminal.app (or iTerm): `sh " + LAUNCHER + "` opens one for you.\n"
        "    Apps such as Claude that never ask for the camera are refused without a prompt.\n"
        "  - If you clicked Don't Allow before: System Settings > Privacy & Security > Camera,\n"
        "    turn on Terminal, then quit and reopen Terminal.")


def avfoundation_cameras():
    """Video devices in the order OpenCV's AVFoundation backend indexes them."""
    import AVFoundation as AVF

    types = [AVF.AVCaptureDeviceTypeBuiltInWideAngleCamera]
    for name in ("AVCaptureDeviceTypeExternal", "AVCaptureDeviceTypeContinuityCamera"):
        if hasattr(AVF, name):
            types.append(getattr(AVF, name))
    session = AVF.AVCaptureDeviceDiscoverySession.discoverySessionWithDeviceTypes_mediaType_position_(
        types, AVF.AVMediaTypeVideo, AVF.AVCaptureDevicePositionUnspecified
    )
    return [str(d.localizedName()) for d in session.devices()]


def find_index(name_substr):
    """Deprecated: AVFoundation's name order is not OpenCV's index order, so this index can be another camera.
    Open the phone with phone_camera.find_phone() and PhoneCamera instead."""
    names = avfoundation_cameras()
    for i, n in enumerate(names):
        if name_substr.lower() in n.lower():
            return i, n
    sys.exit(f"No camera matching {name_substr!r}. Seen: {names}. "
             "Is the iPhone unlocked-then-locked, on the same Apple ID, with Wi-Fi/Bluetooth on (or on USB-C)?")


def open_camera(index, width, height, fps):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {index}. Is the iPhone still nearby (or on USB-C) and locked?")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="list cameras and the frame size each index gives")
    p.add_argument("--device", default="iPhone", help="substring of the camera name to open")
    p.add_argument("--index", type=int, help="OpenCV index to open instead of matching by name")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--frames", type=int, default=90, help="frames to time when not previewing")
    p.add_argument("--save", help="write the last frame to this image path")
    p.add_argument("--preview", action="store_true", help="show a live window (q to quit)")
    args = p.parse_args()

    ensure_camera_access()

    from phone_camera import PhoneCamera, PhoneNotFound, find_phone

    if args.list:
        try:
            find_phone(args.device, wait=1.0)
        except PhoneNotFound as exc:
            print(exc)
        return

    if args.index is not None:
        index, name = args.index, f"index {args.index}"
        cap = open_camera(index, args.width, args.height, args.fps)
    else:
        try:
            dev = find_phone(args.device)
        except PhoneNotFound as exc:
            sys.exit(str(exc))
        index, name = "phone", str(dev.localizedName())
        cap = PhoneCamera(dev, args.width, args.height, args.fps)

    # The first frames after opening can be black while the phone wakes its camera.
    deadline = time.time() + 10
    while True:
        ok, frame = cap.read()
        if ok and frame is not None and frame.mean() > 1:
            break
        if time.time() > deadline:
            sys.exit("Camera opened but no image arrived within 10 s.")

    print(f"Opened [{index}] {name}: {frame.shape[1]}x{frame.shape[0]}, "
          f"driver reports {cap.get(cv2.CAP_PROP_FPS):.0f} fps")

    if args.preview:
        t0, n = time.time(), 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            fps = n / (time.time() - t0)
            cv2.putText(frame, f"{fps:.1f} fps", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            cv2.imshow(name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()
    else:
        t0 = time.time()
        for _ in range(args.frames):
            ok, frame = cap.read()
            if not ok:
                sys.exit("Frame read failed mid-stream.")
        dt = time.time() - t0
        print(f"Measured {args.frames / dt:.1f} fps over {args.frames} frames")

    if args.save:
        cv2.imwrite(args.save, frame)
        print(f"Saved {args.save}")
    cap.release()


if __name__ == "__main__":
    main()
