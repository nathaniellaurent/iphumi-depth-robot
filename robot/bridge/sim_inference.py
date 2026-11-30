"""Drive the YAM through the bridge the way a chunked policy would, with a fake model.

    .venv-lerobot/bin/python bridge/sim_inference.py --host <bridge-host> --latency 0.48 --jitter 0.1

Each cycle reads the arm state at step k (the "observation"), waits the model's
latency (--latency +- --jitter, or a real policy's measured time), then submits a
--chunk-step chunk whose first action belongs to step k. The bridge drops the
actions that went stale during inference and takes over from the next step, as
real-time chunking does. The next "inference" starts once --exec-horizon steps of
the chunk have been played (or straight away if inference took longer).

The fake policy is a smooth sine around the starting pose on --joints, ramped in
and out so it starts and ends exactly at the start pose, plus an optional slow
gripper open/close. Afterwards it prints how many chunks landed, the delay d they
landed with, steps with no action ("dry"), rate-limited steps, and target-vs-
measured tracking error per joint, and saves the full log to --out.

With --telemetry HOST:PORT it also feeds the YAM console's Policy tab (yam_console/telemetry.py):
every chunk with its timing and the bridge's reply, plus camera frames at --fps from --camera
(a synthetic test card by default, or an OpenCV camera index such as the iPhone's, which only
opens from Terminal.app). Telemetry never delays the loop; with no console listening it is dropped.
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yam_bridge_client import DEFAULT_PORT, YamBridge  # noqa: E402
from telemetry_client import Telemetry, encode_jpeg  # noqa: E402


def make_trajectory(q0, hz, joints, amplitude, period, duration, ramp, gripper_index, gripper_period):
    """q(step) for steps counted from the start of the motion."""
    def q(steps):
        t = np.asarray(steps, dtype=float) / hz
        env = np.clip(np.minimum(t / ramp, (duration - t) / ramp), 0.0, 1.0)  # 0 -> 1 -> 0
        out = np.repeat(q0[None, :], len(t), axis=0)
        wave = amplitude * env * np.sin(2 * np.pi * t / period)
        for j in joints:
            out[:, j] += wave
        if gripper_index is not None and gripper_period > 0:
            # Open/close between 0.2 and 0.8, starting from the current opening.
            g = 0.5 - 0.3 * np.cos(2 * np.pi * t / gripper_period)
            out[:, gripper_index] = q0[gripper_index] + env * (g - q0[gripper_index])
        return out
    return q


def test_card(step, hz, w=640, h=480):
    """A synthetic camera frame: a target that moves with time, and the step it belongs to."""
    img = np.full((h, w, 3), 24, np.uint8)
    img[::40, :] = 40
    img[:, ::40] = 40
    t = step / hz
    cx, cy = int(w / 2 + 0.3 * w * np.sin(2 * np.pi * t / 4.0)), int(h / 2 + 0.2 * h * np.sin(2 * np.pi * t / 2.7))
    yy, xx = np.ogrid[:h, :w]
    img[(xx - cx) ** 2 + (yy - cy) ** 2 < 30 ** 2] = (138, 164, 255)
    try:
        import cv2

        cv2.putText(img, f"SIM CAMERA  step {step}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 232, 235), 2)
    except ImportError:
        pass
    return img


def stream_frames(tel, camera, fps, hz, latest, stop):
    """Push frames until stop is set, each tagged with the newest bridge step the loop has seen."""
    cap = None
    if camera != "synthetic":
        import cv2

        cap = cv2.VideoCapture(int(camera))
        if not cap.isOpened():
            print(f"camera {camera} did not open (macOS only grants it from Terminal.app); using the test card")
            cap = None
    name = "sim" if cap is None else "iphone"
    while not stop.is_set():
        t0 = time.monotonic()
        step = latest["step"]
        if cap is not None:
            ok, bgr = cap.read()
            if not ok:
                continue
            rgb = bgr[:, :, ::-1]
        else:
            rgb = test_card(step, hz)
        tel.frame(name, step, encode_jpeg(rgb), t_capture=t0)
        time.sleep(max(0.0, 1.0 / fps - (time.monotonic() - t0)))
    if cap is not None:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--chunk", type=int, default=50, help="actions per chunk (H)")
    p.add_argument("--exec-horizon", type=int, default=25, help="steps played before the next inference (s)")
    p.add_argument("--latency", type=float, default=0.48, help="fake inference time, s (pi0.5 1-cam ~0.48)")
    p.add_argument("--jitter", type=float, default=0.1, help="uniform +- jitter on --latency, s")
    p.add_argument("--duration", type=float, default=20.0, help="s of motion")
    # Base yaw and the two wrist joints: centred ranges. Joints 1 and 2 rest at 0, their lower limit.
    p.add_argument("--joints", default="0,4,5", help="arm joints the sine moves")
    p.add_argument("--amplitude", type=float, default=0.1, help="rad")
    p.add_argument("--period", type=float, default=4.0, help="s per sine cycle")
    p.add_argument("--ramp", type=float, default=2.0, help="s to fade the motion in and out")
    p.add_argument("--gripper-period", type=float, default=0.0, help="s per gripper open/close cycle (0 = off)")
    p.add_argument("--out", default="bridge_run.npz", help="where to save the log")
    p.add_argument("--telemetry", default="", help="host:port of the YAM console's telemetry feed (e.g. 127.0.0.1:11500)")
    p.add_argument("--camera", default="synthetic", help="'synthetic' or an OpenCV camera index, for --telemetry")
    p.add_argument("--fps", type=float, default=15.0, help="camera frames per second sent with --telemetry")
    args = p.parse_args()

    bridge = YamBridge(args.host, args.port)
    info = bridge.info()
    hz, n, gi = info["hz"], info["num_dofs"], info["gripper_index"]
    joints = [int(j) for j in args.joints.split(",") if j != ""]
    print(f"Bridge at {args.host}:{args.port}: {n} DOF, {hz:.0f} Hz, gripper index {gi}, "
          f"max step {np.round(info['step_limit'], 3).tolist()}, velocity feedforward x{info.get('velocity_ff', 0)}")
    if args.amplitude * 2 * np.pi / args.period > info["step_limit"][0] * hz:
        print("warning: the sine is faster than the bridge's speed limit; expect rate limiting")

    armed = bridge.arm()
    if armed.get("refused"):
        sys.exit(f"The bridge refused to arm: {armed['refused']}")
    q0 = np.asarray(armed["target"], dtype=float)
    print(f"Armed at step {armed['step']}, start pose {np.round(q0, 3).tolist()}")
    bridge.stats(reset=True)

    k_start = armed["step"] + 1
    total_steps = int(args.duration * hz)
    traj = make_trajectory(q0, hz, joints, args.amplitude, args.period, args.duration, args.ramp,
                           gi, args.gripper_period)
    rng = np.random.default_rng(0)
    results = []
    tel, stop = None, threading.Event()
    latest = {"step": armed["step"]}
    if args.telemetry:
        tel = Telemetry(args.telemetry, source="sim_inference")
        threading.Thread(target=stream_frames, args=(tel, args.camera, args.fps, hz, latest, stop), daemon=True).start()
        print(f"Telemetry to {tel.addr}: chunks and {args.camera} frames at {args.fps:.0f} fps")
    try:
        while True:
            st = bridge.state()  # the observation
            k = st["step"]
            latest["step"] = k
            if k - k_start >= total_steps:
                break
            t_obs = time.perf_counter()
            t_obs_mono = time.monotonic()
            time.sleep(max(0.0, args.latency + rng.uniform(-args.jitter, args.jitter)))  # "inference"
            steps = np.arange(k, k + args.chunk) - k_start
            chunk = traj(np.clip(steps, 0, total_steps))
            t_infer_end = time.monotonic()
            res = bridge.submit_chunk(k, chunk)
            res["infer_s"] = time.perf_counter() - t_obs
            results.append(res)
            if tel is not None:
                prev = len(results) - 1 if len(results) > 1 else None
                tel.chunk(len(results), k, t_obs_mono, t_obs_mono, t_infer_end, hz, args.exec_horizon, chunk,
                          submit=res, prev_id=prev)
            if not res["accepted"]:
                print(f"  chunk at step {k} rejected: {res}")
            # Wait until s steps of this chunk have played before observing again.
            while True:
                latest["step"] = bridge.state()["step"]
                if latest["step"] >= k + args.exec_horizon:
                    break
                time.sleep(0.005)
        # Let the last chunk finish (it ends at the start pose), then stop.
        end = k_start + total_steps + 5
        while bridge.state()["step"] < end:
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        stop.set()
        bridge.disarm()
        if tel is not None:
            print(f"Telemetry: {tel.sent} messages sent, {tel.dropped} dropped")
            tel.close()

    s = bridge.stats()
    log = bridge.log()
    accepted = [r for r in results if r["accepted"]]
    delays = np.array([r["delay"] for r in accepted])
    infer = np.array([r["infer_s"] for r in results]) * 1000
    print(f"\nChunks: {len(accepted)} accepted, {len(results) - len(accepted)} rejected "
          f"{s['reject_reasons'] or ''}")
    if len(delays):
        print(f"Delay d at handover (steps): median {np.median(delays):.0f}, max {delays.max()}, "
              f"min {delays.min()}  |  obs-to-submit {np.median(infer):.0f} ms median, {infer.max():.0f} max")
    print(f"Control ticks: {s['armed_ticks']} armed, {s['dry_ticks']} dry (no action queued), "
          f"{s['skipped_ticks']} skipped (loop overran), {s['rate_limited_ticks']} rate-limited")
    print("Tracking |target - measured| per joint, rad:")
    print(f"  rms {np.round(s['err_rms'], 4).tolist()}")
    print(f"  max {np.round(s['err_max'], 4).tolist()}")
    if len(log["step"]) > 60 and args.amplitude > 0:
        # Lag of the arm behind its commanded target: the shift that best lines the two up.
        print("Lag behind the command (best-fit shift), per moving joint:")
        for j in joints:
            tgt, meas = log["target"][:, j], log["measured"][:, j]
            errs = [np.sqrt(np.mean((tgt[:len(tgt) - s] - meas[s:]) ** 2)) for s in range(0, 30)]
            s = int(np.argmin(errs))
            print(f"  joint {j}: {s} steps = {s * 1000 / hz:.0f} ms (rms {errs[0]:.4f} -> {errs[s]:.4f} rad "
                  f"after shifting), swing reached {np.ptp(meas) / max(np.ptp(tgt), 1e-9) * 100:.0f}%")
    if len(log["step"]):
        final = log["measured"][-1]
        print(f"Return to start pose: max |q_end - q0| = {np.abs(final - q0).max():.4f} rad")
        np.savez(args.out, q0=q0, delays=delays, infer_ms=infer, **log)
        print(f"Saved log to {args.out}")
    bridge.close()


if __name__ == "__main__":
    main()
