# bridge/

Runs the YAM arms from the Mac: the policy (or the console) sends action chunks to the bridge, which drives the
follower (and the leader, for teleop) over the Mac's own USB. No VM.

```
policy loop / console  --portal RPC, 127.0.0.1:11400-->  yam_bridge_server.py --> i2rt --> mac_can (libusb) --> arms
```

| File | What |
|---|---|
| `yam_bridge_server.py` | Owns the clock and the arm: one action per 50 ms step (`--hz 20`), with the motors commanded at `--servo-hz 100` along a straight line between actions. Plays chunks keyed by control step, with safety limits. Needs i2rt. |
| `macctl.py` | Runs the bridge on this Mac: `status / start [--sim] / stop / logs / motors`. The console's Bridge tab calls it. |
| `mac_can.py` | Drives a candleLight adapter on the Mac's own USB (`MacGsUsbBus`, libusb); the adapters' USB serials (`ADAPTERS`, set with `YAM_FOLLOWER_SERIAL` and `YAM_LEADER_SERIAL`). CLI `list / listen / ping / bench` is read-only. |
| `mac_i2rt.py` | Routes i2rt's `socketcan` buses on `mac_can:follower` / `mac_can:leader` / `mac_can:<serial>` channels to `MacGsUsbBus`, so i2rt (and its startup checks) runs unchanged. |
| `yam_bridge_client.py` | `YamBridge` client: `info`, `state`, `arm`, `disarm`, `submit_chunk(start_step, actions)`, `stats`, `log`. Needs only `portal` + numpy. |
| `leader.py` | The leader arm with the teaching handle, read by the bridge for teleop. |
| `sim_inference.py` | Drives the arm like a chunked policy with a fake model (fixed latency + jitter, sine trajectory). |

## Timing protocol

The policy reads `state()["step"]` = k when it takes its observation, runs inference, and submits the chunk with
`start_step=k` (action i is for step k + i). By the time it lands the server is at step k + d; it drops the d
stale actions and continues from the next step. A chunk that runs out holds the last target (logged as "dry"
ticks). No dry ticks after startup needs **2d ≤ H** when inference runs back to back (d > s), or **d ≤ H − s**
when it waits s steps between inferences.

## Safety (server side, every step)

Joint targets clipped to i2rt's joint limits minus `--limit-margin`, gripper to [0, 1]; per-step change capped
by `--max-joint-speed` (default 1 rad/s) and `--max-gripper-speed`; chunks rejected if not armed, wrong shape,
NaN/inf, entirely stale, or starting more than `--max-jump` (0.3 rad) from the current target; nothing moves until
`arm()`; a client silent for `--client-timeout` (1 s) disarms it. Disarmed = hold the last target.

## Logs and crashes

When the arm drops, these say why. Times are UTC throughout.

| Where | What |
|---|---|
| `logs/bridge-<UTC time>.log` | One log per bridge run (`macctl.py start` / Bridge tab). `logs/bridge.log` links to the newest; the last 40 are kept. Every 5 s it writes a `health:` line: CAN state and error counters (from the adapter's error frames), missed motor replies per motor, servo-loop stalls, tracking error, motor loop rate and CPU, motor voltage, temperature and error codes. The log is fsynced twice a second. |
| `logs/<run>-blackbox-NN-<reason>.npz` | The last 10 s of servo ticks (commanded vs measured). Saved when the motor loop dies, a safety stop trips, or the bridge exits. |
| `logs/console-<UTC date>.log` | What the console saw and did: bridge and CAN status changes, every Arm tab message, and the bridge going quiet. |

Safety stops (`bridge_health.py`):
- `arm()` is refused while the CAN link is gone, down, ERROR-PASSIVE or BUS-OFF.
- An armed bridge disarms and holds still if the link goes bad, or if the motors miss 5 replies within 1 s (`--miss-trip`). Such a burst comes before i2rt gives up and stops its motor loop.

None of this can keep the arm up once the motors stop hearing from the bridge, so support the arm whenever it's armed.

## Run

The console's **Bridge** tab starts and stops the bridge; in a terminal it's the same:

```bash
.venv-i2rt/bin/python bridge/macctl.py status                 # the bridge, and the adapters this Mac sees
.venv-i2rt/bin/python bridge/macctl.py motors                 # read-only: do all 7 follower motors answer? (bridge stopped)
.venv-i2rt/bin/python bridge/macctl.py start                  # follower, plus the leader if its adapter is plugged in
.venv-i2rt/bin/python bridge/macctl.py stop                   # Ctrl+C's signal: disarms and closes the motors (the arm goes limp)
.venv-i2rt/bin/python bridge/macctl.py start --sim            # MuJoCo instead of the arms
```

`macctl start` runs the bridge as its own process (logs in `logs/`), so it keeps running when the console restarts.
Or by hand, in the foreground:

```bash
.venv-i2rt/bin/python bridge/yam_bridge_server.py --can-channel mac_can:follower --leader-channel mac_can:leader --gripper linear_4310
.venv-i2rt/bin/python bridge/yam_bridge_server.py --can-channel mac_can:follower --gripper linear_4310 --no-arm   # read-only
.venv-lerobot/bin/python bridge/sim_inference.py --latency 0.21 --jitter 0.03 --exec-horizon 20                   # against --sim
```

One USB owner at a time: while a bridge runs it holds the adapters, so `mac_can.py` and `macctl motors` need it stopped.
`--no-arm` refuses every arm() and teleop. Even so, i2rt enables the motors in zero-gravity mode (no position
stiffness, gravity feedforward) and pushes the gripper both ways at start to find its limits.

Measured 2026-11-18 on the arms: i2rt's motor loop 270-281 Hz on the follower, ~210 Hz on the leader (it also reads
the handle's encoder), 0 missed replies; the bridge process 31% of one core with the follower, ~52% with both
(through the VM, QEMU alone used 120-270%). Armed with tight limits, a 0.1 rad wrist move played and returned.
Teleop: 60 s by hand, follower within 0.28 rad of the leader (median ~0.07), no stalls.

`.venv-i2rt` on the Mac is Python 3.11 via uv; `ruckig` builds from source there and needs
`--build-constraints` with `scikit-build-core<0.10`.
