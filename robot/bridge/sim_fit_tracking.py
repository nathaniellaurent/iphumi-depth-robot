"""Fit the simulated arm's tracking (sim_world.Plant) to the real rollout logs, and report how well it matches.

    python bridge/sim_fit_tracking.py --fit            fit on the training runs, write bridge/sim_params.json
    python bridge/sim_fit_tracking.py                  only evaluate the current sim_params.json on the held-out runs

Each real log has, per 50 ms bridge step, what the bridge sent (target, velocity feed-forward) and what the arm
measured. The bridge sends at 100 Hz, interpolating between steps; ``servo_commands`` rebuilds those 100 Hz commands
from the logged ``desired`` rows exactly as ChunkExecutor does (linear between steps, then the per-tick speed limit,
then the feed-forward), so the replay drives the sim with what the real motors got. The sim starts at the first
measured pose and runs open loop from there: nothing is reset along the way.

Fitted per arm joint: rotor inertia (armature), dry friction, viscous damping, and a gravity mismatch (a share of
the joint's gravity torque plus a constant); shared: the command and measurement delays of the CAN loop; and the
gripper's stiffness, damping and friction. kp and kd stay i2rt's. Reported on runs not used for fitting: the
fingertip position error (mm, FK of measured joints, real vs sim) and each joint's lag behind its target (ms).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import sim_world as sw  # noqa: E402

RUNS = HERE.parent / "runs"
HZ, SUB = 20.0, 5
STEP_LIMIT = np.r_[np.full(6, 1.0 / HZ), 2.0 / HZ]  # the bridge's defaults: 1 rad/s, gripper 2 per s
FIT_KEYS = ["armature", "frictionloss", "damping", "grav_scale", "grav_offset"]
LO = {"armature": 0.0005, "frictionloss": 0.0, "damping": 0.0, "grav_scale": -0.6, "grav_offset": -1.5}
HI = {"armature": 0.3, "frictionloss": 4.0, "damping": 3.0, "grav_scale": 0.6, "grav_offset": 1.5}
LEVER = np.array([0.45, 0.40, 0.30, 0.15, 0.10, 0.10])  # m from each joint to the fingertips, to weigh rad as mm


def servo_commands(desired: np.ndarray, target0: np.ndarray):
    """(pos, vel) per 10 ms servo tick from the logged desired rows, as ChunkExecutor._loop computes them."""
    n = len(desired)
    lim = STEP_LIMIT / SUB
    pos, vel = np.zeros(((n - 1) * SUB, 7)), np.zeros(((n - 1) * SUB, 7))
    tgt = target0.copy()
    for k in range(n - 1):
        a, b = desired[k], desired[k + 1]
        slope = (b - a) * HZ
        for j in range(SUB):
            want = a + j / SUB * (b - a)
            delta = want - tgt
            limited = np.clip(delta, -lim, lim)
            rl = np.any(np.abs(limited - delta) > 1e-9)
            tgt = tgt + limited
            v = slope if not rl else limited * HZ * SUB
            v = np.clip(v, -STEP_LIMIT * HZ, STEP_LIMIT * HZ)
            v[6] = 0.0
            pos[k * SUB + j], vel[k * SUB + j] = tgt, v
    return pos, vel


def segments(run: str, length: float = 20.0, burn: float = 1.0):
    """Windows of a run where every step was logged and the arm moved: (name, measured, desired, target)."""
    d = np.load(RUNS / f"iphumi_rollout-{run}.npz")
    st = d["step"]
    if len(st) < 100:
        return []
    out = []
    L = int(length * HZ)
    i = 0
    while i + L <= len(st):
        sl = slice(i, i + L)
        if np.all(np.diff(st[sl]) == 1):
            M = d["measured"][sl]
            if np.ptp(M[:, :6], axis=0).max() > 0.05:
                out.append((f"{run}:{i}", M, d["desired"][sl], d["target"][sl]))
        i += L
    return out


_PLANT = None


def _plant():
    global _PLANT
    if _PLANT is None:
        _PLANT = sw.Plant(sw.Params.load(None), scene=None, background=False)
    return _PLANT


def simulate(params: sw.Params, M: np.ndarray, D: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Predicted measured rows for one window."""
    pl = _plant()
    pl.set_params(params)
    pl.t = 0.0
    pl.reset(M[0])
    pos, vel = servo_commands(D, T[0])
    pred = np.zeros_like(M)
    pred[0] = M[0]
    dt = 1.0 / (HZ * SUB)
    for m in range(len(pos)):
        if m % SUB == 0 and m > 0:
            pred[m // SUB] = pl.measured()
        pl.command(pos[m], vel[m])
        pl.advance(dt)
    pred[-1] = pl.measured()
    return pred


def vec_to_params(x: np.ndarray, base: sw.Params) -> sw.Params:
    p = sw.Params(**{k: v for k, v in asdict(base).items()})
    i = 0
    for k in FIT_KEYS:
        setattr(p, k, [float(v) for v in x[i:i + 6]])
        i += 6
    p.cmd_delay, p.meas_delay = float(x[i]), float(x[i + 1])
    p.gripper_kp, p.gripper_kv, p.gripper_friction = float(x[i + 2]) * 1e4, float(x[i + 3]) * 10, float(x[i + 4])
    return p


def params_to_vec(p: sw.Params) -> np.ndarray:
    return np.r_[[v for k in FIT_KEYS for v in getattr(p, k)], p.cmd_delay, p.meas_delay,
                 p.gripper_kp / 1e4, p.gripper_kv / 10, p.gripper_friction]


def bounds():
    lo = [LO[k] for k in FIT_KEYS for _ in range(6)] + [0.0, 0.0, 0.3, 0.5, 0.0]
    hi = [HI[k] for k in FIT_KEYS for _ in range(6)] + [0.03, 0.03, 6.0, 30.0, 15.0]
    return np.array(lo), np.array(hi)


_SEGS = None


def _init(segs):
    global _SEGS
    _SEGS = segs


def _resid_one(args):
    x, idx, base = args
    p = vec_to_params(x, base)
    _, M, D, T = _SEGS[idx]
    pred = simulate(p, M, D, T)
    burn = int(1.0 * HZ)
    e = (pred[burn:] - M[burn:])
    return np.c_[e[:, :6] * LEVER * 1000, e[:, 6] * 94.0 * 0.5].ravel()  # mm at the fingertips, gripper mm per finger


def pick_runs():
    names = sorted(Path(f).stem.split("-", 1)[1] for f in glob.glob(str(RUNS / "iphumi_rollout-*.npz")))
    long = [r for r in names if len(np.load(RUNS / f"iphumi_rollout-{r}.npz")["step"]) >= 400]
    train = long[::3]
    held = [r for r in long if r not in train]
    return train, held


def lag_ms(M, T, j):
    """Shift (ms) of the target that best explains the measured joint (searched in 5 ms steps)."""
    best = None
    k = np.arange(10, len(T))
    for s in np.arange(0, 6.01, 0.1):
        Ts = np.interp(k - s, np.arange(len(T)), T[:, j])
        r = np.sqrt(np.mean((M[k, j] - Ts) ** 2))
        if best is None or r < best[0]:
            best = (r, s)
    return best[1] * 1000 / HZ


def evaluate(params: sw.Params, runs, out_json: Path, max_per_run: int = 3):
    from yam_console import kinematics_core as kc

    arm = kc.load_arm(end_effector=sw.END_EFFECTOR)
    rows = []
    errs, joint_err, lags_r, lags_s, sag_r, sag_s, grip = [], [], [], [], [], [], []
    for r in runs:
        for name, M, D, T in segments(r)[:max_per_run]:
            pred = simulate(params, M, D, T)
            b = int(1.0 * HZ)
            pr = np.array([kc.fk(arm, q[:6])[:3, 3] for q in pred[b:]])
            re = np.array([kc.fk(arm, q[:6])[:3, 3] for q in M[b:]])
            tg = np.array([kc.fk(arm, q[:6])[:3, 3] for q in T[b:]])
            e = np.linalg.norm(pr - re, axis=1) * 1000
            errs.append(e)
            joint_err.append(np.abs(pred[b:, :6] - M[b:, :6]))
            lags_r.append([lag_ms(M, T, j) for j in range(7)])
            lags_s.append([lag_ms(pred, T, j) for j in range(7)])
            sag_r.append((M[b:] - T[b:]).mean(0))
            sag_s.append((pred[b:] - T[b:]).mean(0))
            grip.append(np.abs(pred[b:, 6] - M[b:, 6]))
            rows.append({"window": name, "tcp_err_mm_rms": float(np.sqrt(np.mean(e ** 2))),
                         "tcp_err_mm_p95": float(np.percentile(e, 95)),
                         "track_err_mm_real_rms": float(np.sqrt(np.mean(np.sum((re - tg) ** 2, 1))) * 1000),
                         "track_err_mm_sim_rms": float(np.sqrt(np.mean(np.sum((pr - tg) ** 2, 1))) * 1000)})
    e = np.concatenate(errs)
    out = {"runs": runs, "windows": len(rows), "seconds": float(len(e) / HZ),
           "tcp_err_mm": {"rms": float(np.sqrt(np.mean(e ** 2))), "median": float(np.median(e)),
                          "p95": float(np.percentile(e, 95)), "max": float(e.max())},
           "tracking_err_mm_rms": {"real": float(np.median([r["track_err_mm_real_rms"] for r in rows])),
                                   "sim": float(np.median([r["track_err_mm_sim_rms"] for r in rows]))},
           "joint_err_mrad_rms": (np.sqrt(np.mean(np.concatenate(joint_err) ** 2, 0)) * 1000).round(2).tolist(),
           "lag_ms_real_median": np.median(lags_r, 0).round(0).tolist(),
           "lag_ms_sim_median": np.median(lags_s, 0).round(0).tolist(),
           "sag_mrad_real_median": (np.median(sag_r, 0) * 1000).round(2).tolist(),
           "sag_mrad_sim_median": (np.median(sag_s, 0) * 1000).round(2).tolist(),
           "gripper_err_rms": float(np.sqrt(np.mean(np.concatenate(grip) ** 2))),
           "per_window": rows}
    out_json.write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-nfev", type=int, default=12)
    ap.add_argument("--out", default=str(sw.SIM_OUT / "fit"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, held = pick_runs()
    print(f"training runs ({len(train)}): {train}\nheld-out runs ({len(held)}): {held}")
    params = sw.Params.load()
    if args.fit:
        from scipy.optimize import least_squares

        segs = [s for r in train for s in segments(r)[:2]]
        print(f"{len(segs)} training windows of 20 s")
        base = sw.Params.load(None)
        x0 = params_to_vec(params)
        lo, hi = bounds()
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        pool = Pool(args.workers, initializer=_init, initargs=(segs,))
        calls = {"n": 0}

        def resid(x):
            parts = pool.map(_resid_one, [(x, i, base) for i in range(len(segs))])
            r = np.concatenate(parts)
            calls["n"] += 1
            if calls["n"] % 10 == 1:
                print(f"  eval {calls['n']}: rms {np.sqrt(np.mean(r ** 2)):.2f} mm", flush=True)
            return r

        t = time.time()
        r0 = resid(x0)
        print(f"start: rms {np.sqrt(np.mean(r0 ** 2)):.2f} mm ({time.time() - t:.1f} s per evaluation)")
        sol = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", diff_step=0.05, max_nfev=args.max_nfev,
                            loss="soft_l1", f_scale=5.0, verbose=1)
        params = vec_to_params(sol.x, base)
        params.fit = {"train_runs": train, "windows": len(segs), "rms_mm_start": float(np.sqrt(np.mean(r0 ** 2))),
                      "rms_mm_end": float(np.sqrt(np.mean(sol.fun ** 2))), "nfev": int(sol.nfev),
                      "when": time.strftime("%Y-%m-%d %H:%M")}
        params.save()
        pool.close()
        print(f"fit: rms {params.fit['rms_mm_start']:.2f} -> {params.fit['rms_mm_end']:.2f} mm; saved {sw.PARAMS_FILE}")
    res = evaluate(params, held, out / "tracking_heldout.json")
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_window", "runs")}, indent=1))


if __name__ == "__main__":
    main()
