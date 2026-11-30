"""Measure how well the bridge's gravity compensation holds the arm, and tune it until it does.

    python bridge/gravity_check.py --table-z=-0.022          # measure, adapt the payload mass, say what to keep
    python bridge/gravity_check.py --no-adapt                # measure only

The bridge holds each joint with  torque = kp * (target - measured) + factor * g_model(q).  If the model is light
(a heavier printed part, a phone case, a cable), the position term has to make up the difference, and the joint
rests short of its target by (missing torque) / kp: sag. Friction does the same, but always against the motion.
So each test pose is approached twice, once with joints 2, 3 and 4 rising and once with them falling:

    kp * e_rising  = shortfall + friction          e = target - measured, at rest
    kp * e_falling = shortfall - friction

    shortfall = kp * (e_rising + e_falling) / 2    what the gravity feedforward is missing (N m)
    friction  = kp * (e_rising - e_falling) / 2    what no mass setting can remove (N m)

Two things can absorb a shortfall:
  the payload mass   the bridge's phone mass can be changed while it runs (set_payload). A mass at the gripper
                     changes the gravity torque of joints 2, 3 and 4 together, each by its own lever arm, so one
                     number is fitted to all of them over all poses. With --adapt (the default) it is applied in
                     small steps and the poses are measured again, up to --rounds times, until every joint's
                     shortfall is worth less than --tolerance-rad of sag. Keep it with the bridge's --phone-kg.
  the gravity factor one multiplier per joint on g_model (the bridge's --gravity-factor, read only at start-up).
                     The values that would cancel what is left are printed; restart the bridge with them and run
                     this again to check.

What it does to the arm: arms it, moves at --speed (0.3 rad/s) through four poses between the folded start and a
half-extended reach, all at least 12 cm above the table in the model, stopping about a second at each, and returns
to the first. Every move is checked against the table (--table-z, --table-clearance) and for the arm touching
itself before it is sent. Ctrl+C disarms: the arm holds where it is. Friction is reported, not changed.

Needs the bridge running on the arm. With the console open, press Arm there first: it disarms an armed bridge it
has had no input from for 5 minutes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import gravity_model as gm  # noqa: E402
import iphumi_rollout as ir  # noqa: E402
from yam_bridge_client import DEFAULT_PORT, YamBridge  # noqa: E402
from yam_console import kinematics_core as kc  # noqa: E402

# Arm joints 1-6 at each test pose (rad). Joints 2, 3 and 4 carry the gravity load; the others stay at 0.
POSES = {
    "start": [0.0, 0.30, 0.30, -0.20, 0.0, 0.0],
    "raised": [0.0, 0.65, 0.75, -0.10, 0.0, 0.0],
    "reach": [0.0, 0.90, 0.50, 0.40, 0.0, 0.0],
    "forward": [0.0, 1.10, 0.80, 0.30, 0.0, 0.0],
}
APPROACH = np.array([0.0, 0.12, 0.12, 0.12, 0.0, 0.0])  # each pose is approached from this far below, then above
LOADED = (1, 2, 3)  # indices of joints 2, 3, 4
PHONE_KG_RANGE = (0.05, 0.5)  # what the bridge accepts for the phone


def gravity_at(model, q) -> np.ndarray:
    """g_model(q) for the six arm joints, N m, as the bridge computes it."""
    full = np.zeros(model.nq)
    full[:6] = np.asarray(q, dtype=float)[:6]
    return gm.gravity(model, full)[:6]


def load_gravity_model(variant: str, payload: dict | None):
    """The bridge's gravity model with its present payload, and the same with 1 kg more on the phone's body."""
    import mujoco

    def make(extra_kg=0.0):
        model = mujoco.MjModel.from_xml_path(str(gm.model_path(variant)))
        pl = gm.Payload(model)
        if payload:
            pl.set(phone_on=payload.get("phone_on"), phone_kg=payload.get("phone_kg"), object_kg=payload.get("object_kg"))
        if extra_kg:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, gm.PHONE_BODY)
            model.body_mass[bid] += extra_kg
        return model

    return make(), make(0.1)


def rest_error(bridge, settle: float, window: float = 0.3) -> tuple:
    """(target - measured, measured joints), averaged over the last ``window`` s of ``settle`` s standing still.
    state() is called throughout, which also tells the bridge this client is alive."""
    t_end = time.monotonic() + settle
    errs, qs = [], []
    while time.monotonic() < t_end:
        st = bridge.state()
        if not st["armed"]:
            raise RuntimeError("the bridge was disarmed while the arm was settling. " + ir.DISARMED_BY_OTHER)
        if t_end - time.monotonic() <= window:
            errs.append(np.asarray(st["target"], float)[:6] - np.asarray(st["joint_pos"], float)[:6])
            qs.append(np.asarray(st["joint_pos"], float)[:6])
        time.sleep(0.02)
    return np.mean(errs, axis=0), np.mean(qs, axis=0)


def clear_of_itself(arm, q_from, q_to, steps: int = 12) -> bool:
    """No more contacts anywhere along the straight joint-space move than the arm has standing at its start."""
    import mujoco

    def contacts(q):
        arm.data.qpos[:] = arm.full_q(np.asarray(q, float)[:6])
        mujoco.mj_forward(arm.model, arm.data)
        return int(arm.data.ncon)

    base = contacts(q_from)
    return all(contacts(q_from + (q_to - q_from) * s) <= base for s in np.linspace(0, 1, steps + 1)[1:])


class Stop(RuntimeError):
    """The caller's stop flag was set."""


def measure(bridge, arm, table, hz, speed, settle, say=print, progress=None, stop=None, poses=None, approach=None,
            via=None, check=None) -> dict:
    """One pass over POSES: {"q": [P,6] measured joints at rest, "rising": [P,6], "falling": [P,6] errors (rad)}.
    progress(event dict), if given, hears each pose and side as it starts; stop(), if given, is checked before
    every move.

    poses ({name: joints}), approach ({name: offset}) and via ({name: [joints, ...] passed through on the way to
    that pose}) replace POSES, APPROACH and the direct moves; check(q_from, q_to), if given, returns why a move may
    not be sent (or None), on top of the table and self-contact checks."""
    out = {"q": [], "rising": [], "falling": [], "names": []}
    note = progress or (lambda event: None)
    poses = POSES if poses is None else poses

    def go(q_goal):
        if stop is not None and stop():
            raise Stop("Stop was pressed")
        q_goal = np.asarray(q_goal, float)
        q_now = np.asarray(bridge.state()["target"], float)[:6]
        if not clear_of_itself(arm, q_now, q_goal):
            raise RuntimeError(f"the move to {np.round(q_goal, 2).tolist()} would bring the arm against itself in "
                               "the model: not sent")
        problem = check(q_now, q_goal) if check is not None else None
        if problem:
            raise RuntimeError(f"the move to {np.round(q_goal, 2).tolist()} {problem}: not sent")
        ir.move_to(bridge, q_goal, hz, speed=speed, table=table)

    for name, q in poses.items():
        q = np.asarray(q, float)
        d = APPROACH if approach is None else np.asarray(approach[name], float)
        for q_via in (via or {}).get(name, []):
            go(q_via)
        note({"event": "pose", "pose": name, "side": "rising"})
        go(q - d)
        go(q)
        e_up, q_up = rest_error(bridge, settle)
        note({"event": "pose", "pose": name, "side": "falling"})
        go(q + d)
        go(q)
        e_dn, q_dn = rest_error(bridge, settle)
        out["names"].append(name)
        out["q"].append((q_up + q_dn) / 2)
        out["rising"].append(e_up)
        out["falling"].append(e_dn)
        say(f"  {name:8s} error rising {np.round(e_up[list(LOADED)], 4).tolist()}  "
            f"falling {np.round(e_dn[list(LOADED)], 4).tolist()} rad (joints 2, 3, 4)")
    return {k: (np.array(v) if k != "names" else v) for k, v in out.items()}


def analyse(meas: dict, kp: np.ndarray, factor: np.ndarray, model, model_plus) -> dict:
    """Shortfall and friction per pose and joint (N m), the model's gravity there, and the two fits."""
    kp, factor = np.asarray(kp, float)[:6], np.asarray(factor, float)[:6]
    short = kp * (meas["rising"] + meas["falling"]) / 2  # [P,6]
    fric = kp * (meas["rising"] - meas["falling"]) / 2
    g = np.array([gravity_at(model, q) for q in meas["q"]])
    per_kg = np.array([gravity_at(model_plus, q) for q in meas["q"]]) - g
    per_kg = per_kg / 0.1 * factor  # what 1 kg more on the phone adds to the FEEDFORWARD, N m per kg
    j = list(LOADED)
    w = 1.0 / kp[j] ** 2  # weigh each joint by the sag its shortfall causes, not by its torque
    num = float((w * short[:, j] * per_kg[:, j]).sum())
    den = float((w * per_kg[:, j] ** 2).sum())
    kg = num / den if den > 0 else 0.0
    cost = float((w * short[:, j] ** 2).sum())
    cost_after = float((w * (short[:, j] - kg * per_kg[:, j]) ** 2).sum())
    dfac = np.zeros(6)
    for i in j:  # per joint: the multiplier change that best cancels its shortfall over the poses
        gg = float((g[:, i] ** 2).sum())
        dfac[i] = float((short[:, i] * g[:, i]).sum()) / gg if gg > 1e-6 else 0.0
    return {"shortfall": short, "friction": fric, "g": g, "per_kg": per_kg, "kg": kg,
            "explained": 1.0 - cost_after / cost if cost > 0 else 0.0, "dfactor": dfac,
            "sag_rad": np.abs(short[:, j]).max(axis=0) / kp[j]}


def report(meas: dict, res: dict, say=print) -> None:
    say("  pose      |  gravity shortfall, N m (j2  j3  j4)  |  friction, N m (j2  j3  j4)  | model gravity (j2  j3  j4)")
    for p, name in enumerate(meas["names"]):
        s, f, g = res["shortfall"][p], res["friction"][p], res["g"][p]
        say(f"  {name:9s} |        {s[1]:+6.2f} {s[2]:+6.2f} {s[3]:+6.2f}          |     {f[1]:5.2f} {f[2]:5.2f} {f[3]:5.2f}      "
            f"|   {g[1]:+6.2f} {g[2]:+6.2f} {g[3]:+6.2f}")
    say(f"  largest sag this leaves at rest, joints 2, 3, 4: {np.round(res['sag_rad'], 4).tolist()} rad")


def calibrate(bridge, arm, table, hz, kp, factor, payload, end_effector, adapt=True, rounds=4, tolerance=0.006,
              speed=0.3, settle=1.2, say=print, progress=None, stop=None) -> dict:
    """The closed loop on an armed bridge: to the start pose, then up to ``rounds`` passes of measure, analyse and
    (with ``adapt`` and a payload to change) set the fitted phone mass in steps of at most 50 g, until every joint's
    sag is within ``tolerance`` rad; then back to the start pose. Arms nothing and disarms nothing.

    say(text) gets every line the terminal script prints. progress(event dict), if given, also hears each pass,
    pose and fit as data. stop(), if given, is checked before every move and payload step.
    Returns {"verdict", "history" (one dict per pass), "payload" (the bridge's, as last read), "reason"}."""
    note = progress or (lambda event: None)
    j = list(LOADED)
    can_adapt = adapt and payload is not None
    history, verdict, reason = [], "not finished", ""
    try:
        ir.move_to(bridge, np.asarray(POSES["start"], float), hz, speed=speed, table=table)
        for rnd in range(1, max(1, rounds) + 1):
            model, model_plus = load_gravity_model(end_effector, payload)
            say(f"\nPass {rnd}: phone mass in the model {payload['phone_kg'] * 1000:.0f} g" if payload else f"\nPass {rnd}")
            note({"event": "pass", "pass": rnd, "rounds": max(1, rounds),
                  "phone_kg": payload["phone_kg"] if payload else None})
            meas = measure(bridge, arm, table, hz, speed, settle, say, progress=note, stop=stop)
            res = analyse(meas, kp, factor, model, model_plus)
            report(meas, res, say)
            history.append({"phone_kg": payload["phone_kg"] if payload else np.nan, **meas, **res})
            fit = {"event": "analysed", "pass": rnd, "poses": list(meas["names"]),
                   "shortfall": res["shortfall"][:, j].tolist(), "friction": res["friction"][:, j].tolist(),
                   "sag_rad": res["sag_rad"].tolist(), "tolerance_rad": float(tolerance),
                   "explained": float(res["explained"]), "fit_kg": float(res["kg"]), "next_kg": None}
            if np.all(res["sag_rad"] <= tolerance):
                verdict = "calibrated"
                note(fit)
                break
            if not can_adapt:
                verdict = "measured only"
                note(fit)
                break
            if rnd >= rounds:  # never leave a setting that has not been measured
                verdict = "still off after the last pass"
                note(fit)
                break
            if res["explained"] < 0.25:
                verdict = "a payload mass does not explain it"
                say(f"  A different phone mass would remove only {res['explained'] * 100:.0f}% of the shortfall: "
                    "it is not a payload-mass error.")
                note(fit)
                break
            new = float(np.clip(payload["phone_kg"] + 0.8 * res["kg"], *PHONE_KG_RANGE))
            if abs(new - payload["phone_kg"]) < 0.003:
                verdict = "the phone mass is at its limit" if new in PHONE_KG_RANGE else "no further change helps"
                note(fit)
                break
            say(f"  One mass fits {res['explained'] * 100:.0f}% of it: {res['kg'] * 1000:+.0f} g at the phone. "
                f"Setting the phone to {new * 1000:.0f} g (in steps) and measuring again.")
            note({**fit, "next_kg": new})
            cur = payload["phone_kg"]
            while abs(new - cur) > 1e-6:  # at most 50 g at a time: each step shifts the feedforward by a fraction of 1 N m
                if stop is not None and stop():
                    raise Stop("Stop was pressed")
                cur = float(np.clip(new, cur - 0.05, cur + 0.05))
                r = bridge.set_payload(phone_kg=cur)
                if r.get("refused"):
                    raise RuntimeError(f"the bridge refused the phone mass: {r['refused']}")
                t_end = time.monotonic() + 0.4
                while time.monotonic() < t_end:
                    bridge.state()
                    time.sleep(0.02)
            payload = bridge.state()["payload"]
        ir.move_to(bridge, np.asarray(POSES["start"], float), hz, speed=speed, table=table)
    except KeyboardInterrupt:
        say("interrupted")
        verdict = "interrupted"
    except RuntimeError as exc:
        say(f"Stopped: {exc}")
        verdict, reason = "stopped", str(exc)
    return {"verdict": verdict, "history": history, "payload": payload, "reason": reason}


def summarize(history: list, verdict: str, kp, factor, payload, tolerance: float) -> dict:
    """What the last pass leaves, for print_result and for keeping: joints 2, 3, 4 throughout."""
    kp, factor = np.asarray(kp, float)[:6], np.asarray(factor, float)[:6]
    last = history[-1]
    j = list(LOADED)
    fr = np.median(last["friction"][:, j], axis=0)
    suggest = bool(np.any(np.abs(last["dfactor"][j]) >= 0.02))
    return {"verdict": verdict, "shortfall_nm": np.abs(last["shortfall"][:, j]).max(axis=0), "sag_rad": last["sag_rad"],
            "tolerance_rad": tolerance, "friction_nm": fr, "friction_rad": fr / kp[j], "payload": payload,
            "factor": factor, "suggested_factor": factor + last["dfactor"] if suggest else None}


def print_result(r: dict, say=print) -> None:
    say(f"\nResult: {r['verdict']}.")
    say(f"  Gravity shortfall left, worst pose, joints 2, 3, 4: "
        f"{np.round(r['shortfall_nm'], 2).tolist()} N m "
        f"= {np.round(r['sag_rad'], 4).tolist()} rad of sag (tolerance {r['tolerance_rad']} rad)")
    say(f"  Friction, joints 2, 3, 4: {np.round(r['friction_nm'], 2).tolist()} N m "
        f"= up to {np.round(r['friction_rad'], 4).tolist()} rad either side of the target. No mass or factor "
        "setting removes this.")
    payload = r["payload"]
    if payload:
        say(f"  Phone mass now in the bridge: {payload['phone_kg'] * 1000:.0f} g. It lasts until the bridge "
            f"restarts; to keep it, start the bridge with --phone-kg {payload['phone_kg']:.3f}")
    if r["suggested_factor"] is not None:
        say("  Gravity factors that would cancel what is left (one per joint, start-up only): "
            f"--gravity-factor {','.join(f'{v:.2f}' for v in r['suggested_factor'])}")
        say("  Restart the bridge with them, run this again, and trust them only if the shortfall then reads "
            "near zero at every pose.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--end-effector", default="umi_phone_plate_20deg")
    p.add_argument("--no-adapt", action="store_true", help="measure and report only: change nothing on the bridge")
    p.add_argument("--rounds", type=int, default=4, help="most measure-and-adjust passes")
    p.add_argument("--tolerance-rad", type=float, default=0.006,
                   help="done when every joint's gravity shortfall is worth less than this much sag")
    p.add_argument("--speed", type=float, default=0.3, help="peak joint speed of the moves, rad/s")
    p.add_argument("--settle", type=float, default=1.2, help="seconds to stand at each pose before reading it")
    p.add_argument("--table-z", type=float, default=0.0, help="table surface in the arm base frame, m")
    p.add_argument("--table-clearance", type=float, default=0.05, help="closest any part may come to the table, m")
    p.add_argument("--out", default="gravity_check.npz")
    args = p.parse_args()

    bridge = YamBridge(args.host, args.port)
    info = bridge.info()
    hz = float(info["hz"])
    gains = info.get("gains") or {}
    if "kp" not in gains or "gravity_comp_factor" not in gains:
        sys.exit("This bridge does not report its gains (kp, gravity_comp_factor): nothing to measure against.")
    kp, factor = np.asarray(gains["kp"], float)[:6], np.asarray(gains["gravity_comp_factor"], float)[:6]
    st = bridge.state()
    if not st.get("robot_ok", True) or st.get("teleop"):
        sys.exit("The bridge is in teleop or its robot has stopped: not started.")
    payload = st.get("payload")
    arm = kc.load_arm(end_effector=args.end_effector)
    table = ir.TableGuard(arm, args.table_z, args.table_clearance)
    print(f"Bridge gains: kp {kp.tolist()}, gravity factor {factor.tolist()}"
          + (" (simulated arm)" if info.get("sim") else ""))
    print("Payload in the bridge's gravity model: "
          + (f"phone {'on' if payload['phone_on'] else 'off'}, {payload['phone_kg'] * 1000:.0f} g "
             f"(nominal {payload['phone_nominal_kg'] * 1000:.0f} g), held object {payload['object_kg'] * 1000:.0f} g"
             if payload else "i2rt's stock model, which this script cannot change"))

    res = bridge.arm()
    if res.get("refused"):
        sys.exit(f"The bridge refused to arm: {res['refused']}")
    try:
        out = calibrate(bridge, arm, table, hz, kp, factor, payload, args.end_effector, adapt=not args.no_adapt,
                        rounds=args.rounds, tolerance=args.tolerance_rad, speed=args.speed, settle=args.settle)
    finally:
        bridge.disarm()  # the arm holds where it is
    history = out["history"]

    if history:
        print_result(summarize(history, out["verdict"], kp, factor, out["payload"], args.tolerance_rad))
        cols = {k: np.array([h[k] for h in history]) for k in ("phone_kg", "q", "rising", "falling", "shortfall",
                                                               "friction", "g", "per_kg", "kg", "explained", "dfactor")}
        np.savez(args.out, kp=kp, factor=factor, poses=np.array(list(POSES.values())), **cols)
        print(f"Saved the measurements to {args.out}")
    bridge.close()


if __name__ == "__main__":
    main()
