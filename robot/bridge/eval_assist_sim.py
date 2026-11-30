"""An evaluation session (bridge/eval_assist.py) in the MuJoCo tape-and-bowl simulator, where the truth is known.

    python bridge/eval_assist_sim.py --scenarios pick,empty,beside,pick-continue,ctrl-c
    python bridge/eval_assist_sim.py --checkpoint <.../pretrained_model> --episodes 1-4 --max-time 60

Needs the simulator (bridge/sim_world.py, bridge/sim_rollout.py). Nothing listens on a socket
and no CAN bus is opened: the bridge's control loop (yam_bridge_server.ChunkExecutor, unchanged) runs in this process
on the simulated arm, on a virtual clock. The session is eval_assist.Session itself, with the operator played by an
"oracle" that looks at the simulator: at a freeze it waits 1.5 s, then says s if the tape lies in the bowl and c if not.

Scripted scenarios (the rollout's --policy scripted, with eval_assist_testkit's path; tape and bowl from the placement
list, the "operator" puts them there before each episode):
  pick           grasp the roll's wall, lift, carry over the bowl, let go          (a real success)
  pick-continue  the same, but the operator says c at the detection, later s by hand
  empty          shut 12 cm beside the roll, carry nothing to the bowl, open       (what the arm alone cannot tell)
  beside         grasp, carry, let go 17 cm from the bowl's centre                 (a miss)
  ctrl-c         the operator stops the session mid-episode
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_assist as ea  # noqa: E402
import eval_assist_testkit as kit  # noqa: E402

SIM = HERE  # sim_world.py and sim_rollout.py live beside this file


class Oracle:
    """The operator, with the simulator's truth: at a freeze, after ``wait`` s, s if the tape is in the bowl, else c.
    Scenario rules can override (a list of (prompt kind, condition, key) per episode, as in testkit.Operator)."""

    def __init__(self, world, judge, rules=None, wait=1.5):
        self.w, self.judge, self.wait = world, judge, wait
        self.rules = kit.Operator(rules or {})
        self.t_freeze, self.verdicts = None, []

    def in_bowl(self):
        return self.judge.in_bowl(self.w.tape_pose()[0], self.w.bowl_pos())

    def __call__(self, kind, ctx):
        k = self.rules(kind, ctx)
        if kind != "frozen":
            self.t_freeze = None
            return k
        now = time.monotonic()
        if self.t_freeze is None:
            self.t_freeze = now
        if now - self.t_freeze < self.wait:
            return None
        truth = self.in_bowl()
        self.verdicts.append({"episode": ctx["episode"] + 1, "clock": round(ctx["clock"], 2), "tape_in_bowl": truth})
        self.t_freeze = None
        return k or ("s" if truth else "c")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", default="pick,pick-continue,empty,beside,ctrl-c")
    ap.add_argument("--checkpoint", default="", help="run this policy instead of the scripted scenarios")
    ap.add_argument("--episodes", default="1-4", help="with --checkpoint: which placements")
    ap.add_argument("--placements", default=str(ea.DEFAULT_PLACEMENTS))
    ap.add_argument("--max-time", type=float, default=30.0)
    ap.add_argument("--ideal", default="", help="sim_rollout's --ideal switches, comma separated")
    ap.add_argument("--out", default="")
    ap.add_argument("--session", default="sim")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sys.path.append(str(SIM))
    import sim_rollout as sr
    import sim_world as sw
    import yam_bridge_server as ybs

    sr.refuse_if_real_bridge()
    out = Path(args.out) if args.out else Path("/tmp") / "eval_assist_sim"
    params = sw.Params.load().idealized([x for x in args.ideal.split(",") if x])
    scene = sw.Scene.load()
    world = sr.World(params, scene)
    judge = sr.Judge(scene)
    plist = ea.load_placements(args.placements)["placements"]
    scripted = not args.checkpoint
    names = args.scenarios.split(",") if scripted else []
    order = list(range(len(names))) if scripted else ea.parse_range(args.episodes, len(plist))
    q0 = np.r_[[float(v) for v in ea.START_Q.split(",")], 0.92]
    first = plist[order[0] % len(plist)]
    world.place(q0, first["tape_xy"], first["bowl_xy"])

    clock = sw.VirtualClock(world.plant, servo_dt=0.01)
    rec = sr.Recorder(world, "")
    real_time = (time.monotonic, time.sleep, time.time)
    time.monotonic, time.sleep, time.time = clock.monotonic, clock.sleep, clock.time
    ex = ybs.ChunkExecutor(world.robot, 20.0, 1.0, 2.0, 0.3, 0.05, 1.0, 1.0, 100.0)
    ex.sim, ex.channel, ex.log_dir = True, None, None
    clock.attach(ex)
    ex.start()
    clock.started()
    clock.on_tick = rec.tick

    r = ea.load_rollout(HERE / "iphumi_rollout.py")
    table = ea.Table.load()
    cam = ea.Kept(sr.SimCamera(world))
    depth = ea.Kept(sr.SimDepth(world))
    r.open_camera = lambda kind, root="", episode=0: cam
    r.IphumiUsbDepth = lambda: depth
    rng = np.random.default_rng(args.seed)
    if not scripted:
        orig = r.load_policy_client
        clients, latency = {}, sr.Latency("real", True, rng)

        def make_client(path):
            PC = orig(path)

            class Timed(PC):
                def infer(self, *a, **k):
                    t = real_time[0]()
                    res = super().infer(*a, **k)
                    time.sleep(latency.inference(real_time[0]() - t))  # the policy's time, on the virtual clock
                    return res

            def factory(*a, **k):
                key = (repr(a), repr(sorted(k.items())))
                if key not in clients:
                    clients[key] = Timed(*a, **k)
                return clients[key]

            return factory

        r.load_policy_client = make_client
        rollout_args = ["--checkpoint", args.checkpoint, "--hand-gap-open", "0.092", "--no-table-limit",
                        "--max-reach", "0.6", "--smooth-rows", "5", "--denoise-steps", "10"]
    else:
        rollout_args = ["--policy", "scripted", "--table-z=-0.022", "--table-clearance", "0.001", "--max-reach", "0.6"]
    rollout_args += ["--camera", "iphumi", "--telemetry", "", "--rollout-runs", "", f"--start-q={ea.START_Q}",
                     "--start-gripper", "0.92"]

    # Scenario rules for the operator, by episode number in this session (1-based).
    rules = {}
    for i, name in enumerate(names):
        if name == "pick-continue":
            rules[i + 1] = [("frozen", lambda c: True, "c"),
                            ("running", lambda c: c["started"] and c["clock"] > 16.0, "s")]
        if name == "ctrl-c":
            rules[i + 1] = [("running", lambda c: c["started"] and c["clock"] > 4.0, "CTRL-C")]
    oracle = Oracle(world, judge, rules)
    plist_file = out / "placements.json"
    out.mkdir(parents=True, exist_ok=True)
    # scripted: episode i of the session uses placement i (mod the list), and its own path
    places = {"placements": [plist[i % len(plist)] for i in order] if scripted else plist, "seed": 0}
    for p in places["placements"]:
        p["tape_xy"], p["bowl_xy"] = list(map(float, p["tape_xy"])), list(map(float, p["bowl_xy"]))
    plist_file.write_text(json.dumps(places))
    cfg = ea.SessionConfig(placements=plist_file, episodes=list(range(len(order))) if scripted else order,
                           max_time=args.max_time, out=out, session=args.session,
                           model=Path(args.checkpoint).parent.name if args.checkpoint else "scripted",
                           rollout_args=rollout_args, allow_sim=True)
    truths = []

    class SimSession(ea.Session):
        def wait_ready(self, idx, place):
            # the "operator" puts the tape and the bowl where the list says (the arm stays where it is)
            m, d = world.plant.model, world.plant.data
            for name, xy in (("tape", place["tape_xy"]), ("bowl", place["bowl_xy"])):
                a = m.jnt_qposadr[m.joint(f"{name}_free").id]
                dof = m.jnt_dofadr[m.joint(f"{name}_free").id]
                yaw = float(rng.uniform(0, 2 * np.pi))
                d.qpos[a:a + 3] = [xy[0], xy[1], float(scene.table_z(*xy)) + 0.0005]
                d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                d.qvel[dof:dof + 6] = 0.0
            import mujoco

            mujoco.mj_forward(m, d)
            if scripted:
                name = names[idx]
                tape, bowl = np.array(place["tape_xy"]), np.array(place["bowl_xy"])
                side = np.array([0.0, 0.0457 if tape[1] > bowl[1] else -0.0457])  # the wall away from the bowl
                if name == "empty":
                    path = kit.pick_and_place(tape, bowl, offset=(0.0, side[1] + np.sign(side[1]) * 0.08))
                elif name == "beside":
                    path = kit.pick_and_place(tape, bowl + (bowl - tape) / np.linalg.norm(bowl - tape) * 0.17,
                                              offset=tuple(side))
                else:
                    path = kit.pick_and_place(tape, bowl, offset=tuple(side))
                kit.install(r, scene.table_z, path, pitch_deg=55.0, latency=0.3)
            key = super().wait_ready(idx, place)
            self.row0 = len(rec.rows)
            return key

        def record(self, ep, place, *a, **k):
            z = np.array(rec.rows[self.row0:])[:, 3]
            truths.append({"episode": ep.index + 1, "tape_in_bowl_at_end": oracle.in_bowl(),
                           "tape_rose_mm": round(float(z.max() - z[0]) * 1000, 1)})
            return super().record(ep, place, *a, **k)

    lines = []

    def say(t):
        lines.append(t)
        print(t, file=sys.__stdout__, flush=True)

    s = SimSession(cfg, r, sr.InProcessBridge(ex), cam, ea.Keys(), ea.Sounds(False), None, oracle, out=say)
    r.YamBridge = lambda h, p: s.bridge
    try:
        with contextlib.redirect_stdout(open(out / "rollout_output.txt", "w")):
            s.run()
    finally:
        time.monotonic, time.sleep, time.time = real_time
        ex._stop.set()
        clock._go.release()
        ex.thread.join(timeout=2.0)
    res = []
    for rec_, tr in zip(s.records, truths):
        name = names[rec_["episode"] - 1] if scripted else rec_["placement_id"]
        v = [x for x in oracle.verdicts if x["episode"] == rec_["episode"]]
        res.append({"scenario": name, "outcome": rec_["outcome"], "how": rec_["how"], "active_s": rec_["active_s"],
                    "frozen_s": rec_["frozen_s"], "detections": rec_["detection_list"], "truth_at_freezes": v, **tr})
    (out / "sim_results.json").write_text(json.dumps(res, indent=1, default=ea._jsonable))
    for x in res:
        print(json.dumps(x, default=ea._jsonable))


if __name__ == "__main__":
    main()
