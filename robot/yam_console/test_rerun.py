"""Re-running a rollout on the arm: the speed profiles, the path a rollout played, and the pause / return / step
behaviour against a fake bridge that plays submitted rows one per step, as the real one does."""

from pathlib import Path

import numpy as np
import pytest

from yam_console import rerun as rr
from yam_console.arm_link import LinkState

ROLLOUTS = sorted(p for p in rr.ROLLOUTS.glob("*.json") if p.name != "index.json") if rr.ROLLOUTS.exists() else []


# ------------------------------------------------------------------ profiles


@pytest.mark.parametrize("goal,v_max", [(49.0, 1.0), (49.0, 0.5), (3.0, 1.0), (0.4, 0.08)])
def test_profile_lands_on_goal_within_limits(goal, v_max):
    prog = np.array([0.0] + rr.profile(0.0, 0.0, goal, v_max, rr.ACCEL if v_max > 0.1 else rr.STEP_ACCEL))
    v = np.diff(prog)
    a = rr.ACCEL if v_max > 0.1 else rr.STEP_ACCEL
    assert prog[-1] == pytest.approx(goal)
    assert np.all(v >= -1e-12) and v.max() <= v_max + 1e-9
    assert np.abs(np.diff(v)).max() <= a + 1e-9 or len(v) < 3  # no step change in speed bigger than the ramp


def test_profile_turns_round_when_moving_away():
    prog = rr.profile(10.0, 1.0, 5.0, 0.5, rr.ACCEL)
    assert max(prog) > 10.0 and prog[-1] == pytest.approx(5.0)


def test_stop_distance_full_and_half():
    assert rr.stop_ahead(1.0) == pytest.approx(4.5, abs=0.6)  # about 5 actions at full speed
    assert rr.stop_ahead(0.5) == pytest.approx(1.0, abs=0.3)
    assert rr.stop_ahead(0.0) == 0.0


def test_sample_is_joint_space_linear():
    q = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 2.0]])
    np.testing.assert_allclose(rr.sample(q, np.array([0.0, 0.5, 1.5, 2.0, 9.0])), [[0, 0], [0.5, 1], [2, 2], [3, 2], [3, 2]])


# ------------------------------------------------------------------ rollouts


@pytest.mark.skipif(not ROLLOUTS, reason="no rollouts in runs/rollouts (python -m yam_console.mock_rollout <demo>)")
def test_commanded_is_what_each_chunk_played():
    r = rr.load_rollout(ROLLOUTS[0].stem)
    q = rr.commanded(r)
    assert q.shape == (r["steps"], len(r["measured"][0]))
    for k, c in enumerate(r["chunks"]):
        end = r["chunks"][k + 1]["land_step"] if k + 1 < len(r["chunks"]) else r["steps"]
        for t in range(c["land_step"], end):
            row0 = c.get("start_step", c["obs_step"])  # a policy run's first chunk starts after its observation
            np.testing.assert_allclose(q[t], c["q"][min(t - row0, r["H"] - 1)])


@pytest.mark.skipif(not ROLLOUTS, reason="no rollouts")
def test_chunk_scope_is_the_steps_it_played():
    r = rr.load_rollout(ROLLOUTS[0].stem)
    c0, c1 = r["chunks"][0], r["chunks"][1]
    p = rr.path_from_rollout(r, ROLLOUTS[0].stem, "chunk", c0["id"])
    assert p.step0 == c0["land_step"] and p.n == c1["land_step"] - c0["land_step"]


# ------------------------------------------------------------------ against a fake bridge


class FakeLink:
    """Plays submitted rows one per step, holding the last; Send jumps straight to its goal."""

    def __init__(self, dof=7, hz=20.0, limit=1.0):
        self.state = LinkState(connected=True, armed=True, step=100, target=np.zeros(dof),
                               info={"hz": hz, "num_dofs": dof, "gripper_index": dof - 1,
                                     "step_limit": [limit / hz] * dof})
        self._own_starts, self.plan, self.submits = set(), None, []

    def snapshot(self):
        return self.state

    def bridge_step(self):
        return self.state.step

    def submit(self, start, traj, what):
        traj = np.asarray(traj)
        if self.plan is not None:
            ps, pt = self.plan  # the replacement must agree with what was playing for the steps it overlaps
            for j in range(min(rr.LEAD + 1, len(traj))):
                if 0 <= start + j - ps < len(pt):
                    np.testing.assert_allclose(traj[j], pt[start + j - ps], atol=1e-9)
        self.plan = (start, traj)
        self.submits.append(what)
        self._own_starts.add(start)
        self.state.plan_start, self.state.plan_end = start, start + len(traj)
        return {"accepted": True}

    def send(self, q, speed, include_gripper=False):
        self.state.target = np.asarray(q, dtype=float).copy()
        self.state.plan_start, self.state.plan_end = self.state.step, self.state.step  # done at once
        self._own_starts.add(self.state.step)
        return True

    def advance(self, n, rerun):
        for _ in range(n):
            self.state.step += 1
            if self.plan is not None:
                start, traj = self.plan
                self.state.target = traj[min(max(self.state.step - start, 0), len(traj) - 1)].copy()
            rerun.update()


def straight_path(n=60, dof=7):
    q = np.zeros((n, dof))
    q[:, 0] = np.linspace(0.0, 0.6, n)  # 0.6 rad over n steps: well under 1 rad/s at 20 Hz
    return rr.Path("test", "run", None, q, 0, 20.0, "umi_phone_plate_20deg")


def started(path):
    link = FakeLink()
    r = rr.Rerun(link)
    assert r.load(path) and r.to_start(0.25)
    r.update()
    assert r.status == "ready" and r.p == 0.0
    return link, r


def test_play_reaches_the_end():
    path = straight_path()
    link, r = started(path)
    r.set_speed("full")
    assert r.play()
    link.advance(200, r)
    assert r.status == "done" and r.p == pytest.approx(path.n - 1)
    np.testing.assert_allclose(link.state.target, path.q[-1])


def test_pause_stops_ahead_on_the_path_then_returns():
    path = straight_path()
    link, r = started(path)
    r.set_speed("full")
    r.play()
    link.advance(25, r)
    paused_at = r.p
    v = r.v
    assert r.pause()
    link.advance(40, r)
    assert r.status == "stopped"
    # stopped a few actions on, on the path: the LEAD steps still at speed, then the slowing ramp
    assert r.p == pytest.approx(paused_at + rr.LEAD * v + rr.stop_ahead(v), abs=1.0)
    on_path = rr.sample(path.q, np.array([r.p]))[0]
    np.testing.assert_allclose(link.state.target, on_path, atol=1e-9)
    assert r.return_to_pause()
    link.advance(100, r)
    assert r.status == "stopped" and r.p == pytest.approx(r.pause_p, abs=1e-6)


def test_pause_can_return_by_itself():
    path = straight_path()
    link, r = started(path)
    r.set_on_pause("return")
    r.play()
    link.advance(30, r)
    r.pause()
    link.advance(150, r)
    assert r.status == "stopped" and r.p == pytest.approx(r.pause_p, abs=1e-6)
    assert link.submits == ["replay", "pause", "return"]


def test_half_speed_takes_twice_as_long():
    path = straight_path()
    times = {}
    for speed in ("full", "half"):
        link, r = started(path)
        r.set_speed(speed)
        r.play()
        n = 0
        while r.status == "playing":
            link.advance(1, r)
            n += 1
        times[speed] = n
    assert times["half"] == pytest.approx(2 * times["full"], rel=0.15)


def test_step_moves_one_action():
    path = straight_path()
    link, r = started(path)
    assert r.step(+1)
    link.advance(40, r)
    assert r.p == pytest.approx(1.0)
    assert r.step(-1)
    link.advance(40, r)
    assert r.p == pytest.approx(0.0)
    assert not r.step(-1)  # already at the first action


def test_refuses_what_the_bridge_would_rate_limit():
    q = np.zeros((20, 7))
    q[:, 0] = np.linspace(0.0, 1.5, 20)  # 1.5 rad in 0.95 s: over the 1 rad/s limit at full speed, under it at half
    path = rr.Path("fast", "run", None, q, 0, 20.0, "x")
    link, r = started(path)
    r.set_speed("full")
    assert not r.play() and "speed limit" in r.message
    r.set_speed("half")
    assert r.play()  # at half speed it fits


def test_fit_plays_a_too_fast_path_as_fast_as_the_bridge_allows():
    q = np.zeros((40, 7))
    q[:, 0] = np.linspace(0.0, 6.0, 40)  # 3.1 rad/s as recorded: over the limit at full and at half speed
    q[:, 6] = np.linspace(0.0, 1.0, 40)  # the gripper does not count
    path = rr.Path("demo", "run", None, q, 0, 20.0, "x")
    fit = rr.fit_speed(q, np.full(7, 0.05), 6)
    assert fit == pytest.approx(0.999 * 0.05 * rr.SPEED_MARGIN / (6.0 / 39))
    link, r = started(path)
    for speed in ("full", "half"):
        r.set_speed(speed)
        assert not r.play() and "Fit" in r.message
    r.set_speed("fit")
    assert r.view()["fit_speed"] == pytest.approx(fit)
    assert r.play() and f"{fit:.2f} of the recorded speed" in r.message
    traj = link.plan[1]
    assert np.abs(np.diff(traj[:, :6], axis=0)).max() <= 0.05 * rr.SPEED_MARGIN + 1e-12  # every step under the limit
    link.advance(len(traj) + 2, r)
    assert r.status == "done" and r.p == pytest.approx(39.0)
    np.testing.assert_allclose(link.state.target, q[-1])
    assert len(traj) > 39 / fit  # slowed over the whole path, not cut short


def test_fit_leaves_a_slow_path_at_its_recorded_speed():
    path = straight_path()
    assert rr.fit_speed(path.q, np.full(7, 0.05), 6) == 1.0
    link, r = started(path)
    r.set_speed("fit")
    assert r.play() and "full speed" in r.message


def test_disarm_while_playing_stops_following():
    path = straight_path()
    link, r = started(path)
    r.play()
    link.advance(10, r)
    link.state.armed = False
    r.update()
    assert r.status == "stopped" and r.p is None and not r.play()


def test_move_to_start_waits_for_the_poll_to_see_it():
    path = straight_path()
    link = FakeLink()
    link.state.target = np.full(7, 0.1)
    r = rr.Rerun(link)
    r.load(path)
    stale = (link.state.plan_start, link.state.plan_end, link.state.target.copy())
    assert r.to_start(0.25)
    link.state.plan_start, link.state.plan_end, link.state.target = stale  # the poll still shows the old state
    r.update()
    assert r.status == "to_start"  # not given up on
    link.state.plan_start, link.state.plan_end, link.state.target = link.state.step, link.state.step, path.q[0].copy()
    r.update()
    assert r.status == "ready"


def test_a_stale_poll_after_pause_is_not_a_takeover():
    path = straight_path()
    link, r = started(path)
    r.play()
    link.advance(20, r)
    old_start = link.state.plan_start
    r.pause()
    link.state.plan_start = old_start  # the poll has not caught up with the replacement yet
    r.update()
    assert r.status == "stopping"


def test_another_clients_plan_is_a_takeover():
    path = straight_path()
    link, r = started(path)
    r.play()
    link.advance(5, r)
    link.state.plan_start, link.state.plan_end = 999_999, link.state.step + 50  # not one of ours
    r.update()
    assert r.status == "stopped" and "took over" in r.message


def test_run_needs_the_arm_on_the_path():
    path = straight_path()
    link = FakeLink()
    r = rr.Rerun(link)
    r.load(path)
    r.p = 0.0
    link.state.target = np.full(7, 0.5)
    assert not r.play() and "Move to start" in r.message
