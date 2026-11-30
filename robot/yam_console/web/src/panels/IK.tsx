import { ErrorPlot, Status } from "../components/charts";
import { Button, Group, KV, Note, Section, Slider, Toggle } from "../components/controls";
import { jointLabel, Matrix, Md, Tex } from "../components/Tex";
import { num } from "../lib/format";
import { useStore } from "../lib/store";

const sci = (v: number) => {
  const [m, e] = v.toExponential(2).split("e");
  return `${m} \\times 10^{${Number(e)}}`;
};

export function IKPanel() {
  const { meta, ik, settings } = useStore((s) => s.view);
  const send = useStore((s) => s.send);
  if (!meta || !ik || !settings) return null;
  const explain = settings.explain;
  const st = ik.step;
  const cols = Array.from({ length: meta.n }, (_, i) => jointLabel(i));
  const near = st.mu <= 1e-3;

  return (
    <div className="px-6 pb-8">
      <Section title="Solve" note="drag the goal in the 3D view">
        {explain && (
          <Note>
            Inverse kinematics finds the joint angles that put the gripper on a goal pose. There is no direct formula,
            so the solver improves a guess step by step; the playback below replays those steps. They are the solver's
            search, not a motion the arm would make.
          </Note>
        )}
        <div className="flex flex-wrap gap-2">
          <Button kind="primary" onClick={() => send({ type: "solve" })}>
            Solve
          </Button>
          <Button onClick={() => send({ type: "solve", random_start: true })}>Random start</Button>
          <Button onClick={() => send({ type: "goal_to_gripper" })}>Goal to gripper</Button>
        </div>
        <div className="mt-3">
          <Slider
            label={<Md text="Step size $\alpha$" />}
            value={settings.gain}
            min={0.05}
            max={1}
            step={0.05}
            digits={2}
            signed={false}
            onChange={(v) => send({ type: "set", key: "gain", value: v })}
          />
          <Toggle label="Live solve" checked={settings.live_solve} onChange={(v) => send({ type: "set", key: "live_solve", value: v })} />
          <Toggle label="Solver path" checked={settings.show_path} onChange={(v) => send({ type: "set", key: "show_path", value: v })} />
          <Toggle label="Goal gizmo" checked={settings.show_goal} onChange={(v) => send({ type: "set", key: "show_goal", value: v })} />
        </div>
        {explain && (
          <Note>
            How many steps it takes is an outcome, not a setting: the solver stops within 0.1 mm of the goal. At step size
            1 each iteration tries to remove the whole error, as i2rt does; lower it and the same answer arrives over more,
            smaller steps.
          </Note>
        )}
      </Section>

      <Section title="Result" note={`${ik.solve_ms.toFixed(1)} ms to solve`}>
        {ik.converged ? (
          <Status tone="ok">
            Converged in {ik.iterations} iteration{ik.iterations === 1 ? "" : "s"}.
          </Status>
        ) : (
          <Status tone="fault">
            Did not converge in {ik.iterations} iterations: stopped {ik.final_pos_err_mm.toFixed(1)} mm and{" "}
            {ik.final_rot_err_deg.toFixed(1)}° from the goal. It is out of reach, or stuck on a joint limit; try another start.
          </Status>
        )}
        {ik.stale && <Status tone="warn">The {ik.stale} has moved since this solve. Solve again to update.</Status>}
        <ErrorPlot pos={ik.plot.pos_err_mm} rot={ik.plot.rot_err_deg} idx={ik.idx} />
        <Slider
          label="Iteration"
          value={ik.idx}
          min={0}
          max={Math.max(ik.iterations, 1)}
          step={1}
          digits={0}
          signed={false}
          onChange={(i) => send({ type: "set_iteration", i })}
        />
        <div className="mt-2 flex gap-2">
          <Button onClick={() => send({ type: "play", action: "restart" })}>Restart</Button>
          <Button onClick={() => send({ type: "play", action: "back" })}>Back</Button>
          <Button onClick={() => send({ type: "play", action: "next" })}>Next</Button>
          <Button onClick={() => send({ type: "play", action: ik.playing ? "pause" : "play" })}>{ik.playing ? "Pause" : "Play"}</Button>
        </div>
      </Section>

      <Section title={`Iteration ${ik.idx} of ${ik.iterations}`} note="one step, worked">
        <h4 className="mt-1 mb-1 text-[13px] font-medium">1. Error</h4>
        {explain && <Note>The motion that would carry the gripper onto the goal, in the gripper's own frame.</Note>}
        <Tex display src="e = \log\!\left(T_{\text{gripper}}^{-1}\, T_{\text{goal}}\right)" />
        <Matrix
          M={[
            [...st.error_mm, st.pos_err_mm],
            [...st.error_deg, st.rot_err_deg],
          ]}
          rows={["e_p\\;(\\text{mm})", "e_\\omega\\;(^\\circ)"]}
          cols={["x", "y", "z", "\\lVert\\cdot\\rVert"]}
        />

        <h4 className="mt-4 mb-1 text-[13px] font-medium">2. Linearise</h4>
        {explain && <Note>How each joint changes the error, at this guess.</Note>}
        <Tex display src="J = \frac{\partial e}{\partial q}" />
        <Matrix M={st.J} rows={["x", "y", "z", "r_x", "r_y", "r_z"]} cols={cols} heat compact />

        <h4 className="mt-4 mb-1 text-[13px] font-medium">3. Solve for the step</h4>
        <Tex display src="\Delta q = -\alpha\left(J^\top J + (\mu + \lambda) I\right)^{-1} J^\top e" />
        <Tex display src={`\\alpha = \\boldsymbol{${ik.gain.toFixed(2)}},\\qquad \\lambda = 10^{-4}`} />
        <Tex display src={`\\mu = \\lVert \\alpha e \\rVert^2 = \\boldsymbol{${sci(st.mu)}}`} />
        <Note>
          {near
            ? ik.gain === 1
              ? "Close to the goal, so this is nearly a full Newton step."
              : `Close to the goal, so this is nearly ${ik.gain.toFixed(2)} of a full Newton step.`
            : "Far from the goal, so the damping keeps the step cautious."}
        </Note>
        {st.dq_deg ? (
          <>
            <Matrix
              M={st.dq_free_deg ? [st.dq_deg, st.dq_free_deg] : [st.dq_deg]}
              rows={st.dq_free_deg ? ["\\Delta q\\;(^\\circ)", "\\Delta q_{\\text{no limits}}"] : ["\\Delta q\\;(^\\circ)"]}
              cols={cols}
              digits={2}
              heat
              compact
            />
            {st.limits_active ? (
              <Status tone="warn">A joint limit changed this step: compare the two rows.</Status>
            ) : (
              explain && <Note>No joint limit was in the way, so the step is the closed-form answer above.</Note>
            )}
            {st.at_limit.length > 0 && <Status tone="fault">At a limit after this step: {st.at_limit.join(", ")}.</Status>}
            <h4 className="mt-4 mb-1 text-[13px] font-medium">4. Take the step</h4>
            <Tex display src="q \leftarrow q + \Delta q" />
          </>
        ) : (
          <Note>This is where the solver stopped. No further step was taken.</Note>
        )}
        {explain && (
          <>
            <Tex
              display
              src="\min_{\Delta q}\; \lVert J\,\Delta q + \alpha e \rVert^2 + (\mu + \lambda)\,\lVert \Delta q \rVert^2 \quad \text{s.t.}\quad q_{\min} \le q + \Delta q \le q_{\max}"
            />
            <Note>
              <Md
                text={`This is the Levenberg–Marquardt method, solved as a small quadratic program by the mink library${
                  ik.gain === 1
                    ? ", with the same settings i2rt uses on the real arm."
                    : `. i2rt uses $\\alpha = 1$ and at most 200 iterations; this solve was allowed ${ik.max_iters}.`
                } Near the goal the error shrinks by a factor $(1 - \\alpha)$ per iteration.`}
              />
            </Note>
          </>
        )}
      </Section>

      <Section title="Goal" note="world frame">
        <Group label="Position" unit="mm" />
        <KV rows={(["x", "y", "z"] as const).map((k, i) => [k, num(ik.goal_position_mm[i], 1)])} />
        <Group label="Orientation" unit="degrees" />
        <KV rows={(["roll", "pitch", "yaw"] as const).map((k, i) => [k, num(ik.goal_rpy_deg[i], 1)])} />
      </Section>
    </div>
  );
}

