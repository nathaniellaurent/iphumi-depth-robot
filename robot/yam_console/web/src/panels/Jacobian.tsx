import { Bars } from "../components/charts";
import { Group, KV, Note, Section, Toggle } from "../components/controls";
import { jointLabel, Matrix, Md, Tex } from "../components/Tex";
import { num } from "../lib/format";
import { useStore } from "../lib/store";

export function JacobianPanel() {
  const { meta, jac, settings } = useStore((s) => s.view);
  const send = useStore((s) => s.send);
  if (!meta || !jac || !settings) return null;
  const explain = settings.explain;
  const cond = jac.condition;
  const verdict =
    cond < 50
      ? "Well conditioned: the gripper can move freely in every direction."
      : cond < 500
        ? "Getting close to a singularity: one direction is much harder to move in than the others."
        : "Near a singularity: the arm has almost lost a direction of motion, and IK steps blow up here.";
  const vec = (v: number[]) => v.map((x) => num(x, 2)).join("  ");

  return (
    <div className="px-6 pb-8">
      <Section title="Joint speed to gripper velocity" note="world frame">
        {explain && (
          <Note>
            <Md text="The Jacobian $J(q)$ is the local, linear version of FK at this pose, and it is what IK inverts at every step." />
          </Note>
        )}
        <Tex display src="\begin{bmatrix} v \\ \omega \end{bmatrix} = J(q)\, \dot q" />
        <Matrix
          M={jac.J}
          rows={["v_x", "v_y", "v_z", "\\omega_x", "\\omega_y", "\\omega_z"]}
          cols={Array.from({ length: meta.n }, (_, i) => jointLabel(i))}
          heat
          compact
        />
        <Tex display src="J_{:,i} = \begin{bmatrix} a_i \times (p_{\text{gripper}} - p_i) \\ a_i \end{bmatrix}" />
        {explain && (
          <Note>
            <Md text="Column $i$ is what the gripper does if only joint $i$ turns at 1 rad/s: the top three rows are the grasp point's velocity in m/s, the bottom three its rotation rate in rad/s. $a_i$ is the joint's axis and $p_i$ a point on it." />
          </Note>
        )}
        <Toggle label="Velocity arrows in 3D" checked={settings.show_jac} onChange={(v) => send({ type: "set", key: "show_jac", value: v })} />
      </Section>

      <Section title="Singular values" note="gain along six directions">
        {explain && (
          <Note>
            The singular values are the gains from joint speed to gripper speed along six independent directions. A value
            near zero means a direction the gripper cannot move in.
          </Note>
        )}
        <Bars
          rows={jac.singular_values.map((v, i) => ({ label: <Tex src={`\\sigma_${i + 1}`} />, value: v }))}
          fullScale={jac.singular_values[0] || 1}
          signed={false}
        />
        <Group label="Conditioning" />
        <KV
          rows={[
            [<Md key="c" text="condition number $\sigma_1 / \sigma_6$" />, num(cond, 1, false)],
            [<Md key="m" text="manipulability $\sigma_1 \cdots \sigma_6$" />, jac.manipulability.toExponential(2).replace("-", "−")],
            [<Md key="v" text="weakest direction, $v$" />, vec(jac.weakest_v)],
            [<Md key="w" text="weakest direction, $\omega$" />, vec(jac.weakest_w)],
          ]}
        />
        <Note>{verdict}</Note>
        {explain && <Note>Try it: straighten the elbow (J3 to 0°) or line J4 and J6 up, and watch the last value collapse.</Note>}
      </Section>
    </div>
  );
}
