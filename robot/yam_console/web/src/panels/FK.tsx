import { Button, Group, KV, Note, Section, Select, Slider, Toggle } from "../components/controls";
import { Matrix, Md, Tex } from "../components/Tex";
import { num, texNum } from "../lib/format";
import { useStore } from "../lib/store";

const WHOLE = "Whole chain";

/** A live value substituted into an equation: bold, so the worked example shows what changed. */
const jv = (deg: number, unit = true) => `\\boldsymbol{${texNum(deg, 1)}${unit ? "^\\circ" : ""}}`;

export function FKPanel() {
  const { meta, pose, fk, settings } = useStore((s) => s.view);
  const send = useStore((s) => s.send);
  if (!meta || !pose || !fk || !settings) return null;
  const explain = settings.explain;
  const link = fk.link;
  const linkJoint = link?.joint ?? null;

  return (
    <div className="px-6 pb-8">
      <Section title="Joint angles" note="degrees">
        {meta.joints.map((j, i) => (
          <Slider
            key={i}
            label={j.label}
            value={pose.deg[i]}
            min={Math.ceil(j.lower * 10) / 10}
            max={Math.floor(j.upper * 10) / 10}
            step={0.1}
            onChange={(deg) => send({ type: "set_joint", i, deg })}
          />
        ))}
        <Slider
          label="Gripper open"
          value={pose.opening}
          min={0}
          max={100}
          step={1}
          digits={0}
          signed={false}
          onChange={(pct) => send({ type: "set_opening", pct })}
        />
        <div className="mt-3 flex gap-2">
          <Button onClick={() => send({ type: "pose", name: "home" })}>Home</Button>
          <Button onClick={() => send({ type: "pose", name: "random" })}>Random pose</Button>
        </div>
        <div className="mt-2">
          <Toggle label="Link frames" checked={settings.show_frames} onChange={(v) => send({ type: "set", key: "show_frames", value: v })} />
          <Toggle label="Joint axes" checked={settings.show_axes} onChange={(v) => send({ type: "set", key: "show_axes", value: v })} />
        </div>
      </Section>

      <Section title="Gripper pose" note="grasp point, world frame">
        {explain && <Note>{fk.grasp_note}</Note>}
        <div className="space-y-2.5 py-1">
          <Tex display src="T(q) = T_{\text{base}}\, T_1(q_1)\, T_2(q_2) \cdots T_6(q_6)\, T_{\text{site}}" />
          <div className="text-[13px]">
            <Tex display src={`q\\,(^\\circ) = \\left(${pose.deg.slice(0, meta.n).map((d) => jv(d, false)).join(",")}\\right)`} />
          </div>
          <Matrix M={fk.T} lhs="T" split />
        </div>
        {explain && (
          <Note>
            <Md text="$R$, the top-left 3×3, is the gripper's orientation; $p$, the right column, is its position in metres. Each link adds one 4×4 matrix: a fixed part from the CAD, times a rotation by its joint angle." />
          </Note>
        )}
        <Group label="Position" unit="mm" />
        <KV rows={(["x", "y", "z"] as const).map((k, i) => [k, num(fk.position_mm[i], 1)])} />
        <Group label="Orientation" unit="degrees" />
        <KV rows={(["roll", "pitch", "yaw"] as const).map((k, i) => [k, num(fk.rpy_deg[i], 1)])} />
        <Group label="Check" />
        <KV rows={[["chain product against MuJoCo", `${fk.mujoco_gap_m.toExponential(1)} m`]]} />
      </Section>

      <Section title="The chain" note="base to tip">
        <Select
          label="Show"
          value={settings.link}
          options={[WHOLE, ...fk.links].map((l) => ({ value: l, label: l === WHOLE ? "Every link" : l }))}
          onChange={(v) => send({ type: "set", key: "link", value: v })}
          className="flex-1"
        />
        {settings.link === WHOLE || !link ? (
          <table className="mt-3 w-full text-[13px]">
            <thead>
              <tr className="h-8 border-b border-line text-[12.5px] text-ink-3">
                <th className="text-left font-normal" />
                <th className="text-right font-normal">angle °</th>
                <th className="text-right font-normal">x mm</th>
                <th className="text-right font-normal">y mm</th>
                <th className="text-right font-normal">z mm</th>
              </tr>
            </thead>
            <tbody>
              {fk.chain.map((c) => (
                <tr key={c.name} className="h-8 border-b border-line last:border-b-0">
                  <td className="text-left text-ink-2">
                    {c.joint !== null ? meta.joints[c.joint].label : c.name}
                  </td>
                  <td className="num text-right">{c.angle_deg === null ? "" : num(c.angle_deg, 1)}</td>
                  {c.position_mm.map((v, k) => (
                    <td key={k} className="num text-right">
                      {num(v, 0)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="mt-3 space-y-2.5">
            {link.T_joint && link.T_local && link.axis && linkJoint !== null ? (
              <>
                <Tex display src={`T_{${linkJoint + 1}}(q_{${linkJoint + 1}}) = T_{\\text{fixed},${linkJoint + 1}}\\; \\operatorname{Rot}(a_{${linkJoint + 1}},\\, q_{${linkJoint + 1}})`} />
                <Tex
                  display
                  src={`T_{${linkJoint + 1}}(${jv(link.angle_deg)}) = T_{\\text{fixed},${linkJoint + 1}}\\; \\operatorname{Rot}\\big([${link.axis.map((x) => x.toFixed(0)).join(",")}]^\\top,\\, ${jv(link.angle_deg)}\\big)`}
                />
                {explain && <Note>The fixed part is where this link is bolted to the previous one; the rotation is the only part the motor changes.</Note>}
                <Matrix M={link.T_fixed} lhs={`T_{\\text{fixed},${linkJoint + 1}}`} split />
                <Matrix M={link.T_joint} lhs={`\\operatorname{Rot}(a_{${linkJoint + 1}}, q_{${linkJoint + 1}})`} split />
                <Matrix M={link.T_local} lhs={`T_{${linkJoint + 1}}`} split />
              </>
            ) : (
              <>
                {explain && <Note>This link has no motor, so it contributes only its fixed transform.</Note>}
                <Matrix M={link.T_fixed} lhs="T_{\text{fixed}}" split />
              </>
            )}
            {explain && <Note>Its frame in the world: the product of every matrix up to and including this one.</Note>}
            <Matrix M={link.T_world} lhs="T_{\text{world}}" split />
          </div>
        )}
      </Section>
    </div>
  );
}
