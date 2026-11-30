import { Bars } from "../components/charts";
import { Group, Note, Section, Slider } from "../components/controls";
import { jointLabel, Matrix, Md, Tex } from "../components/Tex";
import { useStore } from "../lib/store";

export function DynamicsPanel() {
  const { meta, dyn, settings } = useStore((s) => s.view);
  const send = useStore((s) => s.send);
  if (!meta || !dyn || !settings) return null;
  const explain = settings.explain;
  const cols = Array.from({ length: meta.n }, (_, i) => jointLabel(i));

  return (
    <div className="px-6 pb-8">
      <Section title="Holding torque" note="N·m">
        {explain && (
          <Note>
            Kinematics is geometry only. Dynamics adds mass: the torque each motor needs. At rest only the last term is
            left, the torque needed just to hold the arm up.
          </Note>
        )}
        <Tex display src="\tau = M(q)\,\ddot q + C(q, \dot q)\,\dot q + \tau_g(q)" />
        <Tex display src="\tau_g(q) = \sum_{\text{links } k} J_k(q)^\top \begin{bmatrix} 0 & 0 & m_k g \end{bmatrix}^\top" />
        <Slider
          label="Payload, kg"
          value={settings.payload_kg}
          min={0}
          max={2}
          step={0.05}
          digits={2}
          signed={false}
          onChange={(v) => send({ type: "set", key: "payload_kg", value: v })}
        />
        <div className="mt-2">
          <Bars rows={dyn.tau_total.map((v, i) => ({ label: meta.joints[i].label, value: v }))} fullScale={dyn.full_scale} />
        </div>
        <p className="mt-1.5 text-[12.5px] text-ink-3">
          Full at ±{dyn.full_scale.toFixed(0)} N·m. The sign follows each joint's positive direction.
        </p>
        {dyn.tau_payload && (
          <>
            <Group label={`Of which the ${dyn.payload_kg.toFixed(2)} kg payload`} unit="N·m" />
            <Matrix M={[dyn.tau_payload]} rows={["\\tau_{\\text{payload}}"]} cols={cols} digits={2} compact />
          </>
        )}
        {explain && (
          <Note>
            Each link's weight acts at its centre of mass; the Jacobian of that point turns the force into joint torques.
            The shoulder and elbow carry the most when the arm is stretched out, and almost nothing when it points up.
          </Note>
        )}
      </Section>

      <Section title={<Md text="Mass matrix $M(q)$" />} note="g·m², that is 10⁻³ kg·m²">
        <Matrix M={dyn.M.map((r) => r.map((v) => v * 1e3))} rows={cols} cols={cols} digits={1} heat compact />
        {explain && (
          <Note>
            The diagonal is how hard each joint is to accelerate with the others held still; it depends on the pose. Off
            the diagonal is coupling: the reaction torque one joint feels when another accelerates.
          </Note>
        )}
      </Section>

      <Section title="Link masses" note="kg">
        <table className="w-full text-[13px]">
          <tbody>
            {dyn.link_masses.map((l) => (
              <tr key={l.name} className="h-[26px] border-b border-line">
                <td className="text-ink-2">{l.name}</td>
                <td className="num text-right">{l.kg.toFixed(3)}</td>
              </tr>
            ))}
            <tr className="h-[30px] border-t border-line-strong font-medium">
              <td>total</td>
              <td className="num text-right">{dyn.total_kg.toFixed(3)}</td>
            </tr>
          </tbody>
        </table>
      </Section>

      {dyn.added_parts.length > 0 && (
        <Section title="Where this end effector's mass comes from" note="g">
          <table className="w-full text-[13px]">
            <tbody>
              {dyn.added_parts.map((p) => (
                <tr key={p.name} className="h-[26px] border-b border-line">
                  <td className="max-w-0 truncate pr-3 text-ink-2">{p.name}</td>
                  <td className="num w-12 text-right">{p.g.toFixed(0)}</td>
                  <td className="w-[44%] truncate pl-3 text-[12.5px] text-ink-3">{p.source}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Note>
            None of these has been weighed. "Sliced file" is the filament the slicer laid down for that part at its infill,
            without supports or brim. "Estimate" is for parts with no sliced file, scaled from the ones that have one.
            Screws, nuts and a phone case are not counted. To use real weights, set MEASURED_MASS_KG in
            yam_console/umi_model.py.
          </Note>
        </Section>
      )}
    </div>
  );
}
