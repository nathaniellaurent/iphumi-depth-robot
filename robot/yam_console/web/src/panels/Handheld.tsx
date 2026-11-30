import { Status } from "../components/charts";
import { Note, Section, Slider } from "../components/controls";
import { Segmented } from "../components/StatusBar";
import { num } from "../lib/format";
import { useStore } from "../lib/store";
import type { HandheldMode } from "../lib/types";

export function HandheldPanel() {
  const { handheld, settings } = useStore((s) => s.view);
  const send = useStore((s) => s.send);
  if (!handheld || !settings) return null;
  const explain = settings.explain;

  if (!handheld.available) {
    return (
      <div className="px-6 pb-8">
        <Section title="Handheld against arm">
          <Note>
            Pick one of the "UMI fingers + phone" end effectors in the status bar. The comparison needs the phone camera on
            the arm.
          </Note>
        </Section>
      </div>
    );
  }

  return (
    <div className="px-6 pb-8">
      <Section title="Show the handheld" note={`fastumi/${handheld.urdf}`}>
        {explain && (
          <Note>
            Demonstrations are recorded with the handheld UMI and replayed on the arm. For that to transfer, the camera has
            to sit in the same place relative to the fingers on both. Both are lined up on the grip frame: the centre plane
            between the fingers, at the face where the TPU fingers leave their holders; x to the right finger, y along the
            fingers, z up.
          </Note>
        )}
        <div className="flex h-8 items-center justify-between gap-3 text-ink-2">
          <span>In the 3D view</span>
          <Segmented<HandheldMode>
            label="Handheld in the 3D view"
            value={settings.handheld}
            options={[
              ["hidden", "Hidden"],
              ["overlay", "On the gripper"],
              ["beside", "Beside it"],
            ]}
            onChange={(v) => send({ type: "set", key: "handheld", value: v })}
          />
        </div>
        <Slider
          label="Opacity"
          value={settings.handheld_opacity}
          min={0.2}
          max={1}
          step={0.1}
          digits={1}
          signed={false}
          onChange={(v) => send({ type: "set", key: "handheld_opacity", value: v })}
        />
      </Section>

      <Section title="Handheld against arm" note="grip frame">
        <table className="w-full text-[13px]">
          <thead>
            <tr className="h-8 border-b border-line text-[12.5px] text-ink-3">
              <th className="text-left font-normal" />
              <th className="text-right font-normal">handheld</th>
              <th className="text-right font-normal">arm</th>
            </tr>
          </thead>
          <tbody>
            {handheld.rows.map((r) => {
              const match = r.off === null ? null : r.off <= (r.tolerance ?? 0);
              const digits = r.unit === "°" ? 2 : r.hand.length > 1 ? 2 : 1;
              return (
                <tr key={r.label} className="border-b border-line align-top last:border-b-0">
                  <td className="py-2 pr-2 text-ink-2">
                    <div>
                      {r.label}, {r.unit}
                    </div>
                    {/* A mismatch is a difference between two models to check, not a fault: amber, not red. */}
                    {match !== null && (
                      <div className={`mt-0.5 flex items-center gap-1.5 text-[12.5px] ${match ? "text-ink-3" : "text-warn-ink"}`}>
                        <span className={`h-1.5 w-1.5 rounded-full ${match ? "bg-ok" : "bg-warn"}`} />
                        {match ? `match (${r.off!.toFixed(3)} ${r.off_unit})` : `${r.off!.toFixed(2)} ${r.off_unit} apart`}
                      </div>
                    )}
                  </td>
                  <td className="num py-2 text-right whitespace-pre">{r.hand.map((v) => num(v, digits, r.hand.length > 1)).join("\n")}</td>
                  <td className="num py-2 pl-3 text-right whitespace-pre">{r.arm.map((v) => num(v, digits, r.arm.length > 1)).join("\n")}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {handheld.tip_short_mm !== null && (
          <Status tone="warn">
            The fingertips are {handheld.tip_short_mm.toFixed(1)} mm {handheld.tip_is_short ? "short" : "long"} on the arm in
            this model.
          </Status>
        )}
        {handheld.tip_short_mm !== null && (
          <Note>
            That is the gap between i2rt's two models of the gripper: the phone mounts and finger adapters were designed on
            i2rt's URDF, and this console follows i2rt's MuJoCo model, which seats the finger slides that much closer to the
            gripper body. If the real gripper matches the URDF, only this model is off; if it matches the MuJoCo model, the
            real fingertips are short of where the camera expects them.
          </Note>
        )}
        {explain && (
          <Note>
            A UMI policy sees through the camera and commands the fingers. If the camera-to-finger geometry differs between
            recording and replay, every grasp lands off by that amount. The arm's gripper opens wider than the handheld, so
            the gap only matches inside the handheld's range.
          </Note>
        )}
      </Section>
    </div>
  );
}
