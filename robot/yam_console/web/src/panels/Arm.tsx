import { useState } from "react";
import { Status } from "../components/charts";
import { Button, Group, KV, Note, Section, Slider, Toggle } from "../components/controls";
import { Md, Tex } from "../components/Tex";
import { num } from "../lib/format";
import { useStore } from "../lib/store";
import { GravityCalibration } from "./GravityCalibration";

const dash = <span className="text-ink-3">—</span>;

/** Joint value: degrees for joints, % for the gripper. */
const fmt = (v: number, gripper: boolean, signed = true) => (gripper ? `${num(v, 0, signed)}%` : num(v, 1, signed));

function BridgeAddress() {
  const arm = useStore((s) => s.view.arm);
  const bridge = useStore((s) => s.view.settings?.bridge ?? "");
  const send = useStore((s) => s.send);
  const [text, setText] = useState<string | null>(null);
  const connected = arm?.connected ?? false;
  const value = text ?? bridge;
  return (
    <div className="flex gap-2">
      <input
        aria-label="Bridge address"
        value={value}
        disabled={connected}
        onChange={(e) => setText(e.target.value)}
        onBlur={() => text !== null && send({ type: "set", key: "bridge", value: text })}
        onKeyDown={(e) => e.key === "Enter" && send({ type: "connect", addr: value })}
        className="num h-[34px] min-w-0 flex-1 rounded-[var(--radius-control)] border border-line-strong bg-bg px-2.5 text-[13px] text-ink disabled:text-ink-3"
      />
      <Button onClick={() => send(connected ? { type: "disconnect" } : { type: "connect", addr: value })}>
        {connected ? "Disconnect" : "Connect"}
      </Button>
    </div>
  );
}

export function ArmPanel() {
  const { arm, control, settings } = useStore((s) => s.view);
  const send = useStore((s) => s.send);
  if (!arm || !settings) return null;
  const explain = settings.explain;
  const level = arm.message?.level;

  return (
    <div className="px-6 pb-8">
      <Section title="Bridge" note={arm.connected ? (arm.sim ? "connected, sim" : "connected") : "offline"}>
        <BridgeAddress />
        {arm.message && (
          level === "dim" ? (
            <Note>{arm.message.text}</Note>
          ) : (
            <Status tone={level === "ok" ? "ok" : level === "warn" ? "warn" : "fault"}>{arm.message.text}</Status>
          )
        )}
        {explain && (
          <Note>
            The console is a client of bridge/yam_bridge_server.py and never opens CAN. Connected, the solid arm shows the
            real one and the sliders and IK move a ghost; Send moves the real arm to the ghost through the bridge's limits.
          </Note>
        )}
      </Section>

      {arm.connected && (
        <Section title="Move" note="the ghost to the arm">
          <div className="flex flex-wrap gap-2">
            {arm.armed ? (
              <Button kind="stop" onClick={() => send({ type: "stop" })}>
                Stop
              </Button>
            ) : (
              <Button onClick={() => send({ type: "arm" })} disabled={!arm.robot_ok}>
                Arm
              </Button>
            )}
            <Button kind="primary" onClick={() => send({ type: "send" })} disabled={!arm.armed || arm.foreign_plan}>
              Send to arm
            </Button>
            <Button onClick={() => send({ type: "hold" })} disabled={!arm.armed}>
              Hold
            </Button>
            <Button onClick={() => send({ type: "sync" })}>Ghost to arm</Button>
          </div>
          <div className="mt-3">
            <Slider
              label="Speed, rad/s"
              value={settings.speed}
              min={0.05}
              max={0.6}
              step={0.05}
              digits={2}
              signed={false}
              onChange={(v) => send({ type: "set", key: "speed", value: v })}
            />
            <Toggle label="Send the gripper too" checked={settings.send_gripper} onChange={(v) => send({ type: "set", key: "send_gripper", value: v })} />
          </div>
          {explain && (
            <Note>
              Arm lets the console move the arm; it holds where it is until you Send. Stop disarms: the arm holds its last
              target. It is not a power cut, so keep the switch in reach. Send follows a minimum-jerk path whose peak joint
              speed is the slider, as one chunk, so the bridge's limits and watchdog all apply.
            </Note>
          )}
        </Section>
      )}

      <Section title="Payload">
        <Toggle label="Phone on the mount" checked={settings.phone_on} onChange={(v) => send({ type: "set", key: "phone_on", value: v })} />
        {explain && <Note>Sets the phone's mass in this console's model and, while connected, in the bridge's gravity feedforward.</Note>}
      </Section>

      <Section title="Joints" note={arm.connected ? "aim against arm" : "aim"}>
        <table className="w-full text-[13px]">
          <thead>
            <tr className="h-8 border-b border-line text-[12.5px] text-ink-3">
              <th className="text-left font-normal" />
              <th className="text-right font-normal">aim °</th>
              <th className="text-right font-normal">arm °</th>
              <th className="text-right font-normal">error</th>
              <th className="text-right font-normal">move</th>
            </tr>
          </thead>
          <tbody>
            {arm.joints.map((j) => (
              <tr key={j.label} className="h-8 border-b border-line last:border-b-0">
                <td className="truncate pr-2 text-ink-2">{j.label}</td>
                <td className="num text-right">{fmt(j.aim, j.gripper, !j.gripper)}</td>
                <td className="num text-right">{j.arm === null ? dash : fmt(j.arm, j.gripper, !j.gripper)}</td>
                <td className="num text-right">
                  {j.error === null ? (
                    dash
                  ) : j.error_big ? (
                    // Highlight the value only, not the cell: a small tint hugging the number.
                    <span className="-mr-1.5 inline-block rounded-[4px] bg-warn-tint px-1.5 leading-[22px] text-warn-ink">
                      {fmt(j.error, j.gripper)}
                    </span>
                  ) : (
                    fmt(j.error, j.gripper)
                  )}
                </td>
                <td className="num text-right">{j.move === null ? dash : j.move === 0 ? <span className="text-ink-3">0</span> : fmt(j.move, j.gripper)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {arm.plan &&
          (arm.plan.at_ghost ? (
            <p className="mt-2 text-[12.5px] text-ink-3">The arm is at the ghost.</p>
          ) : (
            <div className="mt-2">
              <KV
                rows={[
                  ["Send takes", `${arm.plan.duration_s.toFixed(1)} s`],
                  ["largest joint change", `${arm.plan.largest_deg.toFixed(1)}°`],
                ]}
              />
            </div>
          ))}
      </Section>

      <GravityCalibration />

      {control && (
        <Section title="Control" note="torques in N·m">
          <table className="w-full text-[13px]">
            <thead>
              <tr className="h-8 border-b border-line text-[12.5px] text-ink-3">
                <th className="text-left font-normal" />
                <th className="text-right font-normal">
                  <Tex src="k_p/k_d" />
                </th>
                <th className="text-right font-normal">
                  <Tex src="\zeta" />
                </th>
                <th className="text-right font-normal">needs</th>
                <th className="text-right font-normal">i2rt</th>
                <th className="text-right font-normal">pred °</th>
                <th className="text-right font-normal">track °</th>
              </tr>
            </thead>
            <tbody>
              {control.joints.map((c, i) => (
                <tr key={i} className="h-8 border-b border-line last:border-b-0">
                  <td className="text-ink-2">J{i + 1}</td>
                  <td className="num text-right">
                    {c.kp}/{c.kd}
                  </td>
                  <td className={`num text-right ${c.zeta_low ? "text-warn-ink" : ""}`}>{c.zeta.toFixed(2)}</td>
                  <td className="num text-right">{num(c.needs, 2)}</td>
                  <td className="num text-right">{num(c.i2rt, 2)}</td>
                  <td className={`num text-right ${c.pred_big ? "text-warn-ink" : ""}`}>{num(c.pred_deg, 1)}</td>
                  <td className={`num text-right ${c.track_big ? "text-warn-ink" : ""}`}>{c.track_deg === null ? dash : num(c.track_deg, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Group label="Sources" />
          <KV
            rows={[
              ["gains", control.gains_live ? "from the bridge" : "i2rt yam_v1 defaults"],
              ["i2rt column", control.applied_live ? "live from the bridge" : "estimate: stock model × factor"],
              ["i2rt gravity model", control.i2rt_model ?? "stock linear_4310 gripper"],
            ]}
          />
          <div className="mt-3 space-y-2">
            <Tex display src="\tau = k_p\,(q_{\text{target}} - q) + k_d\,(v_{\text{target}} - v) + \tau_{\text{gravity}}" />
            <Tex display src="\text{pred} = \frac{\tau_{\text{needs}} - \tau_{\text{i2rt}}}{k_p}, \qquad \zeta = \frac{k_d}{2\sqrt{k_p\, I}}" />
          </div>
          {explain && (
            <>
              <Note>
                With no integral term the PD only makes torque by being off target, so any gravity torque i2rt misses becomes a
                steady error: pred. Track is the live target minus the arm.
              </Note>
              <Note>
                <Md text="$I = M(q)_{ii}$, this joint's own inertia with this end effector (no rotor inertia). $\zeta$ below about 0.6 (amber) means the joint overshoots and rings after a move; 0.4 is about 25% overshoot." />
              </Note>
            </>
          )}
        </Section>
      )}
    </div>
  );
}
