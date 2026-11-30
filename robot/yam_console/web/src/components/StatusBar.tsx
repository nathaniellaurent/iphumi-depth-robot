import { useStore } from "../lib/store";
import type { ThemeMode } from "../lib/theme";
import { Button, Select, Switch } from "./controls";
import { usePolicyLimit } from "./PolicyLimit";

type Tone = "ok" | "warn" | "fault" | "neutral";

/** A state pill: a dot that carries the state's colour, plus words, so it never relies on colour alone. */
export function Pill({ tone, children }: { tone: Tone; children: string }) {
  const dot = { ok: "bg-ok", warn: "bg-warn", fault: "bg-fault", neutral: "bg-ink-3" }[tone];
  return (
    <span className="inline-flex h-[26px] shrink-0 items-center gap-1.5 rounded-full border border-line-strong px-2.5 text-[12.5px] font-medium whitespace-nowrap text-ink">
      <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${dot}`} />
      {children}
    </span>
  );
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: [T, string][];
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex h-[30px] shrink-0 items-center rounded-[var(--radius-control)] bg-field p-[3px]">
      {options.map(([v, text]) => (
        <button
          key={v}
          type="button"
          role="radio"
          aria-checked={v === value}
          onClick={() => onChange(v)}
          className={`h-6 rounded-[6px] px-2.5 text-[12.5px] font-medium whitespace-nowrap transition-colors duration-150 ${
            v === value ? "bg-bg text-ink shadow-[0_1px_2px_oklch(0_0_0/0.08)]" : "text-ink-3 hover:text-ink-2"
          }`}
        >
          {text}
        </button>
      ))}
    </div>
  );
}

/** Global state, always visible: the link, the arm's pills, Arm while disarmed and Stop while armed. */
export function StatusBar({ theme, onTheme }: { theme: ThemeMode; onTheme: (m: ThemeMode) => void }) {
  const link = useStore((s) => s.link);
  const arm = useStore((s) => s.view.arm);
  const meta = useStore((s) => s.view.meta);
  const settings = useStore((s) => s.view.settings);
  const teleop = useStore((s) => s.view.teleop);
  const send = useStore((s) => s.send);
  const policyLimit = usePolicyLimit();
  return (
    <header className="flex min-h-14 shrink-0 flex-wrap items-center gap-x-5 gap-y-2 border-b border-line bg-bg px-6 py-[11px]">
      <span className="shrink-0 font-serif text-[22px] leading-none tracking-[-0.02em] whitespace-nowrap">YAM console</span>
      {link !== "open" ? (
        <Pill tone={link === "closed" ? "fault" : "warn"}>{link === "closed" ? "Console server offline" : "Connecting"}</Pill>
      ) : !arm?.connected ? (
        <Pill tone="neutral">Model only</Pill>
      ) : (
        <>
          <Pill tone={arm.sim ? "neutral" : "ok"}>{arm.sim ? "Sim" : `Live ${arm.channel ?? ""}`.trim()}</Pill>
          {teleop?.available && (
            // The leader arm (teleop): green while its readings are fresh, red once it stops answering.
            <Pill tone={teleop.age_ms !== null && teleop.age_ms < 200 ? "ok" : "fault"}>
              {teleop.age_ms !== null && teleop.age_ms < 200
                ? teleop.sim
                  ? "Leader sim"
                  : `Live ${teleop.channel ?? "leader"}`
                : `Leader ${teleop.channel ?? ""} not answering`.replace("  ", " ")}
            </Pill>
          )}
          <Pill tone={arm.armed ? "ok" : "neutral"}>{arm.armed ? "Armed" : "Disarmed"}</Pill>
          {!arm.armed && (
            // Arm from any tab. It sits on the left, away from Stop (right), so a double-click on Stop never re-arms.
            // Arming moves nothing: the arm holds where it is until Send or Engage.
            <Button onClick={() => send({ type: "arm" })} disabled={!arm.robot_ok}>
              Arm
            </Button>
          )}
          {!arm.robot_ok && <Pill tone="fault">Robot stopped</Pill>}
          {policyLimit && <Pill tone={policyLimit.fault ? "fault" : "warn"}>{policyLimit.title}</Pill>}
          {teleop?.teleop ? (
            <Pill tone={teleop.engaging ? "warn" : "ok"}>{teleop.engaging ? "Teleop engaging" : "Teleop"}</Pill>
          ) : arm.foreign_plan ? (
            <Pill tone="warn">Another client driving</Pill>
          ) : (
            arm.moving && <Pill tone="neutral">Moving</Pill>
          )}
          <span className="hidden text-[12.5px] whitespace-nowrap text-ink-3 xl:inline">
            step <span className="num text-ink">{arm.step}</span> · link <span className="num text-ink">{arm.rtt_ms.toFixed(1)}</span> ms
          </span>
        </>
      )}
      <div className="ml-auto flex flex-wrap items-center justify-end gap-x-5 gap-y-2">
        {settings && (
          <label className="flex shrink-0 items-center gap-2 text-[12.5px] whitespace-nowrap text-ink-3">
            Explain
            <Switch label="Explain" checked={settings.explain} onChange={(v) => send({ type: "set", key: "explain", value: v })} />
          </label>
        )}
        {meta && settings && (
          <Select
            label="End effector"
            compactLabel
            value={settings.end_effector}
            options={meta.end_effectors.map((e) => ({ value: e.key, label: e.label }))}
            onChange={(key) => send({ type: "set_end_effector", key })}
            className="w-[220px] xl:w-[260px]"
          />
        )}
        <Segmented
          label="Theme"
          value={theme}
          options={[
            ["light", "Light"],
            ["dark", "Dark"],
            ["system", "Auto"],
          ]}
          onChange={onTheme}
        />
        {arm?.armed && (
          // The one place Stop always is while armed. Disarms at once: the arm holds its last target.
          <Button kind="stop" onClick={() => useStore.getState().send({ type: "stop" })}>
            Stop
          </Button>
        )}
      </div>
    </header>
  );
}
