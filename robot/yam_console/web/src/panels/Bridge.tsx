import { Status } from "../components/charts";
import { Button, KV, Note, Section } from "../components/controls";
import { Pill } from "../components/StatusBar";
import { useStore } from "../lib/store";
import type { BridgeCtlView } from "../lib/types";

function Pills({ b }: { b: BridgeCtlView }) {
  const st = b.status;
  if (!st) return <Pill tone="neutral">Checking the bridge</Pill>;
  const pills: [Parameters<typeof Pill>[0]["tone"], string][] = [];
  const br = st.bridge;
  if (!br.running) {
    pills.push(["warn", "Bridge stopped"]);
    const roles = new Set((st.adapters ?? []).map((a) => a.role));
    if (st.adapters) {
      pills.push(roles.has("follower") ? ["ok", "Follower adapter"] : ["fault", "No follower adapter"]);
      pills.push(roles.has("leader") ? ["ok", "Leader adapter"] : ["neutral", "No leader adapter"]);
    }
  } else {
    if (br.robot_ok === false) pills.push(["fault", "Robot stopped"]);
    else pills.push(br.listening ? ["ok", "Bridge up"] : ["warn", "Bridge starting"]);
    pills.push(["neutral", br.sim ? "Sim" : br.leader ? "Follower + leader" : "Follower only"]);
    if (br.armed) pills.push(["warn", "Armed"]);
    const can = br.health?.can;
    if (can) pills.push([can.startsWith("ERROR-ACTIVE") ? "ok" : "warn", `CAN ${can.split(" ")[0]}`]);
  }
  return (
    <div className="flex flex-wrap gap-1.5">
      {pills.map(([tone, text]) => (
        <Pill key={text} tone={tone}>
          {text}
        </Pill>
      ))}
    </div>
  );
}

const STEP_MARK = { done: "bg-ok", current: "bg-warn", failed: "bg-fault", todo: "bg-line-strong" } as const;

export function BridgePanel() {
  const b = useStore((s) => s.view.bridgectl);
  const arm = useStore((s) => s.view.arm);
  const armAddr = useStore((s) => s.view.settings?.bridge ?? "");
  const explain = useStore((s) => s.view.settings?.explain ?? false);
  const send = useStore((s) => s.send);
  if (b === undefined) return null;
  if (b === null) {
    return (
      <div className="px-6 pb-8">
        <Section title="Bridge">
          <Note>
            The Bridge tab is off: the console was started with --no-bridge-tab, or its --bridge address is not on this Mac.
          </Note>
        </Section>
      </div>
    );
  }
  const st = b.status;
  const br = st?.bridge;
  const click = (label: string) => send({ type: "bridgectl", label });
  const confirming = (label: string) => b.confirm?.label === label;
  const starting = b.start !== null && b.start.outcome === null;
  const bridgeUp = !!br?.running;
  const h = br?.health;
  // Is the Arm tab already on this bridge? (Started from a console whose --bridge pointed elsewhere, it is not.)
  const armConnected = !!arm?.connected && /^(127\.0\.0\.1|localhost):/.test(armAddr) && armAddr.endsWith(`:${b.port}`);

  const known = (label: string) => !b.actions?.length || b.actions.includes(label);
  const ActionButton = ({ label, text, disabled }: { label: string; text?: string; disabled?: boolean }) => (
    <Button onClick={() => click(label)} disabled={!!b.busy || starting || !known(label) || disabled}>
      {confirming(label) ? `Confirm (${b.confirm!.s} s)` : (text ?? label)}
    </Button>
  );
  const ConfirmNote = ({ labels }: { labels: string[] }) =>
    b.confirm && labels.includes(b.confirm.label) && b.confirm.label !== "Start bridge" ? (
      <Status tone="warn">
        {b.confirm.text} ({b.confirm.s} s).
      </Status>
    ) : null;

  const rows: [string, string][] = [];
  if (br?.running) {
    rows.push(["process", `pid ${br.pid}${br.ours ? "" : " (terminal)"}`]);
    if (h?.can) {
      const errs = /bus_err=(\d+)/.exec(h.can)?.[1];
      rows.push(["CAN", `${h.can.split(" ")[0]}${errs !== undefined ? ` · ${errs} bus errors` : ""}`]);
    }
    if (h?.loop_hz !== undefined) rows.push(["motor loop", `${h.loop_hz} Hz`]);
    if (h?.cpu !== undefined) rows.push(["bridge CPU", `${h.cpu}%`]);
    if (h?.missed) rows.push(["missed replies", h.missed]);
    if (br.log) rows.push(["log", br.log.replace(/^.*\//, "")]);
  }
  const problems = (st?.problems ?? []).filter((p) => p !== "bridge is not running: start");

  return (
    <div className="px-6 pb-8">
      <Section title="Bridge" note={b.busy ? `${b.busy}…` : b.checked_s !== null ? `checked ${b.checked_s} s ago` : "on this Mac"}>
        <Pills b={b} />
        {rows.length > 0 && (
          <div className="mt-3">
            <KV rows={rows} />
          </div>
        )}
        {br?.fault && <Status tone="fault">Motor fault: {br.fault}</Status>}
        {problems.map((p) => (
          <Status key={p} tone="warn">
            {p}
          </Status>
        ))}
        <div className="mt-3 flex flex-wrap gap-2">
          <Button kind="primary" onClick={() => click("Start bridge")} disabled={starting || bridgeUp || !!b.busy}>
            {starting
              ? `Starting… ${b.start!.elapsed_s.toFixed(0)} s`
              : bridgeUp
                ? "Bridge running"
                : confirming("Start bridge")
                  ? `Confirm start (${b.confirm!.s} s)`
                  : "Start bridge"}
          </Button>
          <ActionButton label="Stop bridge" disabled={!bridgeUp} />
          <ActionButton label="Bridge log" text="Log" />
          {bridgeUp && !armConnected && <ActionButton label="Connect Arm tab" />}
        </div>
        {confirming("Start bridge") &&
          (b.preview_cmd ? (
            <Status tone="warn">
              Click Confirm start to power the arm. It holds where it is now, so keep a hand near it. The command it runs is in the
              Terminal (⌘J).
            </Status>
          ) : (
            <Status tone="warn">The follower's USB-CAN adapter is not plugged into this Mac.</Status>
          ))}
        <ConfirmNote labels={["Stop bridge", "Bridge log"]} />
        {b.start && (
          <div className="mt-3">
            {b.start.outcome === "ok" && <Status tone="ok">Bridge started in {b.start.elapsed_s.toFixed(1)} s.</Status>}
            {b.start.outcome === "fail" && (
              <Status tone="fault">Start failed after {b.start.elapsed_s.toFixed(1)} s: the reason is in the Terminal (⌘J).</Status>
            )}
            <ol className="mt-1">
              {b.start.steps.map((s) => (
                <li key={s.name} className={`flex h-7 items-center gap-2.5 ${s.state === "todo" ? "text-ink-3" : s.state === "failed" ? "text-fault" : "text-ink-2"}`}>
                  <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${STEP_MARK[s.state]}`} />
                  <span className="flex-1">{s.name}</span>
                  {s.s !== null && <span className="num text-[12.5px] text-ink-3">{s.s} s</span>}
                </li>
              ))}
            </ol>
            {b.start.outcome === null && b.start.detail && <p className="mt-1 truncate text-[12.5px] text-ink-3">{b.start.detail}</p>}
          </div>
        )}
        {b.calibration && (
          <p className="mt-2 text-[12.5px] text-ink-3">
            {b.calibration.args.length ? (
              <>
                Start bridge uses <span className="num">{b.calibration.args.join(" ")}</span>
                {b.calibration.label ? `, from the calibration "${b.calibration.label}"` : ""}
                {b.calibration.factor_from ? ` (factors suggested by ${b.calibration.factor_from})` : ""}. Change it in the Arm tab's
                Gravity calibration.
              </>
            ) : (
              "Start bridge uses the bridge's own phone mass and gravity factors: no calibration is marked for the start in the Arm tab."
            )}
          </p>
        )}
        {b.calibration?.problem && <Status tone="warn">{b.calibration.problem}</Status>}
        <p className="mt-2 text-[12.5px] text-ink-3">
          With the leader's adapter plugged in, Start bridge also reads the leader arm, for the Teleop tab.
        </p>
      </Section>

      <Section title="Motors and sim">
        <div className="flex flex-wrap gap-2">
          <ActionButton label="Check motors" disabled={bridgeUp} />
          <ActionButton label="Check leader motors" text="Check leader" disabled={bridgeUp} />
          <ActionButton label="Start sim bridge" text="Sim bridge" disabled={bridgeUp} />
          <ActionButton label="Refresh" />
        </div>
        <ConfirmNote labels={["Check motors", "Check leader motors", "Start sim bridge", "Refresh"]} />
        <p className="mt-2 text-[12.5px] text-ink-3">
          {bridgeUp
            ? "Checking motors needs the bridge stopped: it holds the adapter. While it runs, its health line above shows the link."
            : "Results and command output are in the Terminal (⌘J)."}
        </p>
        {explain && (
          <Note>
            These run bridge/macctl.py on this Mac. The bridge is its own process: it keeps running when the console restarts, and
            a bridge started in a terminal shows up here too. The same commands work in a terminal, for example python
            bridge/macctl.py status. Stop bridge takes a second click, because the arm goes limp.
          </Note>
        )}
      </Section>
    </div>
  );
}
