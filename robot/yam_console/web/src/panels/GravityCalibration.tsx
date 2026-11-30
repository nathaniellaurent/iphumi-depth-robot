import { useState, type ReactNode } from "react";
import { Status } from "../components/charts";
import { Button, Group, Note, Section } from "../components/controls";
import type { GravcalPass, GravcalView } from "../lib/gravcal";
import { num } from "../lib/format";
import { useStore } from "../lib/store";

const dash = <span className="text-ink-3">—</span>;
const grams = (kg: number | null | undefined) => (kg === null || kg === undefined ? "—" : `${Math.round(kg * 1000)} g`);
const factorsText = (f: number[] | null | undefined) => (f ? f.map((v) => String(+v.toFixed(3))).join(", ") : "—");
const triple = (v: number[] | undefined, digits: number, signed = true) => (v ? v.map((x) => num(x, digits, signed)).join("  ") : "—");
const when = (iso: string | null | undefined) => (iso ? new Date(iso).toLocaleString() : "—");

/** Label and value rows that wrap a long value instead of overflowing (the side panel is narrow). */
function Rows({ rows }: { rows: [ReactNode, ReactNode][] }) {
  return (
    <dl>
      {rows.map(([k, v], i) => (
        <div key={i} className="flex min-h-[26px] items-baseline justify-between gap-4 border-b border-line py-1 last:border-b-0">
          <dt className="shrink-0 text-ink-2">{k}</dt>
          <dd className="num min-w-0 text-right text-[13px] text-ink">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

/** A text field that keeps what is typed until it is sent (Enter or leaving the field). */
function Field({ label, value, placeholder, onSend, disabled }: { label: string; value: string; placeholder: string; onSend: (v: string) => void; disabled?: boolean }) {
  const [text, setText] = useState<string | null>(null);
  const shown = text ?? value;
  const commit = () => {
    if (text !== null) onSend(text.trim());
    setText(null);
  };
  return (
    <label className="flex h-[38px] items-center justify-between gap-3 text-ink-2">
      <span className="shrink-0">{label}</span>
      <input
        aria-label={label}
        value={shown}
        placeholder={placeholder}
        disabled={disabled}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => e.key === "Enter" && commit()}
        className="num h-[34px] w-[62%] min-w-0 rounded-[var(--radius-control)] border border-line-strong bg-bg px-2.5 text-[13px] text-ink disabled:text-ink-3"
      />
    </label>
  );
}

function PassTable({ p }: { p: GravcalPass }) {
  if (!p.poses || !p.shortfall || !p.friction) return null;
  const tol = p.tolerance_rad ?? 0;
  return (
    <div className="mt-2">
      <table className="w-full text-[13px]">
        <thead>
          <tr className="h-8 border-b border-line text-[12.5px] text-ink-3">
            <th className="text-left font-normal">pose</th>
            <th className="text-right font-normal">shortfall j2 j3 j4, N·m</th>
            <th className="text-right font-normal">friction j2 j3 j4, N·m</th>
          </tr>
        </thead>
        <tbody>
          {p.poses.map((name, i) => (
            <tr key={name} className="h-7 border-b border-line last:border-b-0">
              <td className="text-ink-2">{name}</td>
              <td className="num text-right whitespace-pre">{triple(p.shortfall![i], 2)}</td>
              <td className="num text-right whitespace-pre">{triple(p.friction![i], 2, false)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <Rows
        rows={[
          [
            "largest sag, j2 j3 j4",
            <span className={(p.sag_rad ?? []).some((s) => s > tol) ? "text-warn-ink" : ""}>
              {triple(p.sag_rad, 4, false)} rad (tolerance {tol})
            </span>,
          ],
          ...(p.next_kg !== null && p.next_kg !== undefined
            ? ([["next", `one mass fits ${Math.round((p.explained ?? 0) * 100)}%: phone to ${grams(p.next_kg)}`]] as [string, string][])
            : []),
        ]}
      />
    </div>
  );
}

function SavedList({ g }: { g: GravcalView }) {
  const send = useStore((s) => s.send);
  if (!g.saved.length) return <Note>No saved calibrations yet. Each finished run on the arm is saved here.</Note>;
  return (
    <ul>
      {g.saved.map((c) => (
        <li key={c.file} className="border-b border-line py-2 last:border-b-0">
          <div className="flex items-baseline justify-between gap-3">
            <span className="min-w-0 text-ink">
              <span className="break-words">{c.label}</span>
              {c.current && <span className="ml-2 text-[12.5px] whitespace-nowrap text-ok">used at start</span>}
            </span>
            <span className="shrink-0 text-[12.5px] text-ink-3">{when(c.date)}</span>
          </div>
          <p className="text-[12.5px] text-ink-3">
            {c.verdict} · phone {c.phone_on === false ? "off" : grams(c.phone_kg)} · factors {factorsText(c.gravity_factor)} · table{" "}
            {num(c.table_z, 3)} m · sag {triple(c.sag_rad, 4, false)} rad · friction {triple(c.friction_nm, 2, false)} N·m · {c.end_effector}
          </p>
          {c.factors_differ && g.connected && (
            <Status tone="warn">The bridge's gravity factors differ from the ones this was made with ({factorsText(c.gravity_factor)}).</Status>
          )}
          <div className="mt-1.5 flex flex-wrap gap-2">
            <Button onClick={() => send({ type: "gravcal", action: "apply", file: c.file })} disabled={!g.connected || g.busy}>
              Apply
            </Button>
            {c.current ? (
              <Button onClick={() => send({ type: "gravcal", action: "current", file: null })}>Don't use at start</Button>
            ) : (
              <Button onClick={() => send({ type: "gravcal", action: "current", file: c.file })}>Use at start</Button>
            )}
            {c.suggested_gravity_factor && (
              <Button onClick={() => send({ type: "gravcal", action: "start_factors", file: c.file })}>
                Save its factors for the next start
              </Button>
            )}
          </div>
        </li>
      ))}
    </ul>
  );
}

/** The closed-loop gravity calibration (bridge/gravity_check.py) run from the Arm tab, and its saved results. */
export function GravityCalibration() {
  const g = useStore((s) => s.view.gravcal);
  const explain = useStore((s) => s.view.settings?.explain ?? false);
  const send = useStore((s) => s.send);
  const [confirm, setConfirm] = useState<null | "calibrate" | "measure">(null);
  if (!g) return null;
  const job = g.job;
  const running = g.busy && (job.kind === "calibrate" || job.kind === "measure");
  const p = g.payload;
  const set = (key: "table_z" | "label", value: string | number | null) => send({ type: "gravcal", action: "set", key, value });
  const cur = job.passes.length ? job.passes[job.passes.length - 1] : null;
  const showJob = job.kind === "calibrate" || job.kind === "measure";
  const r = job.result;
  const start = g.next_start;

  return (
    <Section title="Gravity calibration" note={running ? `running, ${job.elapsed_s ?? 0} s` : g.connected ? (g.sim ? "sim bridge" : "on the bridge") : "offline"}>
      <Rows
        rows={[
          ["phone", g.connected ? (p ? `${p.phone_on ? "on" : "off"}, ${grams(p.phone_kg)}` : "none (i2rt's stock model)") : dash],
          ["gravity factors", g.connected ? factorsText(g.factors) : dash],
          ["last calibrated", g.last ? `${when(g.last.date)}, ${g.last.label} (${g.last.verdict})` : dash],
        ]}
      />
      {g.wrist_default && (
        <Status tone="warn">
          The wrist's gravity factor is i2rt's default 1.2: with it the mass fit is unreliable (on this arm it reported "a payload mass
          does not explain it"). The calibrated factors were 1.0, 1.1, 1.1, 1.03, 1.0, 1.0; they are read when the bridge starts.
        </Status>
      )}

      <div className="mt-2">
        <Field
          label="Table height, m"
          value={g.table_z === null ? "" : String(g.table_z)}
          placeholder="in the arm's base frame, e.g. -0.022"
          onSend={(v) => set("table_z", v === "" ? null : Number.isFinite(Number(v)) ? Number(v) : v)}
          disabled={running}
        />
        <Field label="Label" value={g.label} placeholder="e.g. iPhone 13 Pro" onSend={(v) => set("label", v)} disabled={running} />
      </div>

      <div className="mt-3 flex flex-wrap gap-2">
        <Button kind="primary" onClick={() => setConfirm("calibrate")} disabled={g.busy || !!g.blocker}>
          Calibrate
        </Button>
        <Button onClick={() => setConfirm("measure")} disabled={g.busy || !!g.measure_blocker}>
          Measure only
        </Button>
        <Button kind="stop" onClick={() => send({ type: "gravcal", action: "stop" })} disabled={!g.busy}>
          Stop
        </Button>
      </div>
      {confirm && !g.busy && (
        <div className="mt-2">
          <Status tone="warn">
            The arm will move slowly ({job.speed} rad/s) through four poses in front of it and back, for a few minutes
            {confirm === "calibrate" ? ", changing the phone mass in the bridge as it goes" : "; nothing is changed"}. Clear the space
            in front of it and keep the power switch in reach.
          </Status>
          <div className="flex gap-2">
            <Button
              kind="primary"
              onClick={() => {
                send({ type: "gravcal", action: confirm });
                setConfirm(null);
              }}
            >
              {confirm === "calibrate" ? "Start calibrating" : "Start measuring"}
            </Button>
            <Button onClick={() => setConfirm(null)}>Cancel</Button>
          </div>
        </div>
      )}
      {!g.busy && (g.blocker || g.measure_blocker) && <Note>Not ready: {g.measure_blocker || g.blocker}.</Note>}
      {job.message &&
        (job.level === "dim" ? <Note>{job.message}</Note> : <Status tone={job.level === "ok" ? "ok" : job.level === "warn" ? "warn" : "fault"}>{job.message}</Status>)}

      {showJob && cur && (
        <>
          <Group label={`Pass ${cur.pass} of ${cur.rounds}`} unit={cur.phone_kg !== null ? `phone ${grams(cur.phone_kg)} in the model` : undefined} />
          {running && job.pose && job.pose.pass === cur.pass && (
            <p className="text-[13px] text-ink-2">
              Measuring {job.pose.pose}, approached from {job.pose.side === "rising" ? "below" : "above"}
            </p>
          )}
          {job.passes.map((ps) => (
            <div key={ps.pass}>
              {job.passes.length > 1 && <p className="mt-2 text-[12.5px] text-ink-3">pass {ps.pass}</p>}
              <PassTable p={ps} />
            </div>
          ))}
        </>
      )}

      {showJob && r && (
        <>
          <Group label={`Result: ${r.verdict}`} />
          <Rows
            rows={[
              ["phone mass now", r.phone_on === false ? "phone off" : grams(r.phone_kg)],
              ["sag left, j2 j3 j4", `${triple(r.sag_rad, 4, false)} rad (tolerance ${r.tolerance_rad})`],
              ["shortfall left", `${triple(r.shortfall_nm, 2, false)} N·m`],
              ["friction, j2 j3 j4", `${triple(r.friction_nm, 2, false)} N·m (no setting removes this)`],
              ["suggested factors", r.suggested_gravity_factor ? factorsText(r.suggested_gravity_factor) : "none"],
            ]}
          />
          {r.suggested_gravity_factor && (
            <>
              <Note>
                Factors are read only when the bridge starts. Save them for the next start, restart the bridge yourself when the arm is
                supported, and run this again: trust them only if the shortfall then reads near zero at every pose.
              </Note>
              {r.file && (
                <Button onClick={() => send({ type: "gravcal", action: "start_factors", file: r.file! })}>Save these factors for the next start</Button>
              )}
            </>
          )}
        </>
      )}

      {showJob && job.log.length > 0 && (
        <details className="mt-2">
          <summary className="cursor-pointer text-[12.5px] text-ink-3">Terminal output</summary>
          <pre className="num mt-1 max-h-[280px] overflow-auto text-[11.5px] leading-[1.45] whitespace-pre text-ink-2">{job.log.join("\n")}</pre>
        </details>
      )}

      <Group label="Saved calibrations" />
      <SavedList g={g} />

      <Group label="Next bridge start" />
      {start.problem && <Status tone="warn">{start.problem}</Status>}
      <p className="text-[13px] text-ink-2">
        {start.args.length ? (
          <>
            Start bridge passes <span className="num">{start.args.join(" ")}</span>
            {start.label ? ` (from ${start.label})` : ""}
            {start.factor_from ? `; the factors are the ones ${start.factor_from} suggested` : ""}.
          </>
        ) : (
          "Nothing is marked for the start: the bridge starts with its own phone mass and gravity factors."
        )}
      </p>

      {explain && (
        <Note>
          This runs bridge/gravity_check.py's loop. Each of four poses is approached from below and from above; half the sum of
          the two resting errors times kp is what the gravity feedforward misses, half the difference is friction. One phone mass
          is fitted to joints 2, 3 and 4 over all poses and set in the bridge in steps of at most 50 g, then everything is measured
          again, up to four times. Every move is checked against the table and for the arm touching itself before it is sent.
        </Note>
      )}
    </Section>
  );
}
