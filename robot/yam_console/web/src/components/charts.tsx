import type { ReactNode } from "react";
import { num } from "../lib/format";

/**
 * Signed horizontal bars from a centre line, one row per value: left for negative, right for positive, full at
 * ±``fullScale``. Ink only; the sign is in the number and the direction (DESIGN.md: no rainbow).
 */
export function Bars({
  rows,
  fullScale,
  digits = 2,
  signed = true,
}: {
  rows: { label: ReactNode; value: number }[];
  fullScale: number;
  digits?: number;
  signed?: boolean;
}) {
  return (
    <div>
      {rows.map((r, i) => {
        const frac = Math.min(Math.abs(r.value) / fullScale, 1) * (signed ? 50 : 100);
        const left = signed ? (r.value < 0 ? 50 - frac : 50) : 0;
        return (
          <div key={i} className="grid h-[26px] grid-cols-[minmax(0,108px)_64px_minmax(0,1fr)] items-center gap-3 border-b border-line last:border-b-0">
            <span className="truncate text-ink-2">{r.label}</span>
            <span className="num text-right text-[13px]">{num(r.value, digits, signed)}</span>
            <span className="relative h-2 rounded-[2px] bg-field">
              {signed && <span className="absolute inset-y-[-3px] left-1/2 w-px bg-line-strong" />}
              <span className="absolute inset-y-0 rounded-[2px] bg-ink" style={{ left: `${left}%`, width: `${frac}%` }} />
            </span>
          </div>
        );
      })}
    </div>
  );
}

const PLOT_FLOOR = 1e-4; // a log axis cannot show zero; smaller errors are drawn at this value

/**
 * IK error against iteration on a log axis, with the current iteration marked. Position is a solid ink line,
 * rotation a dashed one, named in the legend: told apart by line, not by hue.
 */
export function ErrorPlot({ pos, rot, idx }: { pos: number[]; rot: number[]; idx: number }) {
  const W = 360;
  const H = 176;
  const [left, right, top, bottom] = [40, 8, 22, 24];
  const n = Math.max(pos.length - 1, 1);
  const series = [pos, rot].map((s) => s.map((v) => Math.max(v, PLOT_FLOOR)));
  const all = series.flat();
  const lo = Math.floor(Math.log10(Math.min(...all)));
  const hi = Math.max(Math.ceil(Math.log10(Math.max(...all))), lo + 1);
  const x = (i: number) => left + ((W - left - right) * i) / n;
  const y = (v: number) => top + ((H - top - bottom) * (hi - Math.log10(v))) / (hi - lo);
  const decades = Array.from({ length: hi - lo + 1 }, (_, k) => lo + k);
  const tickEvery = Math.max(1, Math.ceil(n / 6));
  const ticks = Array.from({ length: Math.floor(n / tickEvery) + 1 }, (_, k) => k * tickEvery).filter((i) => n - i >= tickEvery / 2 || i === n);
  if (ticks[ticks.length - 1] !== n) ticks.push(n);
  const path = (s: number[]) => s.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const label = (k: number) => (k >= -3 && k <= 3 ? String(10 ** k) : `1e${k}`);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="num block w-full text-[10px]" role="img" aria-label="IK error against iteration">
      {decades.map((k) => (
        <g key={k}>
          <line x1={left} x2={W - right} y1={y(10 ** k)} y2={y(10 ** k)} stroke="var(--line)" />
          <text x={left - 6} y={y(10 ** k) + 3} textAnchor="end" fill="var(--ink-3)">
            {label(k)}
          </text>
        </g>
      ))}
      {ticks.map((i) => (
        <text key={i} x={x(i)} y={H - bottom + 14} textAnchor="middle" fill="var(--ink-3)">
          {i}
        </text>
      ))}
      <line x1={x(idx)} x2={x(idx)} y1={top} y2={H - bottom} stroke="var(--line-strong)" strokeDasharray="2 3" />
      <path d={path(series[0])} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
      <path d={path(series[1])} fill="none" stroke="var(--ink-2)" strokeWidth={1.5} strokeDasharray="4 3" />
      {series.map((s, k) => (
        <circle key={k} cx={x(idx)} cy={y(s[Math.min(idx, s.length - 1)])} r={3.5} fill="var(--bg)" stroke={k ? "var(--ink-2)" : "var(--ink)"} strokeWidth={1.5} />
      ))}
      <g transform={`translate(${left},10)`} fill="var(--ink-2)">
        <line x1={0} x2={16} y1={-3} y2={-3} stroke="var(--ink)" strokeWidth={1.5} />
        <text x={22} y={0}>position, mm</text>
        <line x1={112} x2={128} y1={-3} y2={-3} stroke="var(--ink-2)" strokeWidth={1.5} strokeDasharray="4 3" />
        <text x={134} y={0}>rotation, °</text>
      </g>
    </svg>
  );
}

/** A status line: a mark that carries the state's colour, then words. */
export function Status({ tone, children }: { tone: "ok" | "warn" | "fault"; children: ReactNode }) {
  const dot = { ok: "bg-ok", warn: "bg-warn", fault: "bg-fault" }[tone];
  const text = { ok: "text-ink", warn: "text-warn-ink", fault: "text-fault" }[tone];
  return (
    <p className={`my-2 flex items-baseline gap-2 ${text}`}>
      <span className={`h-1.5 w-1.5 shrink-0 translate-y-[-1px] self-center rounded-full ${dot}`} />
      <span>{children}</span>
    </p>
  );
}
