import { useEffect, useRef, useState, type ReactNode, type Ref } from "react";
import { num } from "../lib/format";

/** A titled section: Newsreader title, an optional muted note on the same line (units, frame, state). */
export function Section({ title, note, children }: { title: ReactNode; note?: ReactNode; children: ReactNode }) {
  return (
    <section className="pt-6 pb-2">
      <header className="mb-3 flex items-baseline justify-between gap-3">
        <h3 className="shrink-0 font-serif text-[22px] leading-tight font-normal tracking-[-0.015em] text-ink">{title}</h3>
        {note && <span className="truncate text-[12.5px] whitespace-nowrap text-ink-3">{note}</span>}
      </header>
      {children}
    </section>
  );
}

/** Explain prose: the textbook's paragraphs. */
export function Note({ children }: { children: ReactNode }) {
  return <p className="my-2 max-w-[60ch] font-serif text-[15px] leading-[1.5] text-ink-2">{children}</p>;
}

/** A small muted group label inside a section (e.g. "Position", with its unit). */
export function Group({ label, unit }: { label: string; unit?: string }) {
  return (
    <div className="mt-4 mb-1 flex items-baseline gap-2 border-b border-line pb-1.5 text-[12.5px] font-medium text-ink-2">
      {label}
      {unit && <span className="font-normal text-ink-3">{unit}</span>}
    </div>
  );
}

type ButtonKind = "quiet" | "primary" | "stop";

export function Button({
  kind = "quiet",
  children,
  onClick,
  disabled,
  className = "",
  ref,
}: {
  kind?: ButtonKind;
  children: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  className?: string;
  ref?: Ref<HTMLButtonElement>;
}) {
  const look = {
    quiet: "border border-line-strong text-ink hover:bg-field",
    primary: "bg-ink text-on-ink hover:bg-ink-hover",
    stop: "bg-stop text-on-stop hover:brightness-110",
  }[kind];
  return (
    <button
      ref={ref}
      type="button"
      disabled={disabled}
      onClick={onClick}
      className={`h-[34px] shrink-0 rounded-[var(--radius-control)] px-4 text-[13px] font-medium whitespace-nowrap transition-[background-color,filter] duration-150 ease-[var(--ease-out-soft)] disabled:cursor-not-allowed disabled:opacity-40 ${look} ${className}`}
    >
      {children}
    </button>
  );
}

export function Switch({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      onClick={() => onChange(!checked)}
      className={`relative h-[18px] w-[30px] shrink-0 rounded-full transition-colors duration-150 ${checked ? "bg-ink" : "bg-line-strong"}`}
    >
      <span
        className={`absolute top-[2px] left-[2px] h-[14px] w-[14px] rounded-full bg-bg transition-transform duration-150 ease-[var(--ease-out-soft)] ${checked ? "translate-x-[12px]" : ""}`}
      />
    </button>
  );
}

export function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <div className="flex h-8 items-center justify-between gap-3 text-ink-2">
      <span>{label}</span>
      <Switch checked={checked} onChange={onChange} label={label} />
    </div>
  );
}

export function Select<T extends string>({
  label,
  value,
  options,
  onChange,
  className = "",
  compactLabel = false,
}: {
  label?: string;
  compactLabel?: boolean; // hide the visible label on narrow windows (it stays as the accessible name)
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
  className?: string;
}) {
  const select = (
    // Our own chevron, inset from the edge: the native arrow sits flush against the border and cannot be padded.
    // ``className`` sizes the wrapper; the select fills it.
    <span className={`relative inline-flex min-w-0 ${className}`}>
      <select
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value as T)}
        className="h-[34px] w-full min-w-0 appearance-none truncate rounded-[var(--radius-control)] border border-line-strong bg-bg pr-8 pl-2.5 text-[13px] text-ink"
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
      <svg
        aria-hidden="true"
        viewBox="0 0 12 12"
        className="pointer-events-none absolute top-1/2 right-2.5 h-3 w-3 -translate-y-1/2 text-ink-2"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M3 4.5 6 7.5 9 4.5" />
      </svg>
    </span>
  );
  if (!label) return select;
  return (
    <label className="flex min-w-0 items-center gap-2 text-[12.5px] whitespace-nowrap text-ink-3">
      <span className={compactLabel ? "max-[1279px]:sr-only" : ""}>{label}</span>
      {select}
    </label>
  );
}

/**
 * A labelled slider with a numeric field. While dragging it shows its own value and reports each change;
 * otherwise it shows ``value`` (the server's), so every open tab stays in step.
 */
export function Slider({
  label,
  value,
  min,
  max,
  step,
  digits = 1,
  signed = true,
  onChange,
}: {
  label: ReactNode;
  value: number;
  min: number;
  max: number;
  step: number;
  digits?: number;
  signed?: boolean;
  onChange: (v: number) => void;
}) {
  const [local, setLocal] = useState<number | null>(null);
  const [text, setText] = useState<string | null>(null);
  const shown = local ?? value;
  // Range inputs fire about once per frame, and the session applies every queued intent in one tick, so each
  // change is sent as it happens (no rAF batching: rAF stalls in background tabs).
  const emit = (v: number) => {
    setLocal(v);
    onChange(v);
  };
  const commit = () => {
    const v = Number((text ?? "").replace("−", "-").replace("+", ""));
    if (Number.isFinite(v)) onChange(Math.min(max, Math.max(min, v)));
    setText(null);
  };
  const pct = ((shown - min) / (max - min)) * 100;
  return (
    <div className="grid h-8 grid-cols-[minmax(0,108px)_minmax(0,1fr)_64px] items-center gap-3">
      <span className="truncate text-ink-2">{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={shown}
        onChange={(e) => emit(Number(e.target.value))}
        onPointerUp={() => setLocal(null)}
        onBlur={() => setLocal(null)}
        className="slider w-full min-w-0"
        style={{ ["--fill" as string]: `${pct}%` }}
      />
      <input
        value={text ?? num(shown, digits, signed)}
        onChange={(e) => setText(e.target.value)}
        onFocus={(e) => {
          setText(num(shown, digits, signed));
          e.target.select();
        }}
        onBlur={commit}
        onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
        className="num h-7 w-full rounded-[var(--radius-chip)] border border-line bg-field px-2 text-right text-[13px] text-ink"
      />
    </div>
  );
}

export function Tabs<T extends string>({
  tabs,
  value,
  onChange,
  trailing,
}: {
  tabs: T[];
  value: T;
  onChange: (t: T) => void;
  trailing?: ReactNode;
}) {
  const list = useRef<HTMLDivElement>(null);
  // A narrow dock scrolls the strip sideways: keep the open tab in view.
  useEffect(() => {
    list.current?.querySelector<HTMLElement>('[aria-selected="true"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [value]);
  return (
    <div className="flex h-11 shrink-0 items-stretch gap-[22px] overflow-x-auto border-b border-line px-6 [scrollbar-width:none]">
      <div ref={list} role="tablist" className="flex items-stretch gap-[clamp(14px,1.6vw,22px)]">
        {tabs.map((t) => (
          <button
            key={t}
            role="tab"
            type="button"
            aria-selected={t === value}
            onClick={() => onChange(t)}
            className={`group relative -mb-px shrink-0 text-[13px] font-medium whitespace-nowrap transition-colors duration-150 ${
              t === value ? "text-ink" : "text-ink-3 hover:text-ink-2"
            }`}
          >
            {t}
            {/* The underline: full for the open tab; on hover, a fainter one grows out from the centre (as on BASES). */}
            <span
              aria-hidden="true"
              className={`absolute inset-x-0 bottom-0 h-[1.5px] origin-center transition-transform duration-200 ease-[var(--ease-out-soft)] ${
                t === value ? "scale-x-100 bg-ink" : "scale-x-0 bg-line-strong group-hover:scale-x-100"
              }`}
            />
          </button>
        ))}
      </div>
      {trailing && <div className="ml-auto flex items-center">{trailing}</div>}
    </div>
  );
}

export function KV({ rows }: { rows: [ReactNode, ReactNode][] }) {
  return (
    <dl>
      {rows.map(([k, v], i) => (
        <div key={i} className="flex h-[26px] items-center justify-between gap-4 border-b border-line last:border-b-0">
          <dt className="text-ink-2">{k}</dt>
          <dd className="num text-right text-[13px] text-ink">{v}</dd>
        </div>
      ))}
    </dl>
  );
}
