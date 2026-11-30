import { useEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { loadRollout, type RolloutSummary } from "../lib/rollout";
import { defaultTitle, previewSrc, renameRun, runSource, runTitle, when } from "../lib/runs";

type Flag = [tone: "fault" | "warn" | "neutral", text: string];

/** What is worth knowing about a run before opening it, worst first, each as a dot and words (never colour alone). */
export function runFlags(r: RolloutSummary): Flag[] {
  const out: Flag[] = [];
  const src = runSource(r);
  if (src === "policy") {
    // An episode rolled out from the arm's pose: the limits that stopped its chunks (the table is the one a crash is behind).
    if (r.limits?.table) out.push(["fault", `table limit, ${r.limits.table} chunk${r.limits.table > 1 ? "s" : ""}`]);
    if (r.limits?.reach) out.push(["warn", `reach limit, ${r.limits.reach} chunk${r.limits.reach > 1 ? "s" : ""}`]);
    if (r.dry_steps) out.push(["fault", `${r.dry_steps} dry step${r.dry_steps > 1 ? "s" : ""}`]);
    if (r.ik_failed) out.push(["fault", `${r.ik_failed} IK fail${r.ik_failed > 1 ? "s" : ""}`]);
    if (r.late_chunks) out.push(["warn", `${r.late_chunks} late chunk${r.late_chunks > 1 ? "s" : ""}`]);
    return out;
  }
  if (!r.frames) out.push(["warn", "no camera"]);
  if (r.reachable !== undefined && r.reachable < 1) out.push(["warn", `arm reaches ${Math.round(r.reachable * 100)} %`]);
  if (r.error_correction) out.push(["neutral", "correction"]);
  return out;
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** The row's second line: when, and what it holds. */
export function runDetail(r: RolloutSummary): string {
  const src = runSource(r);
  if (r.kind === "episode") return `${when(r.created)} · ${r.chunks} chunks · follows ${Math.round((r.followed ?? 1) * 100)} %`;
  if (src === "policy") return `${when(r.created)} · ${r.chunks} chunks · ${r.infer_ms_median.toFixed(0)} ms · d ≤ ${r.d_max}`;
  const parts = [when(r.created)];
  if (src === "umi") {
    if (r.note) parts.push(r.note.replace(/-{2,}/g, " "));
  } else {
    parts.push(plural(r.segments ?? 1, "segment"));
  }
  if (r.frames) parts.push(plural(r.frames, "frame"));
  return parts.join(" · ");
}

/** A run's name, editable in place: click it on the selected row, Enter or leaving the field saves, Esc cancels. */
function Title({ r, selected }: { r: RolloutSummary; selected: boolean }) {
  const [text, setText] = useState<string | null>(null); // null: not editing
  const [error, setError] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const shown = runTitle(r);
  useEffect(() => {
    if (text !== null) input.current?.select();
  }, [text !== null]); // eslint-disable-line react-hooks/exhaustive-deps

  const save = async () => {
    if (text === null) return;
    const next = text.trim() === defaultTitle(r) ? "" : text.trim();
    setText(null);
    if (next === (r.title ?? "").trim()) return;
    try {
      setError("");
      await renameRun(r.id, next);
    } catch (e) {
      setError(`Not renamed: ${(e as Error).message}`);
    }
  };

  if (text !== null) {
    return (
      <input
        ref={input}
        value={text}
        placeholder={defaultTitle(r)}
        aria-label="Demonstration name"
        maxLength={120}
        onChange={(e) => setText(e.target.value)}
        onBlur={save}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          if (e.key === "Escape") setText(null);
          e.stopPropagation();
        }}
        onClick={(e) => e.stopPropagation()}
        className="pointer-events-auto relative z-10 -my-1 -ml-1.5 h-7 w-full min-w-0 rounded-[var(--radius-chip)] border border-line-strong bg-bg px-1.5 text-[14px] font-medium text-ink outline-none focus:border-ink-3"
      />
    );
  }
  return (
    <span className="flex min-w-0 flex-1 flex-col items-start">
      {selected ? (
        <button
          type="button"
          title="Rename"
          onClick={(e) => {
            e.stopPropagation();
            setText(shown);
          }}
          className="pointer-events-auto relative z-10 -my-0.5 -ml-1.5 max-w-full cursor-text truncate rounded-[var(--radius-chip)] border border-transparent px-1.5 py-0.5 text-left font-medium text-ink transition-colors duration-150 hover:border-line-strong"
        >
          {shown}
        </button>
      ) : (
        <span className="max-w-full truncate text-ink">{shown}</span>
      )}
      {error && <span className="text-[12.5px] text-fault">{error}</span>}
    </span>
  );
}

const PREVIEW_W = 240;
const PREVIEW_DELAY_MS = 120;

/**
 * The run's camera, shown beside the list while the pointer is over its row: moving across the row scrubs through
 * the run (left edge the start, right edge the end).
 */
function Preview({ r, rect, frac }: { r: RolloutSummary; rect: DOMRect; frac: number }) {
  const src = previewSrc(r, frac);
  const left = Math.min(rect.right + 10, window.innerWidth - PREVIEW_W - 8);
  const top = Math.max(8, Math.min(rect.top, window.innerHeight - 240));
  return createPortal(
    <div
      className="pointer-events-none fixed z-50 overflow-hidden rounded-[var(--radius-chip)] border border-line-strong bg-bg shadow-[0_8px_24px_oklch(0_0_0/0.25)]"
      style={{ left, top, width: PREVIEW_W }}
    >
      {src ? (
        <img src={src} alt="" className="block w-full bg-figure" />
      ) : (
        <div className="flex h-[120px] items-center justify-center bg-figure text-[12.5px] text-ink-3">No camera frames</div>
      )}
      <div className="h-[2px] bg-line">
        <div className="h-full bg-ink" style={{ width: `${frac * 100}%` }} />
      </div>
      <div className="num flex justify-between px-2 py-1 text-[12px] text-ink-3">
        <span className="truncate">{runTitle(r)}</span>
        <span className="shrink-0 pl-2 text-ink-2">
          {(frac * r.duration_s).toFixed(1)} / {r.duration_s.toFixed(1)} s
        </span>
      </div>
    </div>,
    document.body,
  );
}

/**
 * One run in a list. Click to load it (the figure and timeline play it). On the selected row, click the name to
 * rename it. Hover for its camera preview.
 */
export function RunRow({ r, selected, extra }: { r: RolloutSummary; selected: boolean; extra?: ReactNode }) {
  const f = runFlags(r);
  const [hover, setHover] = useState<{ rect: DOMRect; frac: number } | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const row = useRef<HTMLLIElement>(null);
  const at = (x: number, rect: DOMRect) => Math.max(0, Math.min(1, (x - rect.left) / rect.width));
  useEffect(() => () => window.clearTimeout(timer.current), []);

  return (
    <li
      ref={row}
      className="relative"
      onPointerEnter={(e) => {
        if (e.pointerType !== "mouse") return;
        const x = e.clientX;
        window.clearTimeout(timer.current);
        timer.current = window.setTimeout(() => {
          const rect = row.current?.getBoundingClientRect();
          if (rect) setHover({ rect, frac: at(x, rect) });
        }, PREVIEW_DELAY_MS);
      }}
      onPointerMove={(e) => {
        if (!hover) return;
        const rect = e.currentTarget.getBoundingClientRect();
        setHover({ rect, frac: at(e.clientX, rect) });
      }}
      onPointerLeave={() => {
        window.clearTimeout(timer.current);
        setHover(null);
      }}
      onPointerDown={() => {
        // Picked: the figure plays it now, so the preview steps aside.
        window.clearTimeout(timer.current);
        setHover(null);
      }}
    >
      {/* The whole row selects; the name (on the selected row) sits above it and renames. */}
      <button
        type="button"
        aria-current={selected}
        aria-label={`Open ${runTitle(r)}`}
        onClick={() => loadRollout(r.id)}
        className={`absolute inset-0 w-full border-b border-line transition-colors duration-150 hover:bg-field ${selected ? "bg-field" : ""}`}
      />
      <div className="pointer-events-none relative py-2.5 pr-1 pl-3">
        {selected && <span className="absolute inset-y-1.5 left-0 w-[2px] rounded-full bg-ink" />}
        <span className="flex items-baseline justify-between gap-3">
          <Title r={r} selected={selected} />
          <span className="num shrink-0 text-[12.5px] text-ink-2">{r.duration_s.toFixed(1)} s</span>
        </span>
        <span className="num mt-0.5 block truncate text-[12.5px] text-ink-3">{runDetail(r)}</span>
        {(f.length > 0 || extra) && (
          <span className="mt-1 flex flex-wrap gap-x-3 text-[12.5px]">
            {f.map(([tone, text]) => (
              <span
                key={text}
                className={`inline-flex items-center gap-1.5 ${tone === "fault" ? "text-fault" : tone === "warn" ? "text-warn-ink" : "text-ink-3"}`}
              >
                <span className={`h-1.5 w-1.5 rounded-full ${tone === "fault" ? "bg-fault" : tone === "warn" ? "bg-warn" : "bg-ink-3"}`} />
                {text}
              </span>
            ))}
            {extra}
          </span>
        )}
      </div>
      {hover && <Preview r={r} rect={hover.rect} frac={hover.frac} />}
    </li>
  );
}

