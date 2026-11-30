import { useLayoutEffect, useRef, useState } from "react";
import { actionLook, chunkAt, chunkByIndex, row0, useRollout, type ChunkAt, hasChunks } from "../lib/rollout";
import { Tex } from "./Tex";

const LABEL_W = 64; // room for the row labels
const ROW_H = 18;
const ROW_GAP = 8;
const TOP = 20; // room above the rows for the t + d label

function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(0);
  useLayoutEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

/**
 * The previous chunk and the current one on one bridge-step axis, as the RTC paper's Figure 3 lays them out. Each
 * row is a chunk's H actions at the steps they were planned for, coloured as in the panel and the 3D dots: the
 * execution horizon in the plan colour (dimmed once played), what the other chunk played or replaced in faint ink.
 * Dashed rules mark the current chunk's t, t + d (it lands), t + s (the next inference starts) and t + H; the solid
 * line is the playhead. Click anywhere to move the playhead to that step.
 */
export function RtcStrip() {
  const r = useRollout((s) => s.rollout);
  const step = useRollout((s) => s.step);
  const set = useRollout((s) => s.set);
  const [ref, width] = useWidth<HTMLDivElement>();
  if (!r || !hasChunks(r)) return null; // demonstrations have no chunks to hand over

  const cur = chunkAt(r, step);
  const prev: ChunkAt | null = cur.index > 0 ? chunkByIndex(r, cur.index - 1, step) : null;
  const c = cur.chunk;
  const from = prev ? Math.min(prev.chunk.obs_step, row0(prev.chunk)) : c.obs_step;
  const to = row0(c) + r.H;
  const plotW = Math.max(width - LABEL_W, 1);
  const cell = plotW / (to - from);
  const x = (s: number) => LABEL_W + (s - from) * cell;
  const rows: [ChunkAt, number, string][] = [
    ...(prev ? ([[prev, TOP, "A_{t-s}"]] as [ChunkAt, number, string][]) : []),
    [cur, TOP + (prev ? ROW_H + ROW_GAP : 0), "A_t"],
  ];
  const axisY = TOP + rows.length * (ROW_H + ROW_GAP) + 2;
  const height = axisY + 30; // the playhead's arrow under the axis, then the rule labels
  const marks: [number, string][] = [
    [c.obs_step, "t"],
    [c.obs_step + r.s, "t+s"],
    [row0(c) + r.H, "t+H"],
  ];
  const lands = c.land_step;
  // Dry ticks: steps after the previous chunk's last action and before this one landed. The bridge had nothing.
  const dryFrom = prev ? row0(prev.chunk) + r.H : lands;
  const dry = Math.max(0, lands - dryFrom);
  const late = c.d > r.H - r.s;

  const pick = (e: React.MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - box.left;
    if (px < LABEL_W) return;
    const s = Math.floor(from + (px - LABEL_W) / cell);
    set({ playing: false, step: Math.max(0, Math.min(r.steps - 1, s)) });
  };

  return (
    <section className="shrink-0 border-t border-line pt-3 pb-4" aria-label="Real-time chunking timeline">
      <header className="flex flex-wrap items-baseline justify-between gap-x-3">
        <h3 className="shrink-0 font-serif text-[18px] leading-tight font-normal tracking-[-0.01em] whitespace-nowrap text-ink">Real-time chunking</h3>
        <span className="num truncate text-[12.5px] whitespace-nowrap text-ink-3">
          chunk <span className="text-ink">#{c.id}</span>
          {prev && (
            <>
              {" "}after <span className="text-ink">#{prev.chunk.id}</span>
            </>
          )}{" "}
          · <Tex src="d" /> <span className={late ? "text-warn-ink" : "text-ink"}>{c.d}</span> · <Tex src="s" /> <span className="text-ink">{r.s}</span> ·{" "}
          <Tex src="H" /> <span className="text-ink">{r.H}</span> · <Tex src="f" /> <span className="text-ink">{r.hz}</span> Hz · <Tex src="\Delta t" /> <span className="text-ink">{(1000 / r.hz).toFixed(0)}</span> ms · step{" "}
          <span className="text-ink">{step}</span>
        </span>
      </header>
      <div ref={ref} className="relative mt-2 min-w-0">
        {width > 0 && (
          <>
            <svg width={width} height={height} className="block cursor-pointer" onClick={pick} role="img" aria-label={`Chunks ${prev ? `${prev.chunk.id} and ` : ""}${c.id} on the step axis`}>
              {rows.map(([row, y]) =>
                Array.from({ length: r.H }, (_, i) => {
                  const s = row0(row.chunk) + i;
                  const kind = row.kind(i);
                  const { fill, opacity } = actionLook(kind, kind === "execute" && s < step, row.chunk.ik_ok[i]);
                  return <rect key={`${row.chunk.id}-${i}`} x={x(s) + 0.5} y={y} width={Math.max(cell - 1, 0.5)} height={ROW_H} rx={1} fill={fill} fillOpacity={opacity} />;
                }),
              )}
              <line x1={LABEL_W} x2={width} y1={axisY} y2={axisY} stroke="var(--line-strong)" />
              {Array.from({ length: dry }, (_, k) => (
                <rect key={`dry-${k}`} x={x(dryFrom + k) + 0.5} y={axisY - 3} width={Math.max(cell - 1, 1)} height={6} rx={1} fill="var(--fault)" />
              ))}
              {marks.map(([s]) => (
                <line key={s} x1={x(s)} x2={x(s)} y1={TOP - 4} y2={axisY + 4} stroke="var(--ink-3)" strokeDasharray="2 3" />
              ))}
              <line x1={x(lands)} x2={x(lands)} y1={4} y2={axisY + 4} stroke="var(--plan)" strokeDasharray="2 3" />
              {/* The playhead: from the top of the rows down to an arrow under the axis, clear of the t + d label. */}
              <line x1={x(step) + cell / 2} x2={x(step) + cell / 2} y1={TOP - 2} y2={axisY + 2} stroke="var(--ink)" strokeWidth={1.5} />
              <path d={`M${x(step) + cell / 2 - 4},${axisY + 8} h8 l-4,-5 z`} fill="var(--ink)" />
            </svg>
            {rows.map(([row, y, label]) => (
              <span key={label} className="absolute left-0 text-[12.5px] whitespace-nowrap text-ink-3" style={{ top: y + ROW_H / 2 - 10 }}>
                <Tex src={label} /> <span className="num">#{row.chunk.id}</span>
              </span>
            ))}
            <span className="absolute text-[12.5px] whitespace-nowrap text-ink-2" style={{ left: x(lands) + 4, top: -1 }}>
              <Tex src="t+d" /> lands
            </span>
            {marks.map(([s, label]) => (
              <span
                key={label}
                className="absolute -translate-x-1/2 text-[12.5px] whitespace-nowrap text-ink-3"
                style={{ left: Math.min(Math.max(x(s), LABEL_W + 8), width - 14), top: axisY + 10 }}
              >
                <Tex src={label} />
              </span>
            ))}
          </>
        )}
      </div>
      {(dry > 0 || late) && (
        <p className="text-[12.5px]">
          {dry > 0 ? (
            <span className="text-fault">
              The bridge ran dry for <span className="num">{dry}</span> step{dry > 1 ? "s" : ""} before chunk #{c.id} landed.
            </span>
          ) : (
            <span className="text-warn-ink">
              <Tex src={`d = ${c.d}`} /> is past <Tex src={`H - s = ${r.H - r.s}`} />: no planned actions were left to freeze.
            </span>
          )}
        </p>
      )}
    </section>
  );
}
