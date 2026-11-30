import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { actionSamples, chunkByIndex, hasChunks, trackingError, useRollout } from "../lib/rollout";

const LABEL_W = 64; // lines the plot up with the RTC strip above
const AXIS_H = 18;
const LANE_H = 9;
const LANE_GAP = 4;
const CHUNKS_Y = AXIS_H + 4;
const CHUNKS_H = 2 * LANE_H + LANE_GAP;
const TRACK_Y = CHUNKS_Y + CHUNKS_H + 10;
const TRACK_H = 28;
const JOINT_H = 13; // one strip per joint, and the gripper
const JOINT_GAP = 3;
const JOINTS_Y = TRACK_Y + TRACK_H + 14;
const JOINT_NAMES = ["j1", "j2", "j3", "j4", "j5", "j6", "grip"];
const JOINTS_H = JOINT_NAMES.length * (JOINT_H + JOINT_GAP) - JOINT_GAP;
const OVERVIEW_Y = JOINTS_Y + JOINTS_H + 12;
const OVERVIEW_H = 10;
const HEIGHT = OVERVIEW_Y + OVERVIEW_H + 2;
const MIN_SPAN = 20; // steps: the closest zoom, 1 s at 20 Hz
const TICK_SECONDS = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600];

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

/** A window [from, to) in bridge steps, kept inside the run and no narrower than MIN_SPAN. */
function clampView(from: number, to: number, steps: number): [number, number] {
  const span = Math.min(steps, Math.max(MIN_SPAN, to - from));
  const a = Math.min(Math.max(0, from), steps - span);
  return [a, a + span];
}

/**
 * The whole run on one time axis, to scroll back through. Zoom with the scroll wheel or a trackpad pinch (about the
 * pointer), pan with a sideways scroll or by dragging the window in the overview bar, and drag on the tracks to
 * scrub: the playhead, the arm, the chunk in the figure and the RTC strip all follow.
 *
 * Tracks: each chunk on one of two lanes (they overlap in time), a thin line while it was being inferred (t to
 * t + d), the plan colour for the steps it played, faint for the planned tail it never played; then the tracking
 * error, how far the gripper was from where the playing action wanted it; then each joint's measured angle at every
 * control step (and the gripper's opening), each strip scaled to that joint's own range over the run.
 */
const CTRL =
  "num h-[26px] min-w-[26px] rounded-[var(--radius-chip)] border border-line-strong px-1.5 text-[12.5px] text-ink transition-colors duration-150 hover:bg-field disabled:cursor-not-allowed disabled:opacity-40";

/**
 * Cut a demonstration into actions at a chosen rate: the figure shows the grip frame each action would command, and
 * the timeline a tick per action, so you can see how coarse or fine the actions (and so the chunks) would be.
 */
function ActionRate({ hz, steps, segments }: { hz: number; steps: number; segments: number }) {
  const actionHz = useRollout((s) => s.actionHz);
  const set = useRollout((s) => s.set);
  const on = actionHz !== null;
  const f = actionHz ?? Math.min(10, hz);
  const n = Math.floor(((steps - segments) * f) / hz) + segments; // about one per 1/f s in each segment, and its first
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12.5px] text-ink-3">
      <label className="inline-flex cursor-pointer items-center gap-1.5 text-ink-2">
        <input type="checkbox" checked={on} onChange={(e) => set({ actionHz: e.target.checked ? f : null })} className="accent-[var(--plan)]" />
        Actions
      </label>
      <input
        type="range"
        min={1}
        max={hz}
        step={1}
        value={f}
        disabled={!on}
        onChange={(e) => set({ actionHz: Number(e.target.value) })}
        aria-label="Action rate, Hz"
        className="w-[160px] accent-[var(--plan)] disabled:opacity-40"
      />
      <span className={`num whitespace-nowrap ${on ? "" : "opacity-50"}`}>
        <span className="text-ink">{f} Hz</span> · {(1000 / f).toFixed(0)} ms apart · <span className="text-ink">{n}</span> actions · a 50-action chunk
        spans <span className="text-ink">{(50 / f).toFixed(1)} s</span>
      </span>
    </div>
  );
}

export function RunTimeline() {
  const r = useRollout((s) => s.rollout);
  const step = useRollout((s) => s.step);
  const playing = useRollout((s) => s.playing);
  const set = useRollout((s) => s.set);
  const actionHz = useRollout((s) => s.actionHz);
  const samples = useMemo(() => (r && actionHz && !hasChunks(r) ? actionSamples(r, actionHz) : null), [r, actionHz]);
  const [box, width] = useWidth<HTMLDivElement>();
  const [view, setView] = useState<[number, number] | null>(null);
  const drag = useRef<"scrub" | "pan" | null>(null);

  const steps = r?.steps ?? 1;
  const [v0, v1] = view ?? [0, steps];
  const plotW = Math.max(width - LABEL_W, 1);
  const x = (s: number) => LABEL_W + ((s - v0) / (v1 - v0)) * plotW;
  const stepAt = (px: number) => v0 + ((px - LABEL_W) / plotW) * (v1 - v0);
  const ox = (s: number) => LABEL_W + (s / steps) * plotW; // the overview bar maps the whole run

  // While playing, page the window along so the playhead stays in view.
  useEffect(() => {
    if (!r || !view || !playing) return;
    if (step < v0 || step > v1) setView(clampView(step - (v1 - v0) * 0.1, step + (v1 - v0) * 0.9, r.steps));
  }, [step, playing, r, view, v0, v1]);

  // Wheel and pinch: listened to directly so the page doesn't scroll (React's wheel listener is passive).
  useEffect(() => {
    const el = box.current;
    if (!el || !r) return;
    const onWheel = (e: WheelEvent) => {
      const rect = el.getBoundingClientRect();
      const px = e.clientX - rect.left;
      if (px < LABEL_W) return;
      e.preventDefault();
      setView((cur) => {
        const [a, b] = cur ?? [0, r.steps];
        const span = b - a;
        if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
          const shift = (e.deltaX / plotW) * span;
          return clampView(a + shift, b + shift, r.steps);
        }
        const factor = Math.exp(e.deltaY * (e.ctrlKey ? 0.01 : 0.0025)); // a pinch arrives as ctrl + wheel
        const anchor = a + ((px - LABEL_W) / plotW) * span;
        return clampView(anchor - (anchor - a) * factor, anchor + (b - anchor) * factor, r.steps);
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [box, r, plotW]);

  if (!r || r.steps < 2) return null; // a recording's first moments have nothing to draw yet

  const zoom = (factor: number) => {
    const anchor = step >= v0 && step <= v1 ? step : (v0 + v1) / 2;
    setView(clampView(anchor - (anchor - v0) * factor, anchor + (v1 - anchor) * factor, r.steps));
  };
  const scrubTo = (px: number) => set({ playing: false, step: Math.max(0, Math.min(r.steps - 1, Math.floor(stepAt(px)))) });
  const panTo = (px: number) => {
    const centre = ((px - LABEL_W) / plotW) * steps;
    const half = (v1 - v0) / 2;
    setView(clampView(centre - half, centre + half, r.steps));
  };
  const onDown = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    if (px < LABEL_W) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = py >= OVERVIEW_Y - 4 ? "pan" : "scrub";
    if (drag.current === "pan") panTo(px);
    else scrubTo(px);
  };
  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!drag.current) return;
    const px = e.clientX - e.currentTarget.getBoundingClientRect().left;
    if (drag.current === "pan") panTo(px);
    else scrubTo(px);
  };
  const onUp = () => (drag.current = null);

  // Time ticks: the finest interval that leaves at least 70 px between labels.
  const span = v1 - v0;
  const tickS = TICK_SECONDS.find((c) => ((c * r.hz) / span) * plotW >= 70) ?? 600;
  const tickSteps = tickS * r.hz;
  const ticks: number[] = [];
  for (let s = Math.ceil(v0 / tickSteps) * tickSteps; s <= v1; s += tickSteps) ticks.push(s);
  const fmtS = (s: number) => `${(s / r.hz).toFixed(tickS >= 1 ? 0 : tickS >= 0.1 ? 1 : 2)} s`;
  const stepTicks = plotW / span >= 6; // zoomed in far enough to mark every control step

  const err = trackingError(r);
  const errMax = Math.max(1, ...err.filter((e): e is number => e !== null));
  const errScale = Math.ceil(errMax);
  const ey = (e: number) => TRACK_Y + TRACK_H - (e / errScale) * TRACK_H;
  let errPath = "";
  let pen = false;
  for (let s = Math.max(0, Math.floor(v0) - 1); s <= Math.min(r.steps - 1, Math.ceil(v1) + 1); s++) {
    const e = err[s];
    if (e === null) {
      pen = false;
      continue;
    }
    errPath += `${pen ? "L" : "M"}${(x(s) + x(s + 1)) / 2},${ey(e)}`;
    pen = true;
  }
  const errNow = err[step];

  // Joints: the measured angle per control step, each strip scaled to the joint's own range over the run, drawn at
  // most about one point per pixel.
  const nJ = Math.min(JOINT_NAMES.length, r.measured[0]?.length ?? 0);
  const stride = Math.max(1, Math.floor(span / plotW));
  const sFrom = Math.max(0, Math.floor(v0) - stride);
  const sTo = Math.min(r.steps - 1, Math.ceil(v1) + stride);
  const joints = Array.from({ length: nJ }, (_, j) => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const q of r.measured) {
      lo = Math.min(lo, q[j]);
      hi = Math.max(hi, q[j]);
    }
    const y0 = JOINTS_Y + j * (JOINT_H + JOINT_GAP);
    const range = hi - lo;
    const jy = (v: number) => y0 + JOINT_H - (range > 1e-6 ? ((v - lo) / range) * JOINT_H : JOINT_H / 2);
    let d = "";
    for (let s = sFrom; s <= sTo; s += stride) d += `${s === sFrom ? "M" : "L"}${x(s + 0.5)},${jy(r.measured[s][j])}`;
    const grip = j === 6;
    const fmt = (v: number) => (grip ? v.toFixed(2) : `${((v * 180) / Math.PI).toFixed(1)}°`);
    return { j, y0, d, now: r.measured[step]?.[j], nowY: r.measured[step] ? jy(r.measured[step][j]) : null, fmt, range };
  });
  const current = r.chunks.findIndex((_, k) => chunkByIndex(r, k, step).executing !== null);
  const demo = !hasChunks(r);
  const segments = r.segments ?? [{ kind: "demo", start: 0, end: r.steps }];
  const zoomed = span < steps - 0.5;

  return (
    <section className="shrink-0 border-t border-line pt-3 pb-4" aria-label="Run timeline">
      <header className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
        <h3 className="shrink-0 font-serif text-[18px] leading-tight font-normal tracking-[-0.01em] whitespace-nowrap text-ink">Run</h3>
        <div className="flex min-w-0 items-center gap-3">
          <span className="num truncate text-[12.5px] whitespace-nowrap text-ink-3">
            <span className="text-ink">{(step / r.hz).toFixed(2)}</span> of {(r.steps / r.hz).toFixed(1)} s · step <span className="text-ink">{step}</span> ·{" "}
            {demo ? `${segments.length} segment${segments.length === 1 ? "" : "s"}${r.recording ? " · recording" : ""}` : `${r.chunks.length} chunks`}
          </span>
          <div className="flex shrink-0 gap-1">
            <button type="button" className={`${CTRL} w-[58px]`} onClick={() => set({ playing: !playing })} aria-label={playing ? "Pause" : "Play"}>
              {playing ? "Pause" : "Play"}
            </button>
            <button type="button" className={CTRL} onClick={() => set({ playing: false, step: Math.max(0, step - 1) })} disabled={step === 0} aria-label="Back one step" title="Back one step (←)">
              ←
            </button>
            <button type="button" className={CTRL} onClick={() => set({ playing: false, step: Math.min(r.steps - 1, step + 1) })} disabled={step >= r.steps - 1} aria-label="Next step" title="Next step (→)">
              →
            </button>
            <span className="w-2" />
            {(
              [
                ["−", "Zoom out", () => zoom(1.6), !zoomed],
                ["+", "Zoom in", () => zoom(1 / 1.6), span <= MIN_SPAN + 0.5],
                ["Fit", "Show the whole run", () => setView(null), !zoomed],
              ] as [string, string, () => void, boolean][]
            ).map(([text, label, onClick, disabled]) => (
              <button
                key={text}
                type="button"
                aria-label={label}
                title={label}
                onClick={onClick}
                disabled={disabled}
                className={CTRL}
              >
                {text}
              </button>
            ))}
          </div>
        </div>
      </header>
      {demo && (
        <div className="mt-1.5">
          <ActionRate hz={r.hz} steps={r.steps} segments={segments.length} />
        </div>
      )}
      <div ref={box} className="relative mt-2 min-w-0 touch-none select-none">
        {width > 0 && (
          <svg
            width={width}
            height={HEIGHT}
            className="block cursor-ew-resize"
            onPointerDown={onDown}
            onPointerMove={onMove}
            onPointerUp={onUp}
            onPointerCancel={onUp}
            role="img"
            aria-label={`Run timeline, ${(r.steps / r.hz).toFixed(1)} s, showing ${(v0 / r.hz).toFixed(1)} to ${(v1 / r.hz).toFixed(1)} s`}
          >
            <defs>
              <clipPath id="run-plot">
                <rect x={LABEL_W} y={0} width={plotW} height={OVERVIEW_Y - 4} />
              </clipPath>
            </defs>

            {/* Track labels */}
            <text x={0} y={CHUNKS_Y + CHUNKS_H / 2 + 4} fill="var(--ink-3)" fontSize={12}>
              {demo ? "segments" : "chunks"}
            </text>
            <text x={0} y={TRACK_Y + TRACK_H / 2 + 4} fill="var(--ink-3)" fontSize={12}>
              tracking
            </text>

            <g clipPath="url(#run-plot)">
              {/* Time axis */}
              {stepTicks &&
                Array.from({ length: Math.ceil(v1) - Math.floor(v0) + 1 }, (_, k) => Math.floor(v0) + k).map((s) => (
                  <line key={`st-${s}`} x1={x(s)} x2={x(s)} y1={AXIS_H - 3} y2={AXIS_H} stroke="var(--line-strong)" />
                ))}
              {ticks.map((s) => (
                <g key={s}>
                  <line x1={x(s)} x2={x(s)} y1={AXIS_H - 6} y2={JOINTS_Y + JOINTS_H} stroke="var(--line)" />
                  <text x={x(s) + 3} y={AXIS_H - 7} fill="var(--ink-3)" fontSize={11} className="num">
                    {fmtS(s)}
                  </text>
                </g>
              ))}
              <line x1={LABEL_W} x2={LABEL_W + plotW} y1={AXIS_H} y2={AXIS_H} stroke="var(--line-strong)" />

              {/* A demonstration's segments (stretches between pauses; a DAgger correction will be one of its own) */}
              {demo &&
                segments.map((sg, k) => {
                  const from = x(sg.start);
                  const to = x(sg.end);
                  const on = step >= sg.start && step < sg.end;
                  return (
                    <g key={k} opacity={on ? 1 : 0.6}>
                      <rect x={from} y={CHUNKS_Y} width={Math.max(1, to - from)} height={LANE_H} rx={1.5} fill="var(--plan)" />
                      {to - from > 60 && (
                        <text x={from + 4} y={CHUNKS_Y + LANE_H - 1.5} fill="var(--bg)" fontSize={9}>
                          {sg.kind} {k + 1}
                        </text>
                      )}
                    </g>
                  );
                })}
              {/* The actions a demonstration gives at the chosen rate: a tick each, under the segments */}
              {samples?.map((sm, k) => (
                <line
                  key={`a${k}`}
                  x1={x(sm.at + 0.5)}
                  x2={x(sm.at + 0.5)}
                  y1={CHUNKS_Y + LANE_H + 2}
                  y2={CHUNKS_Y + LANE_H + 8}
                  stroke="var(--plan)"
                  strokeWidth={sm.at <= step + 1e-9 && (samples[k + 1]?.at ?? Infinity) > step ? 2 : 1}
                />
              ))}

              {/* Chunks: inference line, played steps, unplayed tail */}
              {r.chunks.map((c, k) => {
                const at = chunkByIndex(r, k, step);
                const y = CHUNKS_Y + (k % 2) * (LANE_H + LANE_GAP);
                const mid = y + LANE_H / 2;
                const playedFrom = x(c.land_step);
                const playedTo = x(c.obs_step + at.execEnd);
                const on = k === current;
                return (
                  <g key={c.id} opacity={on ? 1 : 0.55}>
                    <line x1={x(c.obs_step)} x2={x(c.obs_step)} y1={y} y2={y + LANE_H} stroke="var(--ink-3)" />
                    <line x1={x(c.obs_step)} x2={playedFrom} y1={mid} y2={mid} stroke="var(--ink-3)" strokeWidth={1.25} />
                    <rect x={playedTo} y={y + 2} width={Math.max(0, x(c.obs_step + r.H) - playedTo)} height={LANE_H - 4} rx={1} fill="var(--ink-3)" fillOpacity={0.18} />
                    <rect x={playedFrom} y={y} width={Math.max(1, playedTo - playedFrom)} height={LANE_H} rx={1.5} fill="var(--plan)" />
                    {playedTo - playedFrom > 34 && (
                      <text x={playedFrom + 4} y={y + LANE_H - 1.5} fill="var(--bg)" fontSize={9} className="num">
                        #{c.id}
                      </text>
                    )}
                  </g>
                );
              })}

              {/* Tracking error */}
              <line x1={LABEL_W} x2={LABEL_W + plotW} y1={TRACK_Y + TRACK_H} y2={TRACK_Y + TRACK_H} stroke="var(--line-strong)" />
              <path d={errPath} fill="none" stroke="var(--ink-2)" strokeWidth={1.25} strokeLinejoin="round" />

              {/* Joints */}
              {joints.map((jt) => (
                <g key={`j${jt.j}`}>
                  <line x1={LABEL_W} x2={LABEL_W + plotW} y1={jt.y0 + JOINT_H} y2={jt.y0 + JOINT_H} stroke="var(--line)" />
                  <path d={jt.d} fill="none" stroke="var(--ink-2)" strokeWidth={1.1} strokeLinejoin="round" />
                  {jt.nowY !== null && <circle cx={x(step + 0.5)} cy={jt.nowY} r={2} fill="var(--bg)" stroke="var(--ink)" strokeWidth={1.1} />}
                </g>
              ))}

              {/* Playhead */}
              <line x1={x(step + 0.5)} x2={x(step + 0.5)} y1={6} y2={(nJ ? JOINTS_Y + JOINTS_H : TRACK_Y + TRACK_H) + 4} stroke="var(--ink)" strokeWidth={1.5} />
              <path d={`M${x(step + 0.5) - 4},1 h8 l-4,5 z`} fill="var(--ink)" />
              {errNow !== null && <circle cx={x(step + 0.5)} cy={ey(errNow)} r={2.5} fill="var(--bg)" stroke="var(--ink)" strokeWidth={1.25} />}
            </g>
            <text x={LABEL_W + plotW - 2} y={TRACK_Y + 9} textAnchor="end" fill="var(--ink-3)" fontSize={11} className="num">
              {errNow !== null ? `${errNow.toFixed(1)} mm now · ` : ""}
              {errScale} mm
            </text>

            {/* Joint labels and the value at the playhead */}
            {joints.map((jt) => (
              <g key={`jl${jt.j}`}>
                <text x={0} y={jt.y0 + JOINT_H - 2} fill="var(--ink-3)" fontSize={11}>
                  {JOINT_NAMES[jt.j]}
                </text>
                {jt.now !== undefined && (
                  <text x={LABEL_W - 6} y={jt.y0 + JOINT_H - 2} textAnchor="end" fill="var(--ink)" fontSize={10.5} className="num">
                    {jt.fmt(jt.now)}
                  </text>
                )}
              </g>
            ))}

            {/* Overview: the whole run, the window you are looking at, the playhead */}
            <rect x={LABEL_W} y={OVERVIEW_Y} width={plotW} height={OVERVIEW_H} rx={2} fill="var(--field)" />
            {demo &&
              segments.map((sg, k) => (
                <rect key={`sg-${k}`} x={ox(sg.start)} y={OVERVIEW_Y + 3} width={Math.max(1, ox(sg.end) - ox(sg.start))} height={OVERVIEW_H - 6} fill="var(--plan)" fillOpacity={0.45} />
              ))}
            {r.chunks.map((c, k) => {
              const at = chunkByIndex(r, k, step);
              return (
                <rect key={c.id} x={ox(c.land_step)} y={OVERVIEW_Y + 3} width={Math.max(1, ox(c.obs_step + at.execEnd) - ox(c.land_step))} height={OVERVIEW_H - 6} fill="var(--plan)" fillOpacity={0.45} />
              );
            })}
            <rect
              x={ox(v0)}
              y={OVERVIEW_Y - 1}
              width={Math.max(4, ox(v1) - ox(v0))}
              height={OVERVIEW_H + 2}
              rx={2}
              fill="var(--ink)"
              fillOpacity={0.06}
              stroke="var(--ink-2)"
              strokeWidth={1}
              className="cursor-grab"
            />
            <line x1={ox(step + 0.5)} x2={ox(step + 0.5)} y1={OVERVIEW_Y - 2} y2={OVERVIEW_Y + OVERVIEW_H + 2} stroke="var(--ink)" strokeWidth={1.25} />
            <text x={0} y={OVERVIEW_Y + OVERVIEW_H - 1} fill="var(--ink-3)" fontSize={12}>
              run
            </text>
          </svg>
        )}
      </div>
    </section>
  );
}
