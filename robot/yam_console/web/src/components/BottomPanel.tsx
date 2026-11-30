import { useEffect, useState } from "react";
import { frameAt, hasChunks, useRollout } from "../lib/rollout";
import { useStore } from "../lib/store";
import { useProblemCount, TerminalView } from "./Activity";
import { RtcStrip } from "./RtcStrip";
import { RunTimeline } from "./RunTimeline";

const KEY = "yam-console-panel";
type PanelTab = "policy" | "terminal";

function load(): { open: boolean; tab: PanelTab } {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "");
    if (typeof v?.open === "boolean" && (v.tab === "policy" || v.tab === "terminal")) return v;
  } catch {
    /* nothing saved, or private window */
  }
  return { open: true, tab: "terminal" };
}

/**
 * The panel under the figure, like VS Code's: Policy (the RTC strip and the run timeline of the loaded rollout) or
 * Terminal (every command the console ran, and the camera stream's output). ⌘J (Ctrl+J elsewhere) opens and closes
 * it; closed, its tab row stays so it is one click away. Entering a replay tab shows Policy; leaving it, Terminal.
 */
/** The camera frame at the playhead of a demonstration, beside its timeline (outside the replay tabs). */
function FramePreview() {
  const r = useRollout((s) => s.rollout);
  const step = useRollout((s) => s.step);
  const f = r ? frameAt(r, step) : null;
  if (!r || !f) return <div className="w-[200px] shrink-0" />;
  return (
    <figure className="m-0 w-[200px] shrink-0 pt-3">
      <img src={f.src} alt={`camera at step ${step}`} className="block aspect-[4/3] w-full rounded-[var(--radius-control)] bg-figure object-cover" draggable={false} />
      <figcaption className="num mt-1 flex justify-between text-[12px] text-ink-3">
        <span>
          step <span className="text-ink">{step}</span>
        </span>
        <span>
          frame <span className="text-ink">{f.index}</span>
          {r.recording ? " · live" : ""}
        </span>
      </figcaption>
    </figure>
  );
}

export function BottomPanel({ replaying }: { replaying: boolean }) {
  const [state, setState] = useState(load);
  const recording = useStore((s) => s.view.recording?.status);
  const rollout = useRollout((s) => s.rollout);
  const active = recording === "recording" || recording === "paused";
  const problems = useProblemCount();
  const save = (next: { open: boolean; tab: PanelTab }) => {
    setState(next);
    try {
      localStorage.setItem(KEY, JSON.stringify(next));
    } catch {
      /* not remembered */
    }
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.shiftKey || e.altKey || e.key.toLowerCase() !== "j") return;
      e.preventDefault();
      setState((s) => {
        const next = { ...s, open: !s.open };
        try {
          localStorage.setItem(KEY, JSON.stringify(next));
        } catch {
          /* not remembered */
        }
        return next;
      });
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    setState((s) => ({ ...s, tab: replaying ? "policy" : "terminal" }));
  }, [replaying]);

  // Starting a recording opens the timeline, so the demonstration is seen growing.
  useEffect(() => {
    if (active) setState((s) => ({ ...s, open: true, tab: "policy" }));
  }, [active]);

  const pick = (tab: PanelTab) => save({ open: state.open && state.tab === tab ? false : true, tab });
  const mac = typeof navigator !== "undefined" && /Mac/.test(navigator.platform);

  return (
    <section aria-label="Panel" className="flex shrink-0 flex-col border-t border-line">
      <div className="flex h-9 shrink-0 items-center gap-5 text-[12.5px]">
        <div role="tablist" aria-label="Panel" className="flex items-stretch gap-5 self-stretch">
          {(
            [
              ["policy", "Timeline"],
              ["terminal", "Terminal"],
            ] as const
          ).map(([k, label]) => (
            <button
              key={k}
              role="tab"
              type="button"
              aria-selected={state.tab === k}
              onClick={() => pick(k)}
              className={`-mb-px inline-flex items-center gap-1.5 border-b-[1.5px] font-medium transition-colors duration-150 ${
                state.tab === k && state.open ? "border-ink text-ink" : "border-transparent text-ink-3 hover:text-ink-2"
              }`}
            >
              {label}
              {k === "terminal" && problems > 0 && (
                <span className="inline-flex items-center gap-1 font-normal text-warn-ink">
                  <span className="h-1.5 w-1.5 rounded-full bg-warn" />
                  {problems}
                </span>
              )}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => save({ ...state, open: !state.open })}
          aria-expanded={state.open}
          className="ml-auto inline-flex items-center gap-2 text-ink-3 hover:text-ink-2"
          title={`${state.open ? "Close" : "Open"} the panel (${mac ? "⌘J" : "Ctrl+J"})`}
        >
          <kbd className="num rounded-[4px] border border-line-strong px-1 text-[11px] leading-[16px]">{mac ? "⌘J" : "Ctrl+J"}</kbd>
          {state.open ? "Hide" : "Show"}
        </button>
      </div>
      {state.open && (
        <div className="flex h-[300px] min-h-0 flex-col">
          {state.tab === "terminal" ? (
            <TerminalView />
          ) : rollout && (replaying || active || !hasChunks(rollout)) ? (
            <div className="flex min-h-0 flex-1 gap-5 overflow-y-auto">
              {/* Outside the replay tabs the figure shows the live arm, so a demonstration's video plays here. */}
              {!replaying && !hasChunks(rollout) && <FramePreview />}
              <div className="min-w-0 flex-1">
                <RtcStrip />
                <RunTimeline />
              </div>
            </div>
          ) : (
            <p className="px-1 py-3 text-[12.5px] text-ink-3">Open the Policy or Demonstrations tab to replay a run here, or record a demonstration.</p>
          )}
        </div>
      )}
    </section>
  );
}
