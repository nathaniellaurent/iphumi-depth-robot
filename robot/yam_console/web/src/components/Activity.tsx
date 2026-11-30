import { useEffect, useRef, useState } from "react";
import { useStore } from "../lib/store";
import type { ActivityEntry } from "../lib/types";

const NO_LINES: string[] = [];

/**
 * Keep an open page on the newest web build: the server reports when the build it serves was made, and a page
 * loaded from an older one reloads itself (production builds only; the dev server has hot reload).
 */
export function useReloadOnNewBuild() {
  const build = useStore((s) => s.view.server?.web_build);
  const first = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (import.meta.env.DEV || !build) return;
    if (first.current === undefined) first.current = build;
    else if (build > first.current + 0.5) location.reload();
  }, [build]);
}

/** A banner under the status bar when the console server runs older code than the files on disk. */
export function StaleServerBanner() {
  const server = useStore((s) => s.view.server);
  if (!server?.stale) return null;
  const files = server.changed.slice(0, 4).join(", ") + (server.changed.length > 4 ? ", …" : "");
  return (
    <div role="status" className="flex shrink-0 items-center gap-2 border-b border-line bg-warn-tint px-6 py-2 text-[12.5px] text-warn-ink">
      <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-warn" />
      {server.reload ? (
        <span>
          The console's code changed ({files}). It restarts on its own as soon as the arm is disarmed: a restart disconnects, which would
          disarm it.
        </span>
      ) : (
        <span>
          The console server is running older code than the files on disk ({files}). Restart it (Ctrl-C in its terminal, then run it
          again), or start it with --reload: until then, newer buttons do nothing.
        </span>
      )}
    </div>
  );
}

const time = (iso: string) => new Date(iso).toLocaleTimeString("en-GB", { hour12: false });

function Lines({ children, follow }: { children: React.ReactNode; follow: unknown }) {
  const box = useRef<HTMLDivElement>(null);
  // Stay pinned to the newest line, unless the reader has scrolled up to look at something.
  useEffect(() => {
    const el = box.current;
    if (el && el.scrollHeight - el.scrollTop - el.clientHeight < 40) el.scrollTop = el.scrollHeight;
  }, [follow]);
  return (
    <div ref={box} className="min-h-0 flex-1 overflow-y-auto px-1 py-2 font-mono text-[11.5px] leading-[1.55]">
      {children}
    </div>
  );
}

function Entry({ e }: { e: ActivityEntry }) {
  const tone = e.level === "error" ? "text-fault" : e.level === "warn" ? "text-warn-ink" : "text-ink";
  return (
    <div className="grid grid-cols-[64px_64px_minmax(0,1fr)] gap-3 border-b border-line py-0.5 last:border-b-0">
      <span className="text-ink-3">{time(e.t)}</span>
      <span className="truncate text-ink-3">{e.source}</span>
      <span className={`whitespace-pre-wrap break-words ${tone}`}>{e.text}</span>
    </div>
  );
}

/**
 * The console's terminal: every command it ran (Bridge tab actions, the camera's Terminal window, teleop, sends) and
 * how each went, newest last; and the camera stream's own output. Shown in the bottom panel's Terminal tab.
 */
export function TerminalView() {
  const activity = useStore((s) => s.view.activity);
  // Select the array itself: a fresh ``[]`` default inside the selector would re-render forever.
  const rawOutput = useStore((s) => s.view.camera?.launcher?.output);
  const output = rawOutput ?? NO_LINES;
  const [tab, setTab] = useState<"commands" | "camera">("commands");
  const entries = activity?.entries ?? [];
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div role="tablist" aria-label="Terminal" className="flex shrink-0 gap-4 px-1 pt-2 text-[12.5px]">
        {(
          [
            ["commands", "Commands"],
            ["camera", "Camera output"],
          ] as const
        ).map(([k, label]) => (
          <button
            key={k}
            role="tab"
            type="button"
            aria-selected={tab === k}
            onClick={() => setTab(k)}
            className={`border-b-[1.5px] pb-0.5 ${tab === k ? "border-ink text-ink" : "border-transparent text-ink-3 hover:text-ink-2"}`}
          >
            {label}
          </button>
        ))}
      </div>
      {tab === "commands" ? (
        <Lines follow={activity?.seq}>
          {entries.length ? entries.map((e) => <Entry key={e.seq} e={e} />) : <p className="text-ink-3">Nothing yet.</p>}
        </Lines>
      ) : (
        <Lines follow={output.join("\n")}>
          {output.length ? (
            <pre className="m-0 whitespace-pre-wrap text-ink">{output.join("\n")}</pre>
          ) : (
            <p className="text-ink-3">The camera stream has printed nothing yet. Start camera opens it in a Terminal window; its output shows here too.</p>
          )}
        </Lines>
      )}
    </div>
  );
}

/** How many entries in the terminal are warnings or errors (for the panel's tab badge). */
export function useProblemCount(): number {
  const activity = useStore((s) => s.view.activity);
  return (activity?.entries ?? []).filter((e) => e.level !== "info").length;
}
