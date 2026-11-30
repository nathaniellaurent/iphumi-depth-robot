import { cameraFps } from "../lib/cameraRate";
import { useStore } from "../lib/store";

const STALE_MS = 2000; // a camera whose newest frame is older than this has stopped

/**
 * The live phone camera, inset in the figure's corner when nothing is being replayed. Frames come from the
 * console's telemetry hub (bridge/camera_stream.py, run from Terminal), fetched again whenever a new one arrives.
 */
export function LiveCamera() {
  const cam = useStore((s) => s.view.camera);
  const live = cam?.cameras.find((c) => c.age_ms < STALE_MS) ?? null;
  if (!cam || !live) return null;
  const fps = cameraFps(live.name);
  return (
    <figure className="absolute top-3 left-3 z-10 m-0 w-[clamp(150px,22%,232px)] select-none" aria-label="Live camera">
      <div className="overflow-hidden rounded-[var(--radius-control)] border border-line bg-figure">
        <img
          src={`/api/camera/${encodeURIComponent(live.name)}.jpg?seq=${live.seq}`}
          alt={`${live.name} camera, live`}
          className="block aspect-[4/3] w-full object-cover"
          draggable={false}
        />
      </div>
      {/* Fixed widths: numbers changing length never push the label around or clip it. */}
      <figcaption className="mt-1 grid grid-cols-[minmax(0,1fr)_auto_auto] items-baseline gap-2 rounded-[6px] bg-[color-mix(in_oklch,var(--figure)_85%,transparent)] px-1.5 py-0.5 text-[12px] text-ink-3">
        <span className="flex min-w-0 items-baseline gap-1.5">
          <span className="h-1.5 w-1.5 shrink-0 self-center rounded-full bg-ok" />
          <span className="truncate">{live.name}</span>
        </span>
        <span className="num w-[6ch] text-right whitespace-nowrap">
          <span className="text-ink">{fps === null ? "–" : fps.toFixed(0)}</span> fps
        </span>
        <span className="num w-[6ch] text-right whitespace-nowrap">{Math.min(live.age_ms, 999)} ms</span>
      </figcaption>
    </figure>
  );
}
