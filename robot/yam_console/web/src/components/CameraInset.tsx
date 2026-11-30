import { chunkAt, frameAt, hasChunks, useRollout } from "../lib/rollout";

/**
 * The policy camera during a replay, inset in the figure's corner: the observation at the playhead (the newest
 * frame the camera had captured by that step, so a camera slower than the control rate repeats frames), and a
 * thumbnail of the observation the chunk in charge was planned from, at its step t.
 */
export function CameraInset() {
  const r = useRollout((s) => s.rollout);
  const step = useRollout((s) => s.step);
  if (!r?.camera) return null;
  const now = frameAt(r, step);
  // With chunks, a thumbnail of what the chunk in charge was planned from; a demonstration has none.
  const chunk = hasChunks(r) ? chunkAt(r, step).chunk : null;
  const obs = chunk ? frameAt(r, chunk.obs_step) : null;
  if (!now) return null;
  return (
    <figure className="absolute top-3 left-3 z-10 m-0 w-[clamp(150px,22%,232px)] select-none" aria-label="Policy camera">
      <div className="relative overflow-hidden rounded-[var(--radius-control)] border border-line bg-figure">
        <img src={now.src} alt={`${r.camera.name} camera at step ${step}`} className="block aspect-[4/3] w-full object-cover" draggable={false} />
        {obs && chunk && (
          <div className="absolute right-1.5 bottom-1.5 w-[34%] overflow-hidden rounded-[5px] border border-[color:var(--bg)]">
            <img src={obs.src} alt={`what chunk ${chunk.id} observed, at step ${chunk.obs_step}`} className="block aspect-[4/3] w-full object-cover" draggable={false} />
          </div>
        )}
      </div>
      <figcaption className="mt-1 rounded-[6px] bg-[color-mix(in_oklch,var(--figure)_85%,transparent)] px-1.5 py-0.5 text-[12px] leading-[1.35] text-ink-3">
        <span className="flex justify-between gap-2">
          <span className="truncate">
            {r.camera.name}
            {r.camera.fps ? ` · ${r.camera.fps} fps` : ""}
            {r.camera.size ? ` · ${r.camera.size[0]}×${r.camera.size[1]}` : ""}
          </span>
          <span className="num shrink-0">
            frame <span className="text-ink">{now.index}</span>
            {now.repeat && " · same"}
          </span>
        </span>
        {chunk ? (
          <span className="block truncate">
            inset: chunk <span className="num text-ink">#{chunk.id}</span> saw step <span className="num text-ink">{chunk.obs_step}</span>
          </span>
        ) : (
          <span className="block truncate">
            step <span className="num text-ink">{step}</span>
            {r.recording ? " · recording" : " · demonstration"}
          </span>
        )}
      </figcaption>
    </figure>
  );
}
