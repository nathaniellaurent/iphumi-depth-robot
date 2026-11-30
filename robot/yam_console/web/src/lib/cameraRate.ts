/**
 * A steady frame rate for each live camera: frames counted over the last WINDOW_S seconds, from the hub's frame
 * counter (``seq``) as each view update brings it. The hub's own ``fps`` averages the gap between consecutive frames,
 * which swings by several fps with a few tens of ms of arrival jitter; a count over a window does not.
 */
import { useStore } from "./store";

const WINDOW_S = 3.0;
const samples = new Map<string, [number, number][]>(); // camera -> (time s, frame count), oldest first

useStore.subscribe((state) => {
  const now = performance.now() / 1000;
  for (const c of state.view.camera?.cameras ?? []) {
    const list = samples.get(c.name) ?? [];
    const last = list[list.length - 1];
    if (last && c.seq < last[1]) list.length = 0; // the stream restarted: its counter went back to 0
    if (!last || last[1] !== c.seq || now - last[0] > 0.25) list.push([now, c.seq]);
    while (list.length > 2 && now - list[0][0] > WINDOW_S) list.shift();
    samples.set(c.name, list);
  }
});

/** Frames per second from ``name`` over the last three seconds, or null until there is half a second to go on. */
export function cameraFps(name: string): number | null {
  const list = samples.get(name);
  if (!list || list.length < 2) return null;
  const [t0, n0] = list[0];
  const [t1, n1] = list[list.length - 1];
  return t1 - t0 >= 0.5 ? (n1 - n0) / (t1 - t0) : null;
}
