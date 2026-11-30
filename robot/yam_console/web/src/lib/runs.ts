/**
 * What the Demonstrations and Policy tabs need to list runs: where each came from, its name, its camera previews,
 * and the calls that change the library (rename, re-read the index, import a UMI recording).
 */
import { useRollout, type RolloutSummary } from "./rollout";

export type RunSource = "umi" | "teleop" | "policy";

export function runSource(r: RolloutSummary): RunSource {
  return r.kind === "umi" ? "umi" : r.kind === "demo" ? "teleop" : "policy";
}

export const isDemonstration = (r: RolloutSummary) => runSource(r) !== "policy";

export const when = (iso: string) =>
  new Date(iso).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", second: "2-digit" });

export const day = (iso: string) => new Date(iso).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric" });

const clock = (iso: string) => new Date(iso).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", second: "2-digit" });

/** An IphUMI recording's name without its time and id prefix, dashes and underscores as spaces: "11-4 test demonstration right". */
export const umiName = (name: string) =>
  name
    .replace(/^\d{4}-\d{2}-\d{2}T[\d-]+\.\d+Z_\d+_/, "")
    .replace(/-{2,}|_/g, " ")
    .trim();

/** What a run is called: its title if it has one, else a default made from where and when it was recorded. */
export function defaultTitle(r: RolloutSummary): string {
  const src = runSource(r);
  if (src === "umi") return umiName(r.demo) || "UMI demonstration";
  if (src === "teleop") return `Teleop ${clock(r.created)}`;
  return r.note || r.id;
}

export const runTitle = (r: RolloutSummary) => r.title?.trim() || defaultTitle(r);

/** The folder under runs/frames/ holding the run's 480 px camera previews (NNNNN.jpg). */
export const frameFolder = (r: RolloutSummary) => (runSource(r) === "teleop" ? r.id : r.demo);

/** The preview at a fraction 0..1 through the run, or null if it saved no camera frames. */
export function previewSrc(r: RolloutSummary, frac: number): string | null {
  const n = r.frames ?? 0;
  if (n <= 0) return null;
  const i = Math.max(0, Math.min(n - 1, Math.floor(frac * n)));
  return `/mock/frames/${encodeURIComponent(frameFolder(r))}/${String(i).padStart(5, "0")}.jpg`;
}

/** Re-read runs/rollouts/index.json (after a rename, an import, or a recording saved). */
export async function refreshIndex(): Promise<void> {
  const r = await fetch("/mock/rollouts/index.json", { cache: "no-store" });
  if (r.ok) useRollout.setState({ index: (await r.json()) as RolloutSummary[] });
}

/** Give a run a title ("" for its default name), then re-read the index. Throws with the server's reason. */
export async function renameRun(id: string, title: string): Promise<void> {
  const r = await fetch(`/api/runs/${encodeURIComponent(id)}/title`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `${r.status}`);
  const cur = useRollout.getState();
  const sum = cur.rollout?.summary;
  if (cur.rollout && sum?.id === id) useRollout.setState({ rollout: { ...cur.rollout, summary: { ...sum, title } } });
  await refreshIndex();
}

/** An IphUMI demonstration found in ~/Downloads that is not in the library yet (yam_console/demos.py scan). */
export interface UmiCandidate {
  name: string;
  path: string;
  session: string;
  side: string;
  frames: number | null;
  recorded: string;
  error_correction: boolean;
  mb: number;
}

export async function scanUmi(): Promise<UmiCandidate[]> {
  const r = await fetch("/api/demos/scan", { cache: "no-store" });
  if (!r.ok) throw new Error(`${r.status}`);
  return (await r.json()) as UmiCandidate[];
}

/** Import one recording scanUmi listed; resolves to the new run's id once its file is written. */
export async function importUmi(path: string): Promise<string> {
  const r = await fetch("/api/demos/import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `${r.status}`);
  const { id } = (await r.json()) as { id: string };
  await refreshIndex();
  return id;
}

/** One episode of the dataset the server was started with (yam_console/episodes.py, --episodes). */
export interface EpisodeRow {
  index: number;
  steps: number;
  duration_s: number;
  name: string; // the recording it was converted from, "" if the dataset does not say
}

export interface EpisodeListing {
  dataset: string;
  folder: string;
  error: string; // why there are none (no dataset there, nothing to read it with), else ""
  episodes: EpisodeRow[];
}

export async function listEpisodes(): Promise<EpisodeListing> {
  const r = await fetch("/api/episodes", { cache: "no-store" });
  if (!r.ok) throw new Error(`${r.status}`);
  return (await r.json()) as EpisodeListing;
}

/**
 * Roll one episode out from the arm's pose now (the model's pose with no arm connected): the server writes the
 * rollout file and this resolves to its summary once the index lists it. Throws with the server's reason.
 */
export async function rolloutEpisode(episode: number): Promise<RolloutSummary> {
  const r = await fetch("/api/episodes/rollout", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ episode }),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `${r.status}`);
  const summary = (await r.json()) as RolloutSummary;
  await refreshIndex();
  return summary;
}

/** Move a run to runs/trash/ (yam_console/demos.py delete_run). Unloads it if it was loaded. Resolves to the trash
 * entry's name, which restoreRun takes to undo. */
export async function deleteRun(id: string): Promise<string> {
  const r = await fetch(`/api/runs/${encodeURIComponent(id)}/delete`, { method: "POST" });
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `${r.status}`);
  const { trash } = (await r.json()) as { trash: string };
  if (useRollout.getState().current === id) {
    useRollout.setState({ current: null, rollout: null, step: 0 });
    const url = new URL(location.href);
    url.searchParams.delete("run");
    history.replaceState(null, "", url);
  }
  await refreshIndex();
  return trash;
}

/** Put a deleted run back; resolves to its id. */
export async function restoreRun(trash: string): Promise<string> {
  const r = await fetch("/api/runs/restore", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ trash }),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `${r.status}`);
  const { id } = (await r.json()) as { id: string };
  await refreshIndex();
  return id;
}
