import { useEffect, useState } from "react";
import { Status } from "../components/charts";
import { Button, Note, Section } from "../components/controls";
import { loadRollout } from "../lib/rollout";
import { listEpisodes, rolloutEpisode, umiName, when, type EpisodeListing } from "../lib/runs";
import { useStore } from "../lib/store";

/** "21 Nov, 11:52:09 · 11-20-tape-bowl": when the recording was made (an IphUMI name starts with its UTC time) and its session. */
function recording(name: string): string {
  const session = umiName(name).replace(/ ?demonstration.*$/, "");
  const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2})-(\d{2})-(\d{2})/.exec(name);
  if (!m) return session;
  const [y, mo, d, h, mi, sec] = m.slice(1).map(Number);
  return `${when(new Date(Date.UTC(y, mo - 1, d, h, mi, sec)).toISOString())} · ${session}`;
}

/**
 * Every episode of the dataset the server was started with (--episodes), by number. Pick one and roll it out from
 * where the arm is now (yam_console/episodes.py): the demonstration's motion, relative to the gripper as a policy
 * trained on it would apply it, decoded for the arm through IK and the table and reach limits. Nothing moves: the
 * rollout is loaded like any other, and its On the arm section below runs it. With no arm connected it starts
 * from the model's pose, the one the FK sliders show.
 */
export function EpisodeList() {
  const [data, setData] = useState<EpisodeListing | null>(null);
  const [sel, setSel] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ tone: "ok" | "warn" | "fault"; text: string } | null>(null);
  const connected = useStore((s) => s.view.arm?.connected ?? false);
  const explain = useStore((s) => s.view.settings?.explain ?? false);
  const from = connected ? "the arm's pose" : "the model's pose";
  useEffect(() => {
    listEpisodes()
      .then(setData)
      .catch((e) => setData({ dataset: "", folder: "", error: `Could not ask the console server for the episodes (${(e as Error).message}).`, episodes: [] }));
  }, []);

  const run = async () => {
    if (sel === null) return;
    setBusy(true);
    setMsg(null);
    try {
      const s = await rolloutEpisode(sel);
      const stopped = s.limits ? s.limits.table + s.limits.reach + s.limits.ik : 0;
      const speed = s.fit_speed !== undefined && s.fit_speed < 1 ? ` Its fastest joint needs ${s.peak_rad_s?.toFixed(1)} rad/s as recorded: Fit runs it at ${s.fit_speed.toFixed(2)} of that speed.` : "";
      setMsg({
        tone: s.limits?.table ? "fault" : stopped ? "warn" : "ok",
        text: `Episode ${sel} from ${from}: the arm follows ${Math.round((s.followed ?? 1) * 100)} % of it${stopped ? `, ${stopped} of ${s.chunks} chunks stopped by a limit` : ""}.${speed}`,
      });
      loadRollout(s.id);
    } catch (e) {
      setMsg({ tone: "fault", text: `Not rolled out: ${(e as Error).message}` });
    } finally {
      setBusy(false);
    }
  };

  const eps = data?.episodes ?? [];
  return (
    <Section title="Episodes" note={data ? (eps.length ? `${eps.length} · ${data.dataset}` : data.dataset || "none") : "looking…"}>
      {data?.error ? (
        <p className="text-[12.5px] text-ink-2">{data.error}</p>
      ) : (
        <>
          <ul aria-label="Episodes" className="max-h-[232px] overflow-y-auto border-y border-line">
            {eps.map((e) => (
              <li key={e.index}>
                <button
                  type="button"
                  aria-pressed={e.index === sel}
                  aria-label={`Episode ${e.index}`}
                  title={e.name}
                  onClick={() => setSel(e.index)}
                  className={`relative flex h-8 w-full items-baseline gap-3 border-b border-line pr-2 pl-3 text-left leading-8 transition-colors duration-150 last:border-b-0 hover:bg-field ${e.index === sel ? "bg-field" : ""}`}
                >
                  {e.index === sel && <span className="absolute inset-y-1.5 left-0 w-[2px] rounded-full bg-ink" />}
                  <span className="num w-8 shrink-0 text-right text-ink">{e.index}</span>
                  <span className="num min-w-0 flex-1 truncate text-[12.5px] text-ink-3">{recording(e.name)}</span>
                  <span className="num shrink-0 text-[12.5px] text-ink-2">{e.duration_s.toFixed(1)} s</span>
                </button>
              </li>
            ))}
          </ul>
          <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-2">
            <Button onClick={run} disabled={sel === null || busy}>
              {busy ? "Rolling out…" : `Roll out from ${from}`}
            </Button>
            <span className="text-[12.5px] text-ink-3">{sel === null ? "Pick an episode." : `Episode ${sel}. Nothing moves yet.`}</span>
          </div>
          {msg && <Status tone={msg.tone}>{msg.text}</Status>}
        </>
      )}
      {explain && (
        <Note>
          These are the demonstrations the policy was trained on. Rolling one out applies its motion from where the gripper is now,
          each step relative to the gripper, the way the policy's own actions are applied: the same motion from a different start
          ends somewhere else. IK, the table and the reach limit can each stop a chunk; the arm then holds, and the rest of the path
          shifts with it. To run it, arm the bridge, then Move to start and Run under On the arm.
        </Note>
      )}
    </Section>
  );
}
