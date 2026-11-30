import { Note, Section } from "../components/controls";
import { RunRow } from "../components/RunRow";
import { useRollout, type RolloutSummary } from "../lib/rollout";
import { isDemonstration, umiName } from "../lib/runs";
import { useStore } from "../lib/store";

/**
 * Every policy rollout on disk, grouped by the demonstration it replays, newest first. Click one to load it: the
 * figure, the RTC strip and the timeline play it, and this tab steps through its chunks. Later: live rollouts and the
 * DAgger corrections recorded on them.
 */
export function RolloutList() {
  const { index, current } = useRollout();
  const explain = useStore((s) => s.view.settings?.explain ?? false);
  const runs = (index ?? []).filter((r) => !isDemonstration(r));
  const groups = new Map<string, RolloutSummary[]>();
  for (const r of runs) groups.set(r.demo, [...(groups.get(r.demo) ?? []), r]);
  return (
    <Section title="Rollouts" note={runs.length ? `${runs.length}${runs.some((r) => r.kind === "mock") ? " · mock" : ""}` : "none yet"}>
      {runs.length === 0 && (
        <p className="text-[12.5px] text-ink-3">No policy rollouts yet. Make a mock one with python -m yam_console.mock_rollout &lt;demo folder&gt;.</p>
      )}
      {[...groups].map(([demo, rs]) => (
        <div key={demo} className="mb-3">
          <div className="mb-0.5 flex items-baseline justify-between gap-2 border-b border-line pb-1.5 text-[12.5px]">
            <span className="truncate font-medium text-ink-2" title={demo}>
              {umiName(demo)}
            </span>
            <span className="shrink-0 text-ink-3">replayed</span>
          </div>
          <ul>
            {rs.map((r) => (
              <RunRow key={r.id} r={r} selected={r.id === current} />
            ))}
          </ul>
        </div>
      ))}
      {explain && (
        <Note>
          Each rollout is one run of the policy, kept with everything it predicted and when. These are mock rollouts of a handheld
          demonstration, varied in phase, execution horizon and inference time; real ones, and the DAgger corrections recorded on them,
          will join the list.
        </Note>
      )}
    </Section>
  );
}
