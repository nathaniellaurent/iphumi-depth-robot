import { useEffect, useRef, useState } from "react";
import { ArmRerun } from "../components/ArmRerun";
import { Button, KV, Note, Section } from "../components/controls";
import { Md } from "../components/Tex";
import { RunRow } from "../components/RunRow";
import { Segmented } from "../components/StatusBar";
import { Transport } from "../components/Transport";
import { loadRollout, useRollout, type RolloutSummary } from "../lib/rollout";
import { day, deleteRun, importUmi, isDemonstration, restoreRun, runSource, runTitle, scanUmi, umiName, when, type UmiCandidate } from "../lib/runs";
import { useStore } from "../lib/store";

type Filter = "all" | "umi" | "teleop";

const minutes = (runs: RolloutSummary[]) => {
  const s = runs.reduce((a, r) => a + r.duration_s, 0);
  return s < 120 ? `${s.toFixed(0)} s` : `${(s / 60).toFixed(1)} min`;
};

const SOURCES: { key: "umi" | "teleop"; title: string; note: string; empty: string }[] = [
  {
    key: "umi",
    title: "UMI handheld",
    note: "imported",
    empty: "None imported yet. Recordings from the IphUMI app in ~/Downloads are listed below to import.",
  },
  {
    key: "teleop",
    title: "Teleop",
    note: "recorded on the arm",
    empty: "None recorded yet. Record one in the Teleop tab: the follower under the leader, with the phone's camera.",
  },
];

/** The runs of one day, under a small date label. */
function ByDay({ runs, current }: { runs: RolloutSummary[]; current: string | null }) {
  const days = new Map<string, RolloutSummary[]>();
  for (const r of runs) days.set(day(r.created), [...(days.get(day(r.created)) ?? []), r]);
  return (
    <>
      {[...days].map(([d, rs]) => (
        <div key={d}>
          <div className="mt-2 pl-3 text-[12px] text-ink-3">{d}</div>
          <ul>
            {rs.map((r) => (
              <RunRow key={r.id} r={r} selected={r.id === current} />
            ))}
          </ul>
        </div>
      ))}
    </>
  );
}

/** IphUMI demonstrations waiting in ~/Downloads, each with Import. */
function ImportUmi() {
  const [found, setFound] = useState<UmiCandidate[] | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState("");
  const scan = () =>
    scanUmi()
      .then(setFound)
      .catch((e) => setMsg(`Could not look in ~/Downloads (${(e as Error).message}).`));
  useEffect(() => {
    scan();
  }, []);

  const run = async (c: UmiCandidate) => {
    setBusy(c.path);
    setMsg("");
    try {
      const id = await importUmi(c.path);
      setMsg(`Imported ${umiName(c.name)}.`);
      loadRollout(id);
      await scan();
    } catch (e) {
      setMsg(`Import failed: ${(e as Error).message}`);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="mt-3">
      <div className="flex items-baseline justify-between gap-2 pl-3 text-[12.5px]">
        <span className="text-ink-2">In ~/Downloads, not imported</span>
        <button type="button" onClick={scan} className="text-ink-3 transition-colors duration-150 hover:text-ink">
          Look again
        </button>
      </div>
      {found === null ? (
        <p className="pl-3 text-[12.5px] text-ink-3">Looking…</p>
      ) : found.length === 0 ? (
        <p className="pl-3 text-[12.5px] text-ink-3">Nothing new.</p>
      ) : (
        <ul>
          {found.map((c) => (
            <li key={c.path} className="flex items-center justify-between gap-3 border-b border-line py-2 pl-3">
              <span className="min-w-0">
                <span className="block truncate text-ink" title={c.name}>
                  {umiName(c.name)}
                </span>
                <span className="num block truncate text-[12.5px] text-ink-3">
                  {c.recorded ? when(c.recorded) : ""}
                  {c.frames ? ` · ${c.frames} frames` : ""} · {c.mb.toFixed(0)} MB{c.error_correction ? " · correction" : ""}
                </span>
              </span>
              <Button onClick={() => run(c)} disabled={busy !== null}>
                {busy === c.path ? "Importing…" : "Import"}
              </Button>
            </li>
          ))}
        </ul>
      )}
      {msg && <p className="mt-1.5 pl-3 text-[12.5px] text-ink-2">{msg}</p>}
    </div>
  );
}

const CONFIRM_S = 4;

/** Delete, on a second click within a few seconds: the run moves to runs/trash/, and the panel offers Undo. */
function DeleteButton({ sel, onDeleted }: { sel: RolloutSummary; onDeleted: (trash: string, title: string) => void }) {
  const [armedAt, setArmedAt] = useState<number | null>(null);
  const [left, setLeft] = useState(CONFIRM_S);
  const [err, setErr] = useState("");
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (armedAt === null) return;
    timer.current = window.setInterval(() => {
      const s = CONFIRM_S - Math.floor((Date.now() - armedAt) / 1000);
      if (s <= 0) setArmedAt(null);
      else setLeft(s);
    }, 200);
    return () => window.clearInterval(timer.current);
  }, [armedAt]);
  useEffect(() => setArmedAt(null), [sel.id]); // another run selected: start over

  const click = async () => {
    if (armedAt === null) {
      setErr("");
      setLeft(CONFIRM_S);
      setArmedAt(Date.now());
      return;
    }
    setArmedAt(null);
    try {
      onDeleted(await deleteRun(sel.id), runTitle(sel));
    } catch (e) {
      setErr(`Not deleted: ${(e as Error).message}`);
    }
  };
  return (
    <div className="mt-3">
      <Button kind={armedAt !== null ? "stop" : "quiet"} onClick={click}>
        {armedAt !== null ? `Confirm delete (${left} s)` : "Delete"}
      </Button>
      {armedAt !== null && (
        <p className="mt-1.5 text-[12.5px] text-ink-3">
          Moves it to runs/trash/{sel.kind === "umi" ? " with its imported recording" : ""}; Undo puts it back.
        </p>
      )}
      {err && <p className="mt-1.5 text-[12.5px] text-fault">{err}</p>}
    </div>
  );
}

/** What the selected demonstration is, by where it came from. */
function Selected({ sel, onDeleted }: { sel: RolloutSummary; onDeleted: (trash: string, title: string) => void }) {
  const { rollout, step, playing } = useRollout();
  const loading = rollout?.summary?.id !== sel.id;
  const src = runSource(sel);
  const u = !loading ? rollout?.umi : undefined;
  const cam = !loading ? rollout?.camera : undefined;
  const rows: [React.ReactNode, React.ReactNode][] = [[src === "umi" ? "recorded" : "made", when(sel.created)]];
  if (src === "umi") {
    if (u) {
      rows.push(["session · side", `${u.session || "—"} · ${u.side || "—"}`]);
      rows.push(["phone · gripper", <span className="font-sans text-[12.5px]">{`${u.device || "—"} · ${u.gripper || "—"}`}</span>]);
    }
    rows.push([<Md text="length · $f$" />, `${sel.duration_s.toFixed(1)} s · ${sel.steps} steps · ${sel.hz} Hz`]);
    if (u) rows.push(["poses", `${u.poses}${u.pose_hz ? ` at ${u.pose_hz} Hz` : ""}`]);
    rows.push(["camera", sel.frames ? `${sel.frames} frames${u ? `${u.ultrawide ? " · ultrawide" : ""}${u.depth ? " · depth" : ""}` : ""}` : "none"]);
    if (sel.reachable !== undefined)
      rows.push(["arm can follow", sel.reachable < 1 ? <span className="text-warn-ink">{Math.round(sel.reachable * 100)} %</span> : "all of it"]);
  } else {
    rows.push(["end effector", <span className="font-sans text-[12.5px]">{sel.end_effector}</span>]);
    rows.push([<Md text="length · $f$" />, `${sel.duration_s.toFixed(1)} s · ${sel.steps} steps · ${sel.hz} Hz`]);
    rows.push(["segments", sel.segments ?? 1]);
    rows.push([
      "camera",
      sel.frames ? `${sel.frames} frames${cam?.size ? ` · ${cam.size[0]} × ${cam.size[1]} video` : cam && !cam.video ? " · previews only" : ""}` : "none",
    ]);
    rows.push([
      "tracking, median · max",
      sel.tracking_mm_median === null ? "—" : `${sel.tracking_mm_median.toFixed(1)} · ${sel.tracking_mm_max!.toFixed(1)} mm`,
    ]);
  }
  const file = src === "umi" ? (u?.folder ?? `runs/umi/${sel.demo}`) : `runs/rollouts/${sel.id}.json`;
  return (
    <>
      <Section title={runTitle(sel)} note={loading ? "loading…" : src === "umi" ? "UMI handheld" : "teleop"}>
        <Transport />
        <p className="num mt-2 mb-3 text-[12.5px] text-ink-3">
          {rollout && !loading ? (
            <>
              <span className="text-ink">{(step / rollout.hz).toFixed(2)}</span> of {(rollout.steps / rollout.hz).toFixed(1)} s · step{" "}
              <span className="text-ink">{step}</span>
              {playing ? "" : " · paused"}
            </>
          ) : (
            "loading…"
          )}
        </p>
        <KV rows={rows} />
        <p className="mt-2 truncate text-[12.5px] text-ink-3" title={file}>
          {file}
        </p>
        <DeleteButton sel={sel} onDeleted={onDeleted} />
      </Section>
      {!loading && src === "teleop" && <ArmRerun scope="run" />}
    </>
  );
}

/**
 * Every demonstration, by where it came from: handheld UMI recordings imported into the repo, and teleop ones
 * recorded on the arm. Click one to play it in the figure and timeline; click its name again to rename it; hover for
 * its camera. Policy rollouts are in the Policy tab.
 */
export function DemonstrationsPanel() {
  const { index, current, error } = useRollout();
  const explain = useStore((s) => s.view.settings?.explain ?? false);
  const [filter, setFilter] = useState<Filter>("all");
  const demos = (index ?? []).filter(isDemonstration);
  const bySource = (k: "umi" | "teleop") => demos.filter((r) => runSource(r) === k);
  const sel = demos.find((r) => r.id === current);
  const [deleted, setDeleted] = useState<{ trash: string; title: string } | null>(null);
  const [undoMsg, setUndoMsg] = useState("");
  const undo = async () => {
    if (!deleted) return;
    try {
      const id = await restoreRun(deleted.trash);
      setDeleted(null);
      setUndoMsg("");
      loadRollout(id);
    } catch (e) {
      setUndoMsg(`Could not put it back: ${(e as Error).message}`);
    }
  };

  return (
    <div className="px-6 pb-8">
      <Section title="Demonstrations" note={`${demos.length} · ${minutes(demos)}`}>
        {error && <p className="mb-2 text-[12.5px] text-fault">{error}</p>}
        {deleted && (
          <div className="mb-3 flex items-baseline justify-between gap-3 rounded-[var(--radius-chip)] bg-field px-3 py-2 text-[12.5px]">
            <span className="min-w-0 truncate text-ink-2">
              Deleted {deleted.title}: in runs/trash/.{undoMsg && <span className="text-fault"> {undoMsg}</span>}
            </span>
            <span className="flex shrink-0 gap-3">
              <button type="button" onClick={undo} className="font-medium text-ink hover:underline">
                Undo
              </button>
              <button type="button" onClick={() => setDeleted(null)} className="text-ink-3 hover:text-ink" aria-label="Dismiss">
                ×
              </button>
            </span>
          </div>
        )}
        <Segmented
          label="Show"
          value={filter}
          onChange={setFilter}
          options={[
            ["all", "All"],
            ["umi", `UMI ${bySource("umi").length}`],
            ["teleop", `Teleop ${bySource("teleop").length}`],
          ]}
        />
        {SOURCES.filter((s) => filter === "all" || filter === s.key).map((s) => {
          const runs = bySource(s.key);
          return (
            <div key={s.key} className="mt-5">
              <div className="flex items-baseline justify-between gap-2 border-b border-line pb-1.5 text-[12.5px]">
                <span className="font-medium text-ink-2">{s.title}</span>
                <span className="shrink-0 text-ink-3">{runs.length ? `${runs.length} · ${minutes(runs)} · ${s.note}` : s.note}</span>
              </div>
              {runs.length ? <ByDay runs={runs} current={current} /> : <p className="mt-2 pl-3 text-[12.5px] text-ink-3">{s.empty}</p>}
              {s.key === "umi" && <ImportUmi />}
            </div>
          );
        })}
        {explain && (
          <Note>
            A demonstration is a person doing the task, kept with the camera the policy will see. UMI ones come from the handheld
            gripper, recorded by the IphUMI app and imported here (copied into runs/umi/); their path is set down in the arm's
            workspace where the arm could follow it. Teleop ones are recorded on the arm, the follower under the leader. Click a
            name on the selected row to rename it.
          </Note>
        )}
      </Section>
      {sel && <Selected sel={sel} onDeleted={(trash, title) => setDeleted({ trash, title })} />}
    </div>
  );
}
