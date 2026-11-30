import { KV, Note, Section, Slider } from "../components/controls";
import { Md, Tex } from "../components/Tex";
import { ArmRerun } from "../components/ArmRerun";
import { Status } from "../components/charts";
import { TITLE as LIMIT_TITLE } from "../components/PolicyLimit";
import { EpisodeList } from "./Episodes";
import { RolloutList } from "./Rollouts";
import { Transport } from "../components/Transport";
import { actionLook, chunkAt, GHOST_EVERY, row0, useRollout, type ChunkAt, hasChunks } from "../lib/rollout";
import { useStore } from "../lib/store";

const W = 272; // the strip's drawing width; it scales to the dock

/** The chunk as H cells in action order: what the bridge plays, what it already played, what it never will. */
function ChunkStrip({ at, H, focus, onPick }: { at: ChunkAt; H: number; focus: number; onPick: (i: number) => void }) {
  const { chunk, executing, execEnd } = at;
  const cell = W / H;
  const pct = (i: number) => `${(i / H) * 100}%`;
  const ticks: [number, string][] = [
    ...(chunk.d / H > 0.1 ? ([[0, "0"]] as [number, string][]) : []),
    [chunk.d, "d"],
    ...(execEnd < H ? ([[execEnd, "s + d'"]] as [number, string][]) : []),
    [H, "H"],
  ];
  return (
    <div className="mt-4">
      <svg
        viewBox={`0 0 ${W} 40`}
        className="block w-full cursor-pointer"
        role="img"
        aria-label={`Chunk ${chunk.id}: ${H} actions`}
        onClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          onPick(Math.min(H - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * H))));
        }}
      >
        {Array.from({ length: H }, (_, i) => {
          const { fill, opacity } = actionLook(at.kind(i), executing !== null && i < executing, chunk.ik_ok[i]);
          return <rect key={i} x={i * cell + 0.5} y={12} width={cell - 1} height={16} rx={1} fill={fill} fillOpacity={opacity} />;
        })}
        {executing !== null && <path d={`M${executing * cell + cell / 2 - 3.5},3 h7 l-3.5,5 z`} fill="var(--ink)" />}
        <rect x={focus * cell + 0.5} y={32} width={cell - 1} height={2.5} rx={1} fill="var(--ink)" />
      </svg>
      <div className="relative h-5 text-[12.5px] text-ink-3">
        {ticks.map(([i, label]) => (
          <span
            key={label}
            className={`absolute top-0 whitespace-nowrap ${i === 0 ? "" : i === H ? "-translate-x-full" : "-translate-x-1/2"}`}
            style={{ left: pct(i) }}
          >
            <Tex src={label} />
          </span>
        ))}
      </div>
      <div className="mt-1.5 grid grid-cols-2 gap-x-4 gap-y-1 text-[12.5px] text-ink-3">
        <Key fill="var(--ink-3)" opacity={0.45}>played by the last chunk</Key>
        <Key fill="var(--plan)" opacity={1}>execution horizon</Key>
        <Key fill="var(--ink-3)" opacity={0.22}>stale, replaced</Key>
        <span className="inline-flex items-center gap-1.5">
          <svg width="10" height="8" aria-hidden="true">
            <path d="M1.5,1 h7 l-3.5,5 z" fill="var(--ink)" />
          </svg>
          executing now
        </span>
        <span className="col-span-2 inline-flex items-center gap-1.5">
          <svg width="22" height="10" aria-hidden="true">
            <line x1={1} x2={21} y1={5} y2={5} stroke="var(--ink-3)" strokeDasharray="3 2" />
            <circle cx={11} cy={5} r={2} fill="var(--ink-3)" />
          </svg>
          in the figure: before inpainting
        </span>
      </div>
    </div>
  );
}

function Key({ fill, opacity, children }: { fill: string; opacity: number; children: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <svg width="10" height="10" aria-hidden="true">
        <rect x={0.5} y={0.5} width={9} height={9} rx={1.5} fill={fill} fillOpacity={opacity} />
      </svg>
      {children}
    </span>
  );
}

export function PolicyPanel() {
  const { rollout: r, error, step, playing, set } = useRollout();
  const explain = useStore((s) => s.view.settings?.explain ?? false);
  const variant = useStore((s) => s.view.scene?.variant);

  if (!r) {
    return (
      <div className="px-6 pb-8">
        <EpisodeList />
        <RolloutList />
        <Section title="Action chunk" note="no policy running">
          {error ? (
            <p className="text-ink-2">{error}</p>
          ) : (
            <p className="text-ink-2">Nothing is running a policy, and no rollout is loaded. Pick one above.</p>
          )}
        </Section>
      </div>
    );
  }

  if (!hasChunks(r)) {
    return (
      <div className="px-6 pb-8">
        <EpisodeList />
        <RolloutList />
        <Section title="Action chunk" note={r.recording ? "recording" : "demonstration"}>
          <p className="text-ink-2">
            {r.recording ? "A demonstration is being recorded" : "This run is a demonstration"}: the arm followed the leader, so it has no
            action chunks. Its timeline and camera are in the panel below (⌘J), and the Demonstrations tab replays it. Pick a rollout above to step through its chunks.
          </p>
        </Section>
      </div>
    );
  }

  const at = chunkAt(r, step);
  const c = at.chunk;
  const focus = at.executing ?? c.d;
  // Stepping moves the playback itself, one bridge step at a time: the arm, the executing action and the played
  // dots all follow, and crossing a handover switches to the chunk the bridge was playing then.
  const goTo = (s: number) => set({ playing: false, step: Math.max(0, Math.min(r.steps - 1, s)) });
  // An action of this chunk the bridge actually ran (d until the next chunk landed): jump to the step it ran at.
  const toAction = (i: number) => at.kind(i) === "execute" && goTo(row0(c) + i);
  // A policy run on the arm (yam_console/policy_run.py): d is the bridge's own reply, RTC's weights stay inside the policy.
  const policyRun = c.start_step !== undefined;
  const failed = c.ik_ok.filter((ok) => !ok).length;
  // RTC inpainting: how far the guidance pulled each action from the policy's raw output, in mm.
  const shift = c.grip.map((g, i) => 1000 * Math.hypot(g[0] - c.grip_raw[i][0], g[1] - c.grip_raw[i][1], g[2] - c.grip_raw[i][2]));
  const most = shift.indexOf(Math.max(...shift));
  const inpainted = at.index > 0 && shift[most] >= 0.5;
  const runs = at.execEnd - c.d;
  // A dataset episode rolled out from the arm's pose (yam_console/episodes.py): its chunks carry the limit that
  // stopped them, ik_ok means "followed", and the arm re-runs the whole of it, not one chunk.
  const episode = r.summary?.kind === "episode";

  return (
    <div className="px-6 pb-8">
      <EpisodeList />
      <RolloutList />
      <Section title="Action chunk" note={<span className="num">#{c.id}{r.source.startsWith("mock") ? " · mock" : episode ? ` · episode ${r.summary?.episode}` : ""}</span>}>
        {variant && variant !== r.end_effector && (
          <p className="mb-2 text-[12.5px] text-warn-ink">
            This rollout was made for {r.end_effector}; pick that end effector to see it in the figure.
          </p>
        )}
        <Transport />
        <div className="mt-2">
          <Slider label={<Md text="Action $i$" />} value={focus} min={c.d} max={at.execEnd - 1} step={1} digits={0} signed={false} onChange={toAction} />
        </div>
        <ChunkStrip at={at} H={r.H} focus={focus} onPick={toAction} />

        {policyRun ? (
          <p className="mt-5 text-[12.5px] text-ink-2">
            <Tex src={`d = ${c.d}`} />: the bridge's reply to this chunk (it took over at step {c.land_step}).
          </p>
        ) : (
          <div className="mt-5 space-y-1.5">
            <Tex display src="d = \left\lceil t_{\text{inference}}\, f \right\rceil" />
            <Tex display src={`d = \\lceil \\mathbf{${(c.infer_ms / 1000).toFixed(3)}}\\,\\text{s} \\times ${r.hz}\\,\\text{Hz} \\rceil = \\mathbf{${c.d}}`} />
          </div>
        )}
        <div className="mt-3">
          <KV
            rows={[
              [<Md text="observation step $t$" />, c.obs_step],
              ...(policyRun && row0(c) !== c.obs_step ? ([["row 0 at step", row0(c)]] as [React.ReactNode, React.ReactNode][]) : []),
              [<Md text="$H$ · $s$ · $f$" />, `${r.H} · ${r.s} · ${r.hz} Hz`],
              ["inference", `${c.infer_ms.toFixed(0)} ms`],
              ["executed actions", runs > 0 ? `${c.d} to ${at.execEnd - 1} (${runs})` : "none"],
              ["inpainting, max", inpainted ? `${shift[most].toFixed(1)} mm, i ${most}` : at.index > 0 ? "none" : "none, first chunk"],
              c.weights
                ? [<Md text="$W(i)$ · moved" />, `${c.weights[focus].toFixed(2)} · ${shift[focus].toFixed(1)} mm`]
                : [<Md text="$W(i)$" />, c.rtc
                    ? `not exposed by the policy client (given d ${c.rtc.inference_delay}, horizon ${c.rtc.execution_horizon}${c.rtc.guided ? "" : ", no guidance"})`
                    : "not recorded"],
              [episode ? "followed" : "IK reached", failed ? <span className="text-fault">{`${r.H - failed} of ${r.H}`}</span> : `${r.H} of ${r.H}`],
              ...(c.limit
                ? ([["stopped by", <span className={c.limit.kind === "table" ? "text-fault" : "text-warn-ink"}>{`${LIMIT_TITLE[c.limit.kind]}, action ${c.limit.row}`}</span>]] as [React.ReactNode, React.ReactNode][])
                : []),
              [policyRun ? "policy step" : "bridge step", `${step}${r.summary?.running ? " · running" : playing ? "" : " · paused"}`],
            ]}
          />
        </div>
        {c.limit && <Status tone={c.limit.kind === "table" ? "fault" : "warn"}>{c.limit.text}</Status>}
        {explain && (
          <>
            <Note>
              A chunk is <Tex src="H" /> actions, one per control step, planned from the observation at step <Tex src="t" />. The first{" "}
              <Tex src="d" /> steps went by while the model was thinking, so the last chunk played them. This chunk then runs until the next
              one lands, <Tex src="s + d'" /> steps after <Tex src="t" />. Everything after that is stale: planned, never played.
            </Note>
            <Note>
              In the figure, each dot is where an action puts the gripper, in the world frame, and the line joins them in order. Pause, then
              Back and Next, to step the replay one control step at a time: the arm moves, played dots dim, and past a
              handover the next chunk takes over. The larger dot with axes is the action executing. RTC inpainting
              pulls the new chunk's first actions towards the plan already running, by the guidance weight <Tex src="W(i)" />: 1 up
              to <Tex src="d" />, falling to 0 at <Tex src="H - s" />. The small dots on the dashed line are what the policy output
              before that pull; each thin line is how far an action was moved. The very faint arm is where the arm will be {GHOST_EVERY} actions
              ahead of the executing one.
            </Note>
          </>
        )}
      </Section>
      {episode ? <ArmRerun scope="run" /> : <ArmRerun scope="chunk" chunk={c.id} />}
    </div>
  );
}
