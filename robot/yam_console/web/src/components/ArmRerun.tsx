import { useEffect } from "react";
import { useRollout } from "../lib/rollout";
import { useStore } from "../lib/store";
import type { RerunView } from "../lib/types";
import { Status } from "./charts";
import { Button, KV, Note, Section } from "./controls";
import { Segmented } from "./StatusBar";

const MOVING: RerunView["status"][] = ["to_start", "playing", "stopping", "returning", "stepping"];
const WORDS: Record<RerunView["status"], string> = {
  idle: "not started",
  to_start: "moving to the start",
  ready: "at the start",
  playing: "playing",
  stopping: "pausing",
  stopped: "paused",
  returning: "returning",
  stepping: "stepping",
  done: "at the end",
};

/**
 * While the arm re-runs a rollout, the replay's playhead follows it: the ghost, the chunk, the strips and the
 * camera show the step the arm is on. Paused, the playhead is yours again: scrubbing moves only the ghost.
 */
export function useFollowRerun() {
  const rerun = useStore((s) => s.view.rerun);
  useEffect(() => {
    const { rollout, current } = useRollout.getState();
    if (!rerun || !rollout || rerun.run !== current || rerun.p === null || !MOVING.includes(rerun.status)) return;
    const step = Math.max(0, Math.min(rollout.steps - 1, rerun.step0 + Math.round(rerun.p)));
    useRollout.setState({ playing: false, step });
  }, [rerun]);
}

/**
 * Re-run the loaded rollout on the real arm, through the bridge's limits (yam_console/rerun.py). ``scope`` "run" plays
 * every step the rollout played; "chunk" the steps one chunk played. Move to start first, then Run. Pause slows
 * down along the path and stops a few actions on; Return goes back along it to where Pause was pressed. The step
 * buttons move one action at a time, slowly. Stop in the status bar still disarms at once.
 */
export function ArmRerun({ scope, chunk }: { scope: "run" | "chunk"; chunk?: number | null }) {
  const run = useRollout((s) => s.current);
  const rollout = useRollout((s) => s.rollout);
  const arm = useStore((s) => s.view.arm);
  const rv = useStore((s) => s.view.rerun);
  const explain = useStore((s) => s.view.settings?.explain ?? false);
  const send = useStore((s) => s.send);
  if (!run || !rollout || !rv) return null;

  const mine = rv.run === run && rv.scope === scope && (scope === "run" || rv.chunk === chunk);
  const status = mine ? rv.status : "idle";
  const moving = MOVING.includes(status);
  const ready = !!arm?.connected && arm.armed && arm.robot_ok;
  const act = (action: "to_start" | "play" | "pause" | "return" | "step" | "speed" | "on_pause", extra: { delta?: number; value?: string } = {}) =>
    send({ type: "rerun", action, run, scope, chunk: scope === "chunk" ? chunk : null, ...extra });
  const what = scope === "run" ? "the whole run" : `chunk #${chunk}`;
  const canStep = ready && mine && ["ready", "stopped", "done"].includes(status) && rv.p !== null;
  const tone = rv.level === "ok" ? "ok" : rv.level === "warn" ? "warn" : rv.level === "fault" ? "fault" : null;

  return (
    <Section title="On the arm" note={mine ? WORDS[status] : what}>
      {!arm?.connected ? (
        <p className="text-ink-2">Connect to the bridge in the Arm tab to re-run {what} on the arm.</p>
      ) : !arm.armed ? (
        <p className="text-ink-2">Arm it in the Arm tab first: nothing moves until then. Stop in the status bar disarms at once.</p>
      ) : null}

      <div className="mt-1 flex flex-col gap-2">
        <div className="flex items-center justify-between gap-3">
          <span className="text-ink-2">Speed</span>
          <Segmented
            label="Re-run speed"
            value={rv.speed}
            options={[["half", "Half"], ["full", "Full"], ["fit", "Fit"]]}
            onChange={(v) => act("speed", { value: v })}
          />
        </div>
        <div className="flex items-center justify-between gap-3">
          <span className="text-ink-2">On pause</span>
          <Segmented
            label="On pause"
            value={rv.on_pause}
            options={[["stop", "Stop ahead"], ["return", "Return"]]}
            onChange={(v) => act("on_pause", { value: v })}
          />
        </div>
      </div>

      <div className="mt-3 flex flex-wrap gap-2">
        <Button onClick={() => act("to_start")} disabled={!ready || moving}>
          Move to start
        </Button>
        {moving && status !== "to_start" ? (
          <Button kind="primary" onClick={() => act("pause")} disabled={status === "stopping"} className="w-[84px]">
            Pause
          </Button>
        ) : (
          <Button kind="primary" onClick={() => act("play")} disabled={!ready || !mine || !["ready", "stopped"].includes(status)} className="w-[84px]">
            {status === "stopped" ? "Resume" : "Run"}
          </Button>
        )}
      </div>
      <div className="mt-2 flex flex-wrap gap-2">
        <Button onClick={() => act("step", { delta: -1 })} disabled={!canStep || rv.p === 0}>
          ← Step
        </Button>
        <Button onClick={() => act("step", { delta: 1 })} disabled={!canStep || rv.p === rv.n - 1}>
          Step →
        </Button>
        {mine && status === "stopped" && rv.pause_p !== null && rv.p !== null && Math.abs(rv.p - rv.pause_p) > 0.01 && (
          <Button onClick={() => act("return")} disabled={!ready}>
            Return to {rv.pause_p.toFixed(1)}
          </Button>
        )}
      </div>

      {mine && rv.message && (tone ? <Status tone={tone}>{rv.message}</Status> : <p className="my-2 text-[12.5px] text-ink-3">{rv.message}</p>)}

      <div className="mt-2">
        <KV
          rows={[
            ["path", mine ? `${rv.n} steps · ${(rv.n / rv.hz).toFixed(1)} s` : what],
            ["at action", mine && rv.p !== null ? `${rv.p.toFixed(1)} of ${rv.n - 1}` : "—"],
            ["a pause now stops at", mine && moving && rv.stops_at !== null && status === "playing" ? rv.stops_at.toFixed(1) : "—"],
            ["start is", mine && rv.start_off_deg !== null ? `${rv.start_off_deg.toFixed(1)}° away` : "—"],
            // Below 1, Full would be refused: some joint would pass the bridge's speed limit.
            ["Fit plays at", mine && rv.fit_speed !== null ? (rv.fit_speed < 1 ? `${rv.fit_speed.toFixed(2)} of recorded speed` : "recorded speed") : "—"],
          ]}
        />
      </div>
      {explain && (
        <Note>
          Re-runs the joint targets the bridge played, through the same limits as Send. Move to start goes to the first one; Run plays
          them at half or full speed, or with Fit at the fastest rate that keeps every joint under the bridge's speed limit (a
          handheld demonstration is faster than that as recorded). Pause slows down along the path and stops a few actions on; Return then goes back along the same
          path to where you paused. The step buttons move one action at a time. Scrubbing the timeline only moves the ghost. Stop in
          the status bar disarms at once.
        </Note>
      )}
    </Section>
  );
}
