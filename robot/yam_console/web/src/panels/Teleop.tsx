import { Status } from "../components/charts";
import { Button, KV, Note, Section } from "../components/controls";
import { Pill } from "../components/StatusBar";
import { cameraFps } from "../lib/cameraRate";
import { num } from "../lib/format";
import { useStore } from "../lib/store";

const STALE_MS = 200; // a leader reading older than this: the leader is not answering

/**
 * Teleop: the follower under the leader arm (a YAM with the teaching handle, read by the bridge next to the arm).
 * Engage ramps the follower to the leader over at least 3 s, then it follows every servo tick through the bridge's
 * clip and its own rate limit. It stops, holding where it is, on Disengage, the handle's button, a disarm, the leader
 * going quiet, or the follower falling too far behind. Stop in the status bar still disarms at once.
 */
export function TeleopPanel() {
  const t = useStore((s) => s.view.teleop);
  const cam = useStore((s) => s.view.camera);
  const message = useStore((s) => s.view.arm?.message);
  const arm = useStore((s) => s.view.arm);
  const explain = useStore((s) => s.view.settings?.explain ?? false);
  const send = useStore((s) => s.send);
  if (!t) return null;

  const fresh = t.age_ms !== null && t.age_ms < STALE_MS;
  const camLive = cam?.cameras.find((c) => c.age_ms < 2000);
  const ready = t.connected && t.armed && t.available && fresh;

  const launcher = cam?.launcher;
  const running = !!launcher?.running;

  return (
    <div className="px-6 pb-8">
      <Section title="Camera" note={camLive ? `${camLive.name} · ${(cameraFps(camLive.name) ?? camLive.fps).toFixed(0)} fps` : running ? "starting" : "off"}>
        <div className="flex flex-wrap items-center gap-2">
          <Pill tone={camLive ? "ok" : running ? "warn" : "neutral"}>{camLive ? "Live" : running ? "Waiting for frames" : "Off"}</Pill>
          {running ? (
            <Button onClick={() => send({ type: "camera", action: "stop" })}>Stop camera</Button>
          ) : (
            <>
              <Button onClick={() => send({ type: "camera", action: "start", source: "iphone" })} disabled={!cam?.listening}>
                Start camera
              </Button>
              <Button onClick={() => send({ type: "camera", action: "start", source: "synthetic" })} disabled={!cam?.listening}>
                Test card
              </Button>
            </>
          )}
        </div>
        {!cam?.listening && <Status tone="warn">The console's camera port is off{cam?.error ? `: ${cam.error}` : ""}.</Status>}
        {launcher?.message && <p className="mt-2 text-[12.5px] text-ink-3">{launcher.message}</p>}
        {explain && (
          <Note>
            macOS gives the camera only to apps that ask for it, so Start camera opens a Terminal window that streams the iPhone (Continuity
            Camera) to this console, each frame tagged with the bridge's step. Test card streams a synthetic picture instead.
          </Note>
        )}
      </Section>

      <Section title="Leader" note={!t.connected ? "bridge offline" : !t.available ? "none" : t.sim ? "simulated" : (t.channel ?? "")}>
        <div className="flex flex-wrap gap-1.5">
          {!t.connected ? (
            <Pill tone="neutral">Bridge not connected</Pill>
          ) : !t.available ? (
            <Pill tone="fault">No leader arm</Pill>
          ) : (
            <Pill tone={fresh ? "ok" : "fault"}>{fresh ? `Leader ${t.sim ? "sim" : t.channel}` : "Leader not answering"}</Pill>
          )}
          {t.teleop && <Pill tone={t.engaging ? "warn" : "ok"}>{t.engaging ? "Engaging" : "Following"}</Pill>}
        </div>
        {t.connected && !t.available && (
          <Note>
            The bridge has no leader arm. Plug the leader's USB-CAN adapter into this Mac and restart the bridge (Bridge tab), or start it with
            --sim-leader on --sim to try teleop with the sliders.
          </Note>
        )}
        {t.error && <Status tone="fault">Leader: {t.error}</Status>}
        {t.sim && t.available && (
          <p className="mt-2 text-[12.5px] text-ink-3">Simulated leader: move it with the FK sliders or the IK goal in the right dock.</p>
        )}
      </Section>

      <Section title="Teleop" note={t.teleop ? (t.engaging ? "ramping to the leader" : "follower under the leader") : "off"}>
        <div className="flex flex-wrap gap-2">
          {t.teleop ? (
            <Button onClick={() => send({ type: "teleop", on: false })} className="w-[112px]">
              Disengage
            </Button>
          ) : (
            <Button kind="primary" onClick={() => send({ type: "teleop", on: true })} disabled={!ready} className="w-[112px]">
              Engage
            </Button>
          )}
          {t.connected && !t.armed && (
            // After Engage so that, once armed, this button goes and Engage stays put: no double-click engages.
            <Button onClick={() => send({ type: "arm" })} disabled={arm?.robot_ok === false}>
              Arm
            </Button>
          )}
        </div>
        {!t.armed && t.connected && (
          <p className="mt-2 text-[12.5px] text-ink-3">Arm first: arming moves nothing, Engage then ramps the follower to the leader.</p>
        )}
        {message && <p className="mt-2 text-[12.5px] text-ink-3">{message.text}</p>}
        {!t.teleop && t.reason && t.reason !== "turned off" && <Status tone="warn">Teleop stopped: {t.reason}.</Status>}

        {t.joints.length > 0 && (
          <table className="mt-3 w-full text-[13px]">
            <thead>
              <tr className="h-8 border-b border-line text-[12.5px] text-ink-3">
                <th className="text-left font-normal" />
                <th className="text-right font-normal">leader °</th>
                <th className="text-right font-normal">follower °</th>
                <th className="text-right font-normal">gap</th>
              </tr>
            </thead>
            <tbody>
              {t.joints.map((j) => {
                const f = (v: number, signed = true) => (j.gripper ? `${num(v, 0, false)}%` : num(v, 1, signed));
                const big = !j.gripper && Math.abs(j.gap) > 5;
                return (
                  <tr key={j.label} className="h-8 border-b border-line last:border-b-0">
                    <td className="text-ink-2">{j.label}</td>
                    <td className="num text-right">{f(j.leader)}</td>
                    <td className="num text-right">{f(j.follower)}</td>
                    <td className={`num text-right ${big ? "text-warn-ink" : ""}`}>{j.gripper ? `${num(j.gap, 0)}%` : num(j.gap, 1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
        <div className="mt-2">
          <KV
            rows={[
              ["leader reading", t.age_ms === null ? "—" : `${t.age_ms.toFixed(0)} ms old`],
            ]}
          />
        </div>
        {explain && (
          <Note>
            Engage ramps the follower from where it is to the leader over at least 3 s, then it follows the leader through the bridge's
            joint limits. The handle's top button engages it too; holding either button for a second disengages. It stops and holds if
            the leader stops answering or the follower falls more than 0.3 rad behind. Stop in the status bar disarms at once.
          </Note>
        )}
      </Section>

      <RecordingSection />
    </div>
  );
}

const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

/**
 * Recording a demonstration (demo_recorder.py): the console's buttons, or the teaching handle's while teleop is on.
 * One handle button starts and stops a recording, the other pauses and resumes; Swap picks which (whichever is white).
 * A recording grows in the panel below; when it stops it is saved to Runs and loaded for replay.
 */
function RecordingSection() {
  const rec = useStore((s) => s.view.recording);
  const t = useStore((s) => s.view.teleop);
  const recordButton = useStore((s) => s.view.settings?.record_button ?? 1);
  const explain = useStore((s) => s.view.settings?.explain ?? false);
  const send = useStore((s) => s.send);
  if (!rec || !t) return null;
  const active = rec.status === "recording" || rec.status === "paused";
  const act = (action: "start" | "pause" | "resume" | "stop" | "discard") => send({ type: "record", action });
  const role = (i: number) => (i === recordButton ? "start / stop" : "pause / resume");
  const note =
    rec.status === "recording" ? `recording ${clock(rec.duration_s)}` : rec.status === "paused" ? `paused at ${clock(rec.duration_s)}` : rec.status === "saving" ? "saving" : "off";

  return (
    <Section title="Recording" note={note}>
      <div className="flex flex-wrap items-center gap-2">
        {rec.status === "recording" && <Pill tone="neutral">Recording</Pill>}
        {rec.status === "paused" && <Pill tone="warn">Paused</Pill>}
        {!active ? (
          <Button onClick={() => act("start")} disabled={!t.connected || rec.status === "saving"}>
            Record
          </Button>
        ) : (
          <>
            {rec.status === "recording" ? <Button onClick={() => act("pause")}>Pause</Button> : <Button onClick={() => act("resume")}>Resume</Button>}
            <Button onClick={() => act("stop")}>Stop and save</Button>
            <Button onClick={() => act("discard")}>Discard</Button>
          </>
        )}
      </div>
      {active && (
        <p className="num mt-2 text-[12.5px] text-ink-3">
          {rec.steps} steps · {rec.frames} frames · {rec.segments} segment{rec.segments === 1 ? "" : "s"}
        </p>
      )}
      {rec.message && <p className="mt-2 text-[12.5px] text-ink-3">{rec.message}</p>}

      {t.available && (
        <table className="mt-3 w-full text-[13px]">
          <thead>
            <tr className="h-8 border-b border-line text-[12.5px] text-ink-3">
              <th className="text-left font-normal">handle button</th>
              <th className="text-left font-normal">now</th>
              <th className="text-left font-normal">in teleop</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {[0, 1].map((i) => (
              <tr key={i} className="h-8 border-b border-line last:border-b-0">
                <td className="text-ink-2">{i === 0 ? "top (0)" : "second (1)"}</td>
                <td className={t.buttons[i] > 0.5 ? "font-medium text-ink" : "text-ink-3"}>{t.buttons[i] > 0.5 ? "pressed" : "up"}</td>
                <td className="text-ink">{role(i)}</td>
                <td className="text-right">
                  {t.sim && (
                    <button type="button" onClick={() => send({ type: "sim_button", i })} className="text-[12.5px] text-ink-3 underline hover:text-ink-2">
                      press
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {t.available && (
        <div className="mt-2 flex items-center justify-between gap-3 text-[12.5px] text-ink-3">
          <span>Press each to see which is white: white should start and stop.</span>
          <Button onClick={() => send({ type: "set", key: "record_button", value: recordButton ? 0 : 1 })}>Swap</Button>
        </div>
      )}
      {explain && (
        <Note>
          With teleop on, the handle records: one button starts and stops a recording, the other pauses and resumes it, and holding either
          for a second ends teleop. Each step keeps the follower's measured joints, what the bridge commanded and the leader, with the camera
          frame of that moment. Stopping saves it to Runs, where it replays and re-runs like a policy rollout.
        </Note>
      )}
    </Section>
  );
}
