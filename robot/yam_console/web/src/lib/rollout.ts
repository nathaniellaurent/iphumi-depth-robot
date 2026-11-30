/**
 * A policy rollout and the playhead that walks it. For now the only source is the mock (``?mock=policy``):
 * runs/mock_rollout.json, written by ``python -m yam_console.mock_rollout`` from a recorded handheld demo, decoded
 * on the arm with the real IK. A live run and a recorded one will fill the same shape later.
 */
import { create } from "zustand";
import type { Pose } from "./types";

export interface RolloutChunk {
  id: number;
  obs_step: number; // t: when the observation was taken and the inference started
  /** A policy run (yam_console/policy_run.py): the step row 0 of q is the target for. Missing: obs_step. */
  start_step?: number;
  d: number; // actions before this one were played by the chunk before (a policy run: the bridge's reply, "delay")
  land_step: number; // the bridge starts playing this chunk here, from action d: row0 + d
  infer_ms: number;
  q: number[][]; // [H][n+1] joint targets (rad), then gripper opening 0..1
  grip: Pose[]; // [H] where the chunk asks the grip frame to be, world frame (after inpainting)
  grip_raw: number[][]; // [H][3] the same before RTC inpainting
  achieved: number[][]; // [H][3] where IK's joints put the grip frame
  weights: number[] | null; // [H] RTC guidance weight W(i) used for inpainting; null: the policy does not expose it
  /** A policy run: what the policy was given for real-time chunking (the weights themselves stay inside it). */
  rtc?: { inference_delay: number; execution_horizon: number; guided: boolean };
  /** A policy run: the policy's output before smoothing, relative to the observation, and its widths. */
  raw?: { pose: number[][]; widths: number[] };
  frame?: number | null; // a policy run: its observation's camera frame, runs/frames/<id>/NNNNN.jpg
  ik_ok: boolean[];
  ghosts: Pose[][]; // [H][geoms] the arm at each action, one pose per mesh geom (the ghost arms)
  /** An episode rollout (yam_console/episodes.py): the limit that stopped this chunk at action ``row``, if one did. */
  limit?: { kind: "table" | "reach" | "ik"; row: number; step: number; text: string } | null;
}

/** One row of runs/rollouts/index.json: what the Demonstrations and Policy tabs list without loading the run itself. */
export interface RolloutSummary {
  id: string;
  created: string; // ISO time the rollout was made (a UMI demonstration: when the phone recorded it)
  /**
   * "demo": recorded with teleop; "umi": a handheld recording imported (yam_console/demos.py); else a policy run.
   * "episode": a dataset episode rolled out from the arm's pose (yam_console/episodes.py), listed with the policy runs.
   */
  kind: "mock" | "live" | "demo" | "umi" | "episode"; // "live": a policy run on the arm (bridge/iphumi_rollout.py)
  running?: boolean; // a policy run still going: its file is rewritten as it runs
  updated?: number; // a policy run: when its file was last written, Unix seconds
  title?: string; // given in the Demonstrations tab; blank or missing: the default name
  reachable?: number; // umi: share of the demonstration the arm can follow from where it was set down, 0..1
  error_correction?: boolean; // umi: recorded as a correction (the IphUMI app's flag)
  segments?: number; // demonstrations: stretches between pauses
  frames?: number; // demonstrations: camera frames saved
  demo: string; // the demonstration it replays (mock) or was trained on
  end_effector: string;
  note: string;
  phase: number;
  latency_s: string;
  hz: number;
  H: number;
  s: number;
  steps: number;
  duration_s: number;
  chunks: number;
  infer_ms_median: number;
  infer_ms_max: number;
  d_max: number;
  late_chunks: number; // chunks with d past H - s
  dry_steps: number; // steps the bridge had no action to play
  ik_failed: number; // actions IK could not reach, over all chunks
  tracking_mm_median: number | null;
  tracking_mm_max: number | null;
  // An episode rollout only:
  episode?: number; // its number in the dataset
  limits?: { table: number; reach: number; ik: number }; // chunks each limit stopped
  followed?: number; // share of the demonstration's steps the arm followed, 0..1
  peak_rad_s?: number; // the fastest joint along it, at the recorded speed
  fit_speed?: number; // the re-run rate that keeps it under the bridge's limit (1: as recorded)
}

export interface Rollout {
  summary?: RolloutSummary;
  source: string;
  end_effector: string;
  hz: number; // the bridge's action rate f, fixed by what the policy was trained at
  H: number;
  s: number;
  steps: number;
  geoms: number;
  chunks: RolloutChunk[];
  measured: number[][]; // [steps][n+1] the arm's joints at each step
  solid: Pose[][]; // [steps][geoms] the arm at each step
  grip_measured: number[][]; // [steps][3]
  /** The camera frame the policy had at each step: the newest one a camera at ``fps`` had captured by then. */
  camera?: {
    name: string;
    demo: string;
    fps: number | null;
    frame: number[];
    /** Recorded at full resolution by the camera stream: runs/frames/<demo>/full.mp4, [width, height]. */
    video?: string;
    size?: [number, number] | null;
  } | null;
  /** A recorded demonstration (no action chunks): what the bridge commanded and where, per step. */
  kind?: "demo";
  commanded?: number[][];
  grip_commanded?: number[][];
  leader?: (number[] | null)[];
  bridge_step?: number[];
  /** Stretches of the run, each with where it came from: "demo" now; a DAgger correction will be one of its own. */
  segments?: { kind: string; start: number; end: number; bridge_start?: number }[];
  recording?: boolean; // the demonstration being recorded right now (not saved yet)
  /** A demonstration's grip frame at every step, [x y z qw qx qy qz] (FK of the measured joints). */
  grip_pose?: number[][] | null;
  /** An imported UMI demonstration (yam_console/demos.py): the handheld's recording, set down in the arm's workspace. */
  umi?: {
    folder: string;
    imported_from: string;
    poses: number;
    pose_hz: number | null;
    session: string;
    side: string;
    device: string;
    gripper: string;
    depth: boolean;
    ultrawide: boolean;
    reachable_steps: number;
  };
}

/** One action cut from a demonstration at a chosen rate: where the grip frame was at that moment. */
export interface ActionSample {
  at: number; // fractional bridge step
  p: [number, number, number];
  q: [number, number, number, number] | null; // w x y z, when the run has grip poses
}

function slerp(a: number[], b: number[], t: number): [number, number, number, number] {
  let [bw, bx, by, bz] = b;
  let dot = a[0] * bw + a[1] * bx + a[2] * by + a[3] * bz;
  if (dot < 0) [bw, bx, by, bz, dot] = [-bw, -bx, -by, -bz, -dot]; // the short way round
  if (dot > 0.9995) {
    const q = [a[0] + t * (bw - a[0]), a[1] + t * (bx - a[1]), a[2] + t * (by - a[2]), a[3] + t * (bz - a[3])];
    const n = Math.hypot(...q);
    return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
  }
  const th = Math.acos(dot);
  const sa = Math.sin((1 - t) * th) / Math.sin(th);
  const sb = Math.sin(t * th) / Math.sin(th);
  return [sa * a[0] + sb * bw, sa * a[1] + sb * bx, sa * a[2] + sb * by, sa * a[3] + sb * bz];
}

/**
 * The actions a demonstration gives at ``hz`` (at most the rate it was recorded at): the grip frame every 1/hz s,
 * interpolated between recorded steps (positions straight, rotations along the shortest arc). Each segment starts
 * its own clock, so a pause never makes an action out of the jump across it.
 */
export function actionSamples(r: Rollout, hz: number): ActionSample[] {
  const per = r.hz / Math.max(0.1, Math.min(hz, r.hz)); // bridge steps per action
  const poses = r.grip_pose ?? null;
  const segs = r.segments?.length ? r.segments : [{ start: 0, end: r.steps }];
  const out: ActionSample[] = [];
  for (const sg of segs) {
    const last = Math.min(sg.end, r.steps) - 1;
    for (let at = sg.start; at <= last + 1e-9; at += per) {
      const i = Math.floor(at);
      const j = Math.min(i + 1, last);
      const f = at - i;
      const a = poses ? poses[i] : r.grip_measured[i];
      const b = poses ? poses[j] : r.grip_measured[j];
      if (!a || !b) continue;
      out.push({
        at,
        p: [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])],
        q: poses ? slerp(a.slice(3, 7), b.slice(3, 7), f) : null,
      });
    }
  }
  return out;
}

/** A run with action chunks (a policy rollout), as opposed to a demonstration. */
export const hasChunks = (r: Rollout) => r.chunks.length > 0;

/** The step row 0 of a chunk's actions is the target for: row i belongs to row0 + i. */
export const row0 = (c: RolloutChunk) => c.start_step ?? c.obs_step;

/** URL of the camera frame at a step of the rollout, and whether it is the same frame as the step before. */
export function frameAt(r: Rollout, step: number): { src: string; index: number; repeat: boolean } | null {
  const cam = r.camera;
  if (!cam) return null;
  const index = cam.frame[Math.min(step, cam.frame.length - 1)];
  const repeat = step > 0 && cam.frame[step - 1] === index;
  return { src: `/mock/frames/${encodeURIComponent(cam.demo)}/${String(index).padStart(5, "0")}.jpg`, index, repeat };
}

interface RolloutState {
  index: RolloutSummary[] | null; // every rollout on disk, newest first
  current: string | null; // id of the rollout loaded (or loading)
  rollout: Rollout | null;
  error: string;
  step: number; // the playhead: a bridge step
  playing: boolean;
  actionHz: number | null; // show a demonstration cut into actions at this rate (null: off)
  set: (p: Partial<Omit<RolloutState, "set">>) => void;
}

export const useRollout = create<RolloutState>((set) => ({
  index: null,
  current: null,
  rollout: null,
  error: "",
  step: 0,
  playing: true,
  actionHz: null,
  set: (p) => set(p),
}));

/** Load one rollout by id and play it from the start. */
export function loadRollout(id: string): void {
  if (useRollout.getState().current === id && useRollout.getState().rollout) return;
  useRollout.setState({ current: id, error: "" });
  fetch(`/mock/rollouts/${encodeURIComponent(id)}.json`)
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${r.status}`))))
    .then((rollout: Rollout) => {
      if (useRollout.getState().current !== id) return; // another run was picked meanwhile
      // A policy run still going: show where it is now, paused (followPolicyRuns keeps it there as it grows).
      if (isLive(rollout.summary)) useRollout.setState({ rollout, step: Math.max(0, rollout.steps - 1), playing: false });
      else useRollout.setState({ rollout, step: 0, playing: true });
      const url = new URL(location.href);
      url.searchParams.set("run", id);
      history.replaceState(null, "", url);
    })
    .catch((e) => useRollout.setState({ error: `Could not load rollout ${id} (${e.message}).` }));
}

/**
 * At start-up, always: read the rollout index (runs/rollouts/index.json), load ``?run=<id>`` or the newest, and run the playback clock. The
 * clock advances one bridge step per 1/f of the loaded rollout, so a run made at another rate plays at its own.
 */
export function startMockRollout(): void {
  const params = new URLSearchParams(location.search);
  fetch("/mock/rollouts/index.json")
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${r.status}`))))
    .then((index: RolloutSummary[]) => {
      useRollout.setState({ index });
      const want = params.get("run");
      const id = index.find((x) => x.id === want)?.id ?? index[0]?.id;
      if (id) loadRollout(id);
      else useRollout.setState({ error: "No rollouts yet. Make one with: python -m yam_console.mock_rollout <demo folder>" });
      followPolicyRuns();
    })
    .catch((e) =>
      useRollout.setState({ index: [], error: `No rollout index (${e.message}). Make one with: python -m yam_console.mock_rollout <demo folder>` }),
    );
  let last = performance.now();
  let owed = 0;
  setInterval(() => {
    const now = performance.now();
    const st = useRollout.getState();
    const r = st.rollout;
    if (!r || !st.playing) {
      last = now;
      owed = 0;
      return;
    }
    owed += (now - last) / 1000;
    last = now;
    const advance = Math.floor(owed * r.hz);
    if (advance > 0) {
      owed -= advance / r.hz;
      useRollout.setState({ step: (st.step + advance) % r.steps });
    }
  }, 10);
}

/** What each action of a chunk is, at one moment of the rollout. */
export type ActionKind = "frozen" | "execute" | "stale";

export interface ChunkAt {
  chunk: RolloutChunk;
  index: number; // in rollout.chunks
  executing: number | null; // the action the bridge plays at this step, if this chunk has landed
  execEnd: number; // first action that will not run: where the next chunk takes over (or H)
  kind: (i: number) => ActionKind;
}

/**
 * The chunk in charge at ``step``: the newest one that has landed (before the first lands, the first one, not yet
 * playing). Its actions are frozen before d (the previous chunk played those steps while this one was inferred),
 * executed from d until the next chunk lands, and stale after that: planned, never played.
 */
export function chunkAt(r: Rollout, step: number): ChunkAt {
  let index = 0;
  r.chunks.forEach((c, k) => {
    if (c.land_step <= step) index = k;
  });
  return chunkByIndex(r, index, step);
}

/** Chunk ``index`` of the rollout, classified as at ``step`` (see chunkAt). */
export function chunkByIndex(r: Rollout, index: number, step: number): ChunkAt {
  const chunk = r.chunks[index];
  const next = r.chunks[index + 1];
  // Replaying, we know when the next chunk landed. Live, it is only expected: s + d steps after t.
  const execEnd = Math.min(r.H, next ? next.land_step - row0(chunk) : r.H);
  const i = step - row0(chunk);
  return {
    chunk,
    index,
    executing: step >= chunk.land_step && i < execEnd ? i : null,
    execEnd,
    kind: (a) => (a < chunk.d ? "frozen" : a < execEnd ? "execute" : "stale"),
  };
}

/**
 * How an action is drawn, the same in the panel's strip, the RTC strip and the 3D dots: the execution horizon in
 * the plan colour (dimmed once played), frozen and stale actions in faint ink, an IK failure as a fault.
 */
export function actionLook(kind: ActionKind, played: boolean, ok: boolean): { fill: string; opacity: number } {
  if (!ok) return { fill: "var(--fault)", opacity: 1 };
  if (kind === "execute") return { fill: "var(--plan)", opacity: played ? 0.35 : 1 };
  return { fill: "var(--ink-3)", opacity: kind === "frozen" ? 0.45 : 0.22 };
}

/** The rollout's arm at the playhead: a ghost like the console's commanded pose, over the solid (real) arm. */
export const REPLAY_GHOST_OPACITY = 0.2;
export const GHOSTS = 1;
export const GHOST_EVERY = 8; // the ghost stands this many actions ahead of the arm: 0.4 s at 20 Hz
/** Opacity per ghost, nearest first: 2.5%, barely there. Add entries (fainter each) to show more ghosts. */
export const GHOST_OPACITY = [0.025];

/** The actions the ghost arms stand at, nearest first: starting one spacing ahead of the executing action. */
export function ghostActions(executing: number | null, d: number, H: number): number[] {
  const first = (executing ?? d) + GHOST_EVERY;
  return Array.from({ length: GHOSTS }, (_, j) => first + j * GHOST_EVERY).filter((a) => a < H);
}

/**
 * Per bridge step: how far the gripper was from where the playing chunk wanted it, in mm. The target is FK of that
 * action's joints (what IK achieved), the arm is FK of the measured joints. Null before the first chunk lands.
 */
const trackingCache = new WeakMap<Rollout, (number | null)[]>();
export function trackingError(r: Rollout): (number | null)[] {
  let out = trackingCache.get(r);
  if (out) return out;
  if (!hasChunks(r)) {
    // A demonstration: the bridge's commanded target against where the gripper went.
    const g = r.grip_commanded ?? [];
    out = Array.from({ length: r.steps }, (_, t) =>
      g[t] ? 1000 * Math.hypot(g[t][0] - r.grip_measured[t][0], g[t][1] - r.grip_measured[t][1], g[t][2] - r.grip_measured[t][2]) : null,
    );
    trackingCache.set(r, out);
    return out;
  }
  out = Array.from({ length: r.steps }, (_, t) => {
    const at = chunkAt(r, t);
    if (at.executing === null) return null;
    const a = at.chunk.achieved[at.executing];
    const m = r.grip_measured[t];
    return 1000 * Math.hypot(a[0] - m[0], a[1] - m[1], a[2] - m[2]);
  });
  trackingCache.set(r, out);
  return out;
}

/**
 * While a demonstration is being recorded, keep it loaded as the current run (fetched once a second), with the
 * playhead on the newest step unless you have scrubbed back. When it is saved, load the saved run in its place.
 */
let liveTimer: ReturnType<typeof setInterval> | null = null;
export function followRecording(status: string | undefined, lastSaved: string | null | undefined): void {
  const active = status === "recording" || status === "paused";
  if (active && !liveTimer) {
    const pull = () =>
      fetch("/api/recording/live.json", { cache: "no-store" })
        .then((r) => (r.ok ? r.json() : null))
        .then((live: Rollout | null) => {
          if (!live) return;
          const st = useRollout.getState();
          const atEnd = st.current !== "live" || !st.rollout || st.step >= st.rollout.steps - 3;
          useRollout.setState({
            rollout: live,
            current: "live",
            playing: false,
            step: atEnd ? Math.max(0, live.steps - 1) : Math.min(st.step, Math.max(0, live.steps - 1)),
          });
        })
        .catch(() => undefined);
    pull();
    liveTimer = setInterval(pull, 1000);
  } else if (!active && liveTimer) {
    clearInterval(liveTimer);
    liveTimer = null;
    if (lastSaved) {
      fetch("/mock/rollouts/index.json", { cache: "no-store" })
        .then((r) => (r.ok ? r.json() : []))
        .then((index: RolloutSummary[]) => {
          useRollout.setState({ index, current: null });
          loadRollout(lastSaved);
        })
        .catch(() => loadRollout(lastSaved));
    }
  }
}

/**
 * A policy run on the arm (bridge/iphumi_rollout.py) writes its rollout file as it goes, with summary.running true.
 * Every 1.5 s the rollout index is read again: a new running run is loaded as it appears, and the run loaded is
 * fetched again while it is running, with the playhead on its newest step unless you have stepped back. Once it has
 * ended it is an ordinary saved rollout.
 */
let followTimer: ReturnType<typeof setInterval> | null = null;
/** Running and written in the last 30 s: a run that was killed outright never says it ended. */
export const isLive = (x?: RolloutSummary) => !!x?.running && Date.now() / 1000 - (x.updated ?? 0) < 30;
const seenRunning = new Set<string>();
export function followPolicyRuns(): void {
  if (followTimer) return;
  const pull = () => {
    fetch("/mock/rollouts/index.json", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((index: RolloutSummary[] | null) => {
        if (!index) return;
        useRollout.setState({ index });
        const st = useRollout.getState();
        const live = isLive;
        const fresh = index.find((x) => live(x) && !seenRunning.has(x.id));
        if (fresh) seenRunning.add(fresh.id);
        const follow = fresh?.id ?? (live(index.find((x) => x.id === st.current)) || live(st.rollout?.summary) ? st.current : null);
        if (!follow) return;
        fetch(`/mock/rollouts/${encodeURIComponent(follow)}.json`, { cache: "no-store" })
          .then((r) => (r.ok ? r.json() : null))
          .then((live: Rollout | null) => {
            if (!live) return;
            const now = useRollout.getState();
            if (!fresh && now.current !== follow) return; // another run was picked meanwhile
            const last = Math.max(0, live.steps - 1);
            const atEnd = now.current !== follow || !now.rollout || now.step >= now.rollout.steps - 3;
            useRollout.setState({ rollout: live, current: follow, playing: false, step: atEnd ? last : Math.min(now.step, last) });
            if (fresh) {
              const url = new URL(location.href);
              url.searchParams.set("run", follow);
              history.replaceState(null, "", url);
            }
          })
          .catch(() => undefined);
      })
      .catch(() => undefined);
  };
  followTimer = setInterval(pull, 1500);
}
