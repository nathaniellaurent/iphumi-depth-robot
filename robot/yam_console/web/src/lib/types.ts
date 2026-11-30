// The view the server sends (yam_console/session.py, views.py). Keep in step with those files.
import type { GravcalIntent, GravcalView, StartPlan } from "./gravcal";

export type Pose = [number, number, number, number, number, number, number]; // x y z qw qx qy qz
export type Mat = number[][];

export interface Meta {
  n: number;
  joints: { label: string; lower: number; upper: number }[];
  site: string;
  end_effector: string;
  end_effectors: { key: string; label: string }[];
}

export type HandheldMode = "hidden" | "overlay" | "beside";

export interface Settings {
  end_effector: string;
  explain: boolean;
  link: string;
  show_frames: boolean;
  show_axes: boolean;
  phone_on: boolean;
  gain: number;
  live_solve: boolean;
  show_path: boolean;
  show_goal: boolean;
  show_jac: boolean;
  payload_kg: number;
  handheld: HandheldMode;
  handheld_opacity: number;
  code: string;
  bridge: string;
  speed: number;
  send_gripper: boolean;
  record_button?: number; // the handle button (0 top/SYNC, 1 RECORD) that starts and stops a recording
}

export interface PoseState {
  deg: number[];
  opening: number;
}

export interface FKView {
  grasp_note: string;
  position_mm: number[];
  rpy_deg: number[];
  T: Mat;
  mujoco_gap_m: number;
  links: string[];
  selected: string;
  chain: { name: string; joint: number | null; angle_deg: number | null; position_mm: number[] }[];
  link: null | {
    name: string;
    joint: number | null;
    axis: number[] | null;
    angle_deg: number;
    T_fixed: Mat;
    T_joint: Mat | null;
    T_local: Mat | null;
    T_world: Mat;
  };
}

/** What a part of the arm is made of (meshes.finish): drawn in the real arm's colourway. */
export type Finish = "anodized" | "printed" | "tpu" | "phone";

export interface SceneView {
  variant: string;
  mesh_rev: string;
  geoms: { g: number; finish: Finish; shell: boolean; phone: boolean }[];
  solid: Pose[];
  ghost: Pose[] | null;
  leader?: (Pose | null)[] | null; // the leader arm (teleop): its links' poses, null for the end effector's parts
  leader_flange?: Pose | null; // the leader's flange (where its teaching handle mounts), for a J6 triad
  grasp: Pose;
  link_frames: Pose[];
  joint_axes: { from: number[]; to: number[] }[];
  goal: Pose;
  ik_path: number[][];
  jac_arrows: { from: number[]; to: number[] }[];
  handheld: null | { urdf: string; mesh_rev: string; parts: Pose[]; opacity: number };
}

export interface IKView {
  converged: boolean;
  iterations: number;
  solve_ms: number;
  gain: number;
  max_iters: number;
  final_pos_err_mm: number;
  final_rot_err_deg: number;
  stale: "goal" | "arm" | null;
  goal_position_mm: number[];
  goal_rpy_deg: number[];
  idx: number;
  playing: boolean;
  plot: { pos_err_mm: number[]; rot_err_deg: number[] };
  step: {
    error_mm: number[];
    error_deg: number[];
    pos_err_mm: number;
    rot_err_deg: number;
    J: Mat;
    mu: number;
    dq_deg: number[] | null;
    dq_free_deg: number[] | null;
    limits_active: boolean;
    at_limit: string[];
  };
}

export interface JacView {
  J: Mat;
  singular_values: number[];
  condition: number;
  manipulability: number;
  weakest_v: number[];
  weakest_w: number[];
}

export interface DynView {
  tau_total: number[];
  tau_payload: number[] | null;
  payload_kg: number;
  full_scale: number;
  M: Mat;
  link_masses: { name: string; kg: number }[];
  total_kg: number;
  added_parts: { name: string; g: number; source: string }[];
}

export type HandheldView =
  | { available: false }
  | {
      available: true;
      urdf: string;
      rows: { label: string; unit: string; hand: number[]; arm: number[]; off: number | null; tolerance?: number; off_unit?: string }[];
      tip_short_mm: number | null;
      tip_is_short: boolean;
    };

export interface CodeView {
  functions: string[];
  source: string;
  live: string;
}

export interface ArmView {
  connected: boolean;
  sim: boolean | null;
  channel: string | null;
  armed: boolean;
  moving: boolean;
  robot_ok: boolean;
  foreign_plan: boolean;
  step: number;
  rtt_ms: number;
  error: string;
  host: string;
  message: { text: string; level: "dim" | "ok" | "warn" | "fault" } | null;
  joints: { label: string; gripper: boolean; aim: number; arm: number | null; error: number | null; error_big: boolean; move: number | null }[];
  plan: { duration_s: number; largest_deg: number; at_ghost: boolean } | null;
}

export interface ControlView {
  joints: {
    kp: number;
    kd: number;
    zeta: number;
    zeta_low: boolean;
    needs: number;
    i2rt: number;
    pred_deg: number;
    pred_big: boolean;
    track_deg: number | null;
    track_big: boolean;
  }[];
  gains_live: boolean;
  applied_live: boolean;
  i2rt_model: string | null;
}

export interface BridgeCtlStatus {
  port: number;
  problems: string[];
  adapters: { serial: string; role: string; bus: number; address: number; name: string }[] | null;
  bridge: {
    running: boolean;
    pid?: number;
    args?: string;
    listening?: boolean;
    sim?: boolean;
    leader?: boolean;
    ours?: boolean;
    armed?: boolean;
    robot_ok?: boolean | null;
    fault?: string;
    log?: string;
    health?: { line?: string; can?: string; missed?: string; loop_hz?: number; cpu?: number };
  };
}

export interface BridgeCtlView {
  port: number;
  status: BridgeCtlStatus | null;
  checked_s: number | null;
  busy: string;
  output: string;
  confirm: { label: string; s: number; text: string } | null;
  start: null | {
    label: string;
    outcome: "ok" | "fail" | null;
    msg: string;
    cmd: string;
    detail: string;
    elapsed_s: number;
    steps: { name: string; state: "done" | "current" | "failed" | "todo"; s: number | null }[];
  };
  preview_cmd: string;
  actions: string[];
  calibration?: StartPlan;
}

export interface View {
  meta?: Meta;
  settings?: Settings;
  pose?: PoseState;
  fk?: FKView;
  ik?: IKView;
  jac?: JacView;
  dyn?: DynView;
  handheld?: HandheldView;
  code?: CodeView;
  scene?: SceneView;
  arm?: ArmView;
  control?: ControlView;
  bridgectl?: BridgeCtlView | null;
  rerun?: RerunView;
  camera?: CameraView;
  teleop?: TeleopView;
  server?: { started: number; stale: boolean; changed: string[]; reload?: boolean; web_build?: number };
  activity?: { seq: number; entries: ActivityEntry[] };
  policy?: { limit: PolicyLimit | null; limit_count: number };
  recording?: RecordingView;
  gravcal?: GravcalView;
}

/** Recording a demonstration (yam_console/demo_recorder.py). */
export interface RecordingView {
  status: "idle" | "recording" | "paused" | "saving";
  id: string | null;
  steps: number;
  duration_s: number;
  frames: number;
  segments: number;
  last_saved: string | null;
  message: string;
}

/** One line of the console's event log (yam_console/eventlog.py): a command it ran, a result, a state change. */
/**
 * What stopped a running policy's chunk short, reported by the policy runner with the chunk
 * (bridge/telemetry_client.py). "table": some part of the arm or gripper would have come too close to the table.
 */
export interface PolicyLimit {
  kind: "table" | "reach" | "ik";
  row: number;
  text: string;
  held_mm?: number;
  source?: string;
  chunk?: number;
}

export interface ActivityEntry {
  seq: number;
  t: string; // ISO time, UTC
  source: string; // bridge, arm, camera, console, ...
  level: "info" | "warn" | "error";
  text: string;
}

/** The leader arm and teleop (bridge/leader.py, Session._teleop). Joint values: degrees, gripper %. */
export interface TeleopView {
  available: boolean; // the bridge has a leader arm
  sim: boolean; // ... a simulated one, posed by this console's sliders and IK goal
  channel: string | null;
  error: string;
  connected: boolean;
  armed: boolean;
  teleop: boolean; // the follower is under the leader
  engaging: boolean; // ... still ramping to it
  reason: string; // why teleop last stopped
  age_ms: number | null; // age of the newest leader reading
  buttons: number[];
  joints: { label: string; gripper: boolean; leader: number; follower: number; gap: number }[];
}

/** Cameras pushing frames to the console's telemetry hub (bridge/camera_stream.py, or a policy runner). */
export interface CameraView {
  listening: boolean;
  port: number;
  error: string;
  cameras: { name: string; fps: number; age_ms: number; width: number; height: number; obs_step: number; seq: number }[];
  /** The feed this console started in Terminal.app (yam_console/camera_launcher.py). */
  launcher?: { running: boolean; source: string | null; message: string; output: string[] };
}

/** Re-running a recorded rollout on the arm (yam_console/rerun.py, Rerun.view). Progress p is in actions. */
export interface RerunView {
  run: string | null;
  scope: "run" | "chunk" | null;
  chunk: number | null;
  n: number; // actions on the path
  step0: number; // rollout step of the path's first action
  hz: number;
  status: "idle" | "to_start" | "ready" | "playing" | "stopping" | "stopped" | "returning" | "stepping" | "done";
  p: number | null; // where the arm is along the path; null until it is on it
  speed: "half" | "full" | "fit";
  fit_speed: number | null; // actions per step "fit" plays this path at: the fastest the bridge's limit allows (1: as recorded)
  on_pause: "stop" | "return";
  pause_p: number | null; // where Pause was pressed
  stops_at: number | null; // where a pause pressed now would stop
  start_off_deg: number | null; // largest joint difference between the arm and the path's start
  message: string;
  level: "dim" | "ok" | "warn" | "fault";
}

export type Intent =
  | { type: "set_joint"; i: number; deg: number }
  | { type: "set_q"; deg: number[] }
  | { type: "set_opening"; pct: number }
  | { type: "pose"; name: "home" | "random" }
  | { type: "set_end_effector"; key: string }
  | { type: "solve"; random_start?: boolean }
  | { type: "goal_to_gripper" }
  | { type: "set_goal"; pose: number[] }
  | { type: "play"; action: "restart" | "back" | "next" | "play" | "pause" }
  | { type: "set_iteration"; i: number }
  | { type: "connect"; addr?: string }
  | { type: "disconnect" }
  | { type: "arm" }
  | { type: "stop" }
  | { type: "hold" }
  | { type: "sync" }
  | { type: "send" }
  | { type: "bridgectl"; label: string }
  | { type: "teleop"; on: boolean }
  | { type: "record"; action: "start" | "pause" | "resume" | "stop" | "discard" }
  | { type: "sim_button"; i: number }
  | { type: "camera"; action: "start" | "stop"; source?: "iphone" | "synthetic" }
  | {
      type: "rerun";
      action: "load" | "to_start" | "play" | "pause" | "return" | "step" | "speed" | "on_pause";
      run: string;
      scope: "run" | "chunk";
      chunk?: number | null;
      delta?: number;
      value?: string;
    }
  | { type: "set"; key: keyof Settings; value: boolean | string | number }
  | GravcalIntent;
