/** The Arm tab's gravity calibration (yam_console/gravity_calibration.py) and what the next bridge start uses. */

/** One pass of the loop: the numbers the terminal script prints after it (joints 2, 3, 4). */
export interface GravcalPass {
  pass: number;
  rounds: number;
  phone_kg: number | null; // in the bridge's model during this pass; null without a phone mass (the sim)
  poses?: string[];
  shortfall?: number[][]; // [pose][j2 j3 j4], N·m
  friction?: number[][];
  sag_rad?: number[]; // [j2 j3 j4]
  tolerance_rad?: number;
  explained?: number;
  fit_kg?: number;
  next_kg?: number | null; // the phone mass it sets next
}

/** A saved calibration (calibration/phone-mass-*.json). */
export interface GravcalRecord {
  file: string;
  label: string;
  date: string;
  verdict: string;
  kind: "calibrate" | "measure";
  end_effector: string;
  phone_on: boolean | null;
  phone_kg: number | null;
  gravity_factor: number[];
  table_z: number;
  sag_rad: number[];
  tolerance_rad: number;
  friction_nm: number[];
  suggested_gravity_factor: number[] | null;
}

/** What Start bridge passes to the bridge (bridge/gravity_calibrations.py start_plan). */
export interface StartPlan {
  args: string[];
  file: string | null;
  label: string | null;
  date: string | null;
  phone_kg: number | null;
  gravity_factor: number[] | null;
  factor_from: string | null;
  problem: string;
}

export interface GravcalView {
  connected: boolean;
  sim: boolean | null;
  armed: boolean;
  payload: { phone_on: boolean; phone_kg: number; phone_nominal_kg: number; object_kg: number } | null;
  factors: number[] | null;
  wrist_default: boolean;
  last: { label: string; date: string; verdict: string } | null;
  table_z: number | null;
  label: string;
  blocker: string;
  measure_blocker: string;
  busy: boolean;
  job: {
    kind: "" | "calibrate" | "measure" | "apply";
    status: "idle" | "running" | "done" | "stopped" | "failed";
    message: string;
    level: "dim" | "ok" | "warn" | "fault";
    log: string[];
    passes: GravcalPass[];
    pose: { pass: number; pose: string; side: "rising" | "falling" } | null;
    result: (Omit<GravcalRecord, "file" | "date"> & { file?: string; shortfall_nm: number[]; passes: number }) | null;
    elapsed_s: number | null;
    rounds: number;
    tolerance_rad: number;
    speed: number; // rad/s, peak joint speed of its moves
  };
  saved: (GravcalRecord & { current: boolean; factors_differ: boolean })[];
  next_start: StartPlan;
}

export type GravcalIntent =
  | { type: "gravcal"; action: "calibrate" | "measure" | "stop" }
  | { type: "gravcal"; action: "apply" | "start_factors"; file: string }
  | { type: "gravcal"; action: "current"; file: string | null }
  | { type: "gravcal"; action: "set"; key: "table_z" | "label"; value: string | number | null };
