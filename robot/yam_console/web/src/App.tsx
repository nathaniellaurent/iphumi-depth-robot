import { useEffect, useRef, useState } from "react";
import { useFollowRerun } from "./components/ArmRerun";
import { StaleServerBanner, useReloadOnNewBuild } from "./components/Activity";
import { followRecording, useRollout } from "./lib/rollout";
import { BottomPanel } from "./components/BottomPanel";
import { CameraInset } from "./components/CameraInset";
import { LiveCamera } from "./components/LiveCamera";
import { DockResizer, useDockWidth } from "./components/DockResizer";
import { useReplayKeys } from "./components/Transport";
import { StatusBar } from "./components/StatusBar";
import { PolicyLimitBanner } from "./components/PolicyLimit";
import { Tabs } from "./components/controls";
import { num } from "./lib/format";
import { useStore } from "./lib/store";
import { useThemeMode } from "./lib/theme";
import { ArmPanel } from "./panels/Arm";
import { CodePanel } from "./panels/Code";
import { DynamicsPanel } from "./panels/Dynamics";
import { FKPanel } from "./panels/FK";
import { HandheldPanel } from "./panels/Handheld";
import { IKPanel } from "./panels/IK";
import { JacobianPanel } from "./panels/Jacobian";
import { PolicyPanel } from "./panels/Policy";
import { DemonstrationsPanel } from "./panels/Demonstrations";
import { TeleopPanel } from "./panels/Teleop";
import { BridgePanel } from "./panels/Bridge";
import { Viewport } from "./scene/Viewport";

const INSPECT = ["FK", "IK", "Jacobian", "Dynamics", "Handheld", "Code"] as const;
type InspectTab = (typeof INSPECT)[number];
const LEFT = ["Arm", "Teleop", "Policy", "Demonstrations", "Bridge"] as const;
type LeftTab = (typeof LEFT)[number];

/** The caption under the 3D figure: what is shown and where the grasp point is, live. */
function Caption({ replaying }: { replaying: boolean }) {
  const meta = useStore((s) => s.view.meta);
  const fk = useStore((s) => s.view.fk);
  const runArm = useRollout((s) => s.rollout?.end_effector);
  const label = meta?.end_effectors.find((e) => e.key === meta.end_effector)?.label ?? "";
  // A run recorded on another end effector: its paths are drawn, its arm can't be (different meshes).
  const otherArm = replaying && runArm && meta && runArm !== meta.end_effector ? (meta.end_effectors.find((e) => e.key === runArm)?.label ?? runArm) : null;
  return (
    <div className="flex h-10 shrink-0 items-center justify-between gap-4 px-1 text-[12.5px] text-ink-3">
      <span className="truncate">
        <span className="font-medium text-ink">YAM</span> with {label.charAt(0).toLowerCase() + label.slice(1)}. Solid: the model.
        {otherArm && <> This run was recorded with {otherArm.charAt(0).toLowerCase() + otherArm.slice(1)}: its arm is drawn only on that end effector.</>}
      </span>
      {fk && (
        <span className="shrink-0">
          grasp point{" "}
          <span className="num text-ink">
            {fk.position_mm.map((v) => num(v, 0)).join("  ")}
          </span>{" "}
          mm
        </span>
      )}
    </div>
  );
}

export function App() {
  const [theme, setTheme] = useThemeMode();
  const [inspect, setInspect] = useState<InspectTab>("FK");
  const [left, setLeft] = useState<LeftTab>("Arm");
  const replaying = left === "Policy" || left === "Demonstrations"; // the figure and the strips play the loaded rollout
  useReplayKeys(replaying); // Space plays / pauses, ← → step, in either tab
  useFollowRerun(); // while the arm re-runs a rollout, the replay's playhead follows it
  useReloadOnNewBuild(); // a page served from an older build reloads itself (server --reload rebuilds it)
  // While a demonstration is recorded it is the loaded run (it grows in the timeline); once saved, the saved one is.
  const recStatus = useStore((s) => s.view.recording?.status);
  const recSaved = useStore((s) => s.view.recording?.last_saved);
  useEffect(() => followRecording(recStatus, recSaved), [recStatus, recSaved]);
  // Docks are dragged wider or narrower by their inner edge; null keeps the default, which follows the window.
  const [leftW, setLeftW] = useDockWidth("left");
  const [rightW, setRightW] = useDockWidth("right");
  const leftRef = useRef<HTMLElement>(null);
  const rightRef = useRef<HTMLElement>(null);
  const cols = `${leftW ? `${leftW}px` : "clamp(260px,21vw,320px)"} minmax(0,1fr) ${rightW ? `${rightW}px` : "clamp(340px,26vw,396px)"}`;
  return (
    <div className="flex min-h-full flex-col bg-bg lg:h-full">
      <StatusBar theme={theme} onTheme={setTheme} />
      <StaleServerBanner />
      <PolicyLimitBanner />
      <div className="flex flex-1 flex-col lg:grid lg:min-h-0 lg:[grid-template-columns:var(--cols)]" style={{ ["--cols" as string]: cols }}>
        <aside ref={leftRef} className="relative order-3 flex min-h-0 flex-col border-t border-line lg:order-none lg:border-t-0 lg:border-r">
          <DockResizer side="left" dock={leftRef} other={rightRef} min={260} max={640} onChange={setLeftW} />
          <Tabs tabs={[...LEFT]} value={left} onChange={setLeft} />
          <div className="min-h-0 flex-1 lg:overflow-y-auto">
            {{ Arm: <ArmPanel />, Teleop: <TeleopPanel />, Policy: <PolicyPanel />, Demonstrations: <DemonstrationsPanel />, Bridge: <BridgePanel /> }[left]}
          </div>
        </aside>
        <main className="order-1 flex h-[60vh] min-w-0 flex-col px-5 pt-5 lg:order-none lg:h-auto">
          <figure className="relative m-0 min-h-0 flex-1 overflow-hidden rounded-[var(--radius-figure)] bg-figure">
            <Viewport policy={replaying} teleop={left === "Teleop"} />
            {replaying ? <CameraInset /> : <LiveCamera />}
          </figure>
          <Caption replaying={replaying} />
        </main>
        <aside ref={rightRef} className="relative order-2 flex min-h-0 flex-col border-t border-line lg:order-none lg:border-t-0 lg:border-l">
          <DockResizer side="right" dock={rightRef} other={leftRef} min={340} max={760} onChange={setRightW} />
          <Tabs tabs={[...INSPECT]} value={inspect} onChange={setInspect} />
          <div className="min-h-0 flex-1 lg:overflow-y-auto">
            {
              { FK: <FKPanel />, IK: <IKPanel />, Jacobian: <JacobianPanel />, Dynamics: <DynamicsPanel />, Handheld: <HandheldPanel />, Code: <CodePanel /> }[inspect]
            }
          </div>
        </aside>
      </div>
      {/* The panel spans the whole window, under both docks and the figure, like VS Code's. */}
      <div className="flex shrink-0 flex-col px-6">
        <BottomPanel replaying={replaying} />
      </div>
    </div>
  );
}
