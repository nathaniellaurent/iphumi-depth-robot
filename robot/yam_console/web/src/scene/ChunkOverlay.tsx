import { Line, useGLTF } from "@react-three/drei";
import { useEffect, useMemo } from "react";
import * as THREE from "three";
import { actionSamples, chunkAt, ghostActions, GHOST_OPACITY, hasChunks, REPLAY_GHOST_OPACITY, useRollout, type ActionKind, type ActionSample } from "../lib/rollout";
import { cssColor, useThemeVersion } from "../lib/theme";
import type { Pose, SceneView } from "../lib/types";

function useColours() {
  const theme = useThemeVersion();
  return useMemo(
    () => ({
      ink: cssColor("var(--ink)").color,
      faint: cssColor("var(--ink-3)").color,
      plan: cssColor("var(--plan)").color,
      fault: cssColor("var(--fault)").color,
    }),
    [theme], // eslint-disable-line react-hooks/exhaustive-deps
  );
}

function place(obj: THREE.Object3D, p: Pose) {
  obj.position.set(p[0], p[1], p[2]);
  obj.quaternion.set(p[4], p[5], p[6], p[3]); // pose is w x y z; three.js takes x y z w
}

/**
 * One ghost arm: the arm's own meshes in flat ink at a very low opacity, posed at one action of the chunk.
 * It depth-tests against the real arm but writes no depth, so ghosts never hide each other or the path.
 */
function GhostArm({ scene, poses, opacity, phoneOn }: { scene: SceneView; poses: Pose[]; opacity: number; phoneOn: boolean }) {
  const gltf = useGLTF(`/api/mesh/${scene.variant}.glb?v=${scene.mesh_rev}`);
  const { ink } = useColours();
  const root = useMemo(() => gltf.scene.clone(true), [gltf]);
  const material = useMemo(() => new THREE.MeshBasicMaterial({ color: ink, transparent: true, opacity, depthWrite: false }), [ink, opacity]);
  useEffect(() => {
    root.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) (o as THREE.Mesh).material = material;
    });
    return () => material.dispose();
  }, [root, material]);
  useEffect(() => {
    scene.geoms.forEach((g, k) => {
      const p = poses[k];
      for (const name of [`geom_${g.g}`, `geom_${g.g}_shell`]) {
        const node = root.getObjectByName(name);
        if (!node) continue;
        node.visible = !!p && (phoneOn || !g.phone);
        if (p) place(node, p);
      }
    });
  }, [poses, scene.geoms, root, phoneOn]);
  return <primitive object={root} />;
}

const DOT_M = 0.0042; // dot radius, metres
const sphere = new THREE.SphereGeometry(1, 12, 8);

/**
 * The chunk's grip-frame positions in the world, one dot per action, joined by a line:
 *   frozen (before d): small and faint, the previous chunk played those steps;
 *   execution horizon (d until the next chunk lands): the plan colour, dimmed once played;
 *   stale (after that): small and faint, planned but replaced before it ran.
 * Drawn over the arm (no depth test): the path runs between the fingers, where the meshes would hide it.
 * The executing action carries the grip frame's own axes.
 *
 * RTC inpainting: where the guidance weight W(i) pulled an action towards the previous chunk's plan, the policy's
 * raw action is a small faint dot on a dashed line, joined to the inpainted dot by a thin line. Its length is how
 * far inpainting moved that action; with W = 0 (the new tail) nothing moves and nothing extra is drawn.
 */
const MOVED_M = 0.0005; // shifts under half a millimetre aren't drawn

function ChunkPath({ positions, raw, kind, ikOk, played, focus, focusPose }: {
  positions: [number, number, number][];
  raw: [number, number, number][];
  kind: (i: number) => ActionKind;
  ikOk: boolean[];
  played: number | null;
  focus: number;
  focusPose: Pose;
}) {
  const c = useColours();
  const exec = positions.map((p, i) => [p, i] as const).filter(([, i]) => kind(i) === "execute");
  const triad = useMemo(() => {
    const q = new THREE.Quaternion(focusPose[4], focusPose[5], focusPose[6], focusPose[3]);
    const o = new THREE.Vector3(focusPose[0], focusPose[1], focusPose[2]);
    return [0, 1, 2].map((a) => [o, o.clone().add(new THREE.Vector3(...[0, 1, 2].map((b) => (b === a ? 0.028 : 0)) as [number, number, number]).applyQuaternion(q))]);
  }, [focusPose]);
  const moved = raw.map((p, i) => Math.hypot(p[0] - positions[i][0], p[1] - positions[i][1], p[2] - positions[i][2]) > MOVED_M);
  const lastMoved = moved.lastIndexOf(true);
  return (
    <group>
      {lastMoved > 0 && (
        <Line points={raw.slice(0, lastMoved + 2)} color={c.faint} lineWidth={1} dashed dashSize={0.004} gapSize={0.003} transparent opacity={0.7} depthTest={false} renderOrder={4} />
      )}
      {raw.map((p, i) =>
        moved[i] ? (
          <group key={`raw-${i}`}>
            <Line points={[p, positions[i]]} color={c.faint} lineWidth={0.75} transparent opacity={0.6} depthTest={false} renderOrder={4} />
            <mesh geometry={sphere} position={p} scale={DOT_M * 0.55} renderOrder={4}>
              <meshBasicMaterial color={c.faint} transparent opacity={0.6} depthWrite={false} depthTest={false} />
            </mesh>
          </group>
        ) : null,
      )}
      <Line points={positions} color={c.faint} lineWidth={1} transparent opacity={0.6} depthTest={false} renderOrder={5} />
      {exec.length > 1 && <Line points={exec.map(([p]) => p)} color={c.plan} lineWidth={2} depthTest={false} renderOrder={6} />}
      {positions.map((p, i) => {
        const k = kind(i);
        const done = played !== null && i < played;
        const colour = !ikOk[i] ? c.fault : k === "execute" ? c.plan : c.faint;
        const opacity = !ikOk[i] ? 1 : k === "execute" ? (done ? 0.35 : 1) : k === "frozen" ? 0.45 : 0.55;
        const r = i === focus ? DOT_M * 1.8 : k === "execute" ? DOT_M : DOT_M * 0.7;
        return (
          <mesh key={i} geometry={sphere} position={p} scale={r} renderOrder={7}>
            <meshBasicMaterial color={i === focus ? c.ink : colour} transparent opacity={i === focus ? 1 : opacity} depthWrite={false} depthTest={false} />
          </mesh>
        );
      })}
      {triad.map(([a, b], k) => (
        <Line key={k} points={[a, b]} color={c.ink} lineWidth={1.5} depthTest={false} renderOrder={8} />
      ))}
    </group>
  );
}

/**
 * Where the gripper has been: the measured grip-frame position at every step from the start of the run to the
 * playhead, as a faint ink line. Scrubbing back shortens it, so the figure always shows the states visited so far.
 */
function Trail({ points, opacity = 0.28 }: { points: [number, number, number][]; opacity?: number }) {
  const { ink } = useColours();
  if (points.length < 2) return null;
  return <Line points={points} color={ink} lineWidth={1.25} transparent opacity={opacity} depthTest={false} renderOrder={3} />;
}

type P3 = [number, number, number];
const STEP_DOT_M = 0.0015; // one dot per control step, metres

/**
 * A demonstration's whole path: forward kinematics of the measured joints at every control step (the recorder's
 * grip_measured, one point per bridge step), as a faint line with a dot per step, so spacing shows speed. The part
 * already played is darker, the playhead has a marker, and the commanded path (where teleop asked the arm to be) is
 * dashed beside it. Segments (stretches between pauses) are drawn apart, so a pause never draws a jump.
 */
function FullPath({ measured, commanded, segments, step }: {
  measured: P3[];
  commanded: P3[] | null;
  segments: { start: number; end: number }[];
  step: number;
}) {
  const c = useColours();
  const dots = useMemo(() => {
    const material = new THREE.MeshBasicMaterial({ color: c.ink, transparent: true, opacity: 0.32, depthWrite: false, depthTest: false });
    const mesh = new THREE.InstancedMesh(sphere, material, Math.max(1, measured.length));
    const m = new THREE.Matrix4();
    measured.forEach((p, i) => {
      m.makeScale(STEP_DOT_M, STEP_DOT_M, STEP_DOT_M);
      m.setPosition(p[0], p[1], p[2]);
      mesh.setMatrixAt(i, m);
    });
    mesh.count = measured.length;
    mesh.renderOrder = 3;
    return mesh;
  }, [measured, c.ink]);
  useEffect(() => () => (dots.material as THREE.Material).dispose(), [dots]);
  const spans = useMemo(() => (segments.length ? segments : [{ start: 0, end: measured.length }]), [segments, measured.length]);
  // The whole path and the commanded one never change while playing: built once, not on every step.
  const fixed = useMemo(
    () => spans.map((sg) => ({ all: measured.slice(sg.start, sg.end), cmd: commanded ? commanded.slice(sg.start, sg.end) : [] })),
    [spans, measured, commanded],
  );
  const here = measured[Math.min(step, measured.length - 1)];
  return (
    <group>
      {spans.map((sg, k) => {
        const { all, cmd } = fixed[k];
        const played = measured.slice(sg.start, Math.min(sg.end, step + 1));
        return (
          <group key={k}>
            {all.length > 1 && <Line points={all} color={c.ink} lineWidth={1} transparent opacity={0.16} depthTest={false} renderOrder={2} />}
            {cmd.length > 1 && (
              <Line points={cmd} color={c.faint} lineWidth={1} dashed dashSize={0.004} gapSize={0.003} transparent opacity={0.45} depthTest={false} renderOrder={2} />
            )}
            {played.length > 1 && <Trail points={played} opacity={0.6} />}
          </group>
        );
      })}
      <primitive object={dots} />
      {here && (
        <mesh geometry={sphere} position={here} scale={DOT_M * 1.5} renderOrder={7}>
          <meshBasicMaterial color={c.ink} depthWrite={false} depthTest={false} />
        </mesh>
      )}
    </group>
  );
}

const AXIS_M = 0.012; // pose frame axis length, metres

/**
 * The actions a demonstration gives at the chosen rate: a dot in the plan colour where each action would put the
 * grip frame, and its axes (x ink, y faint, z the plan colour), all in one line buffer so hundreds stay cheap.
 * The action at or just before the playhead is larger.
 */
function PoseFrames({ samples, step }: { samples: ActionSample[]; step: number }) {
  const c = useColours();
  const axes = useMemo(() => {
    const pos: number[] = [];
    const col: number[] = [];
    const tint = [c.ink, c.faint, c.plan];
    const q = new THREE.Quaternion();
    const v = new THREE.Vector3();
    for (const sm of samples) {
      if (!sm.q) continue;
      q.set(sm.q[1], sm.q[2], sm.q[3], sm.q[0]);
      for (let a = 0; a < 3; a++) {
        v.set(a === 0 ? AXIS_M : 0, a === 1 ? AXIS_M : 0, a === 2 ? AXIS_M : 0).applyQuaternion(q);
        pos.push(...sm.p, sm.p[0] + v.x, sm.p[1] + v.y, sm.p[2] + v.z);
        const k = tint[a];
        col.push(k.r, k.g, k.b, k.r, k.g, k.b);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    const lines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.85, depthTest: false, depthWrite: false }));
    lines.renderOrder = 6;
    return lines;
  }, [samples, c]);
  const dots = useMemo(() => {
    const mesh = new THREE.InstancedMesh(sphere, new THREE.MeshBasicMaterial({ color: c.plan, depthWrite: false, depthTest: false }), Math.max(1, samples.length));
    const m = new THREE.Matrix4();
    samples.forEach((sm, i) => {
      m.makeScale(DOT_M * 0.75, DOT_M * 0.75, DOT_M * 0.75);
      m.setPosition(...sm.p);
      mesh.setMatrixAt(i, m);
    });
    mesh.count = samples.length;
    mesh.renderOrder = 7;
    return mesh;
  }, [samples, c.plan]);
  useEffect(
    () => () => {
      axes.geometry.dispose();
      (axes.material as THREE.Material).dispose();
      (dots.material as THREE.Material).dispose();
    },
    [axes, dots],
  );
  let cur = -1;
  for (let i = 0; i < samples.length && samples[i].at <= step + 1e-9; i++) cur = i;
  return (
    <group>
      <primitive object={axes} />
      <primitive object={dots} />
      {cur >= 0 && (
        <mesh geometry={sphere} position={samples[cur].p} scale={DOT_M * 1.6} renderOrder={8}>
          <meshBasicMaterial color={c.plan} depthWrite={false} depthTest={false} />
        </mesh>
      )}
    </group>
  );
}

/**
 * Everything a replay draws in the figure, at the playhead: the gripper's path so far, the rollout's arm as a ghost
 * (scrubbing moves it; the solid arm is the console's own), the chunk in charge and a faint look-ahead ghost.
 */
export function ChunkOverlay({ scene, phoneOn, ghosts: armOk = true }: { scene: SceneView; phoneOn: boolean; ghosts?: boolean }) {
  const r = useRollout((s) => s.rollout);
  const step = useRollout((s) => s.step);
  const actionHz = useRollout((s) => s.actionHz);
  const samples = useMemo(() => (r && actionHz && !hasChunks(r) ? actionSamples(r, actionHz) : null), [r, actionHz]);
  if (!r) return null;
  if (!hasChunks(r)) {
    // A demonstration: no planned chunks to draw; the whole path the gripper took, and the arm at the playhead.
    return (
      <group>
        <FullPath
          measured={r.grip_measured as P3[]}
          commanded={(r.grip_commanded as P3[] | undefined) ?? null}
          segments={r.segments ?? []}
          step={step}
        />
        {samples && <PoseFrames samples={samples} step={step} />}
        {armOk && r.solid[step] && <GhostArm scene={scene} poses={r.solid[step]} opacity={REPLAY_GHOST_OPACITY} phoneOn={phoneOn} />}
      </group>
    );
  }
  const at = chunkAt(r, step);
  const { chunk } = at;
  const focus = at.executing ?? chunk.d;
  const ghosts = ghostActions(at.executing, chunk.d, r.H);
  return (
    <group>
      <Trail points={r.grip_measured.slice(0, step + 1) as [number, number, number][]} />
      {armOk && <GhostArm scene={scene} poses={r.solid[step]} opacity={REPLAY_GHOST_OPACITY} phoneOn={phoneOn} />}
      <ChunkPath
        positions={chunk.grip.map((p) => [p[0], p[1], p[2]])}
        raw={chunk.grip_raw as [number, number, number][]}
        kind={at.kind}
        ikOk={chunk.ik_ok}
        played={at.executing}
        focus={focus}
        focusPose={chunk.grip[focus]}
      />
      {armOk && ghosts.map((a, j) => (
        <GhostArm key={j} scene={scene} poses={chunk.ghosts[a]} opacity={GHOST_OPACITY[j]} phoneOn={phoneOn} />
      ))}
    </group>
  );
}
