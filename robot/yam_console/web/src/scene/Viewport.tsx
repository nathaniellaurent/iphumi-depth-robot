import { Environment, Grid, Lightformer, Line, OrbitControls, PivotControls, useGLTF } from "@react-three/drei";
import { Canvas, useThree } from "@react-three/fiber";
import { Suspense, useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { useRollout } from "../lib/rollout";
import { useStore } from "../lib/store";
import { cssColor, useThemeVersion } from "../lib/theme";
import type { Finish, Pose, SceneView } from "../lib/types";
import { ChunkOverlay } from "./ChunkOverlay";

// MuJoCo is Z-up; the camera follows suit. Framed for the inset figure: the arm's reach (about 0.6 m forward)
// and the IK goal both stay in view.
const CAMERA_POSITION: [number, number, number] = [1.15, -1.25, 0.85];
const CAMERA_TARGET: [number, number, number] = [0.27, 0.04, 0.24];

function place(obj: THREE.Object3D, p: Pose) {
  obj.position.set(p[0], p[1], p[2]);
  obj.quaternion.set(p[4], p[5], p[6], p[3]); // pose is w x y z; three.js takes x y z w
}

/** Ink and faint ink as three.js colours, re-read when the theme changes. */
function useInk() {
  const theme = useThemeVersion();
  return useMemo(
    () => ({ ink: cssColor("var(--ink)").color, faint: cssColor("var(--ink-3)").color }),
    [theme], // eslint-disable-line react-hooks/exhaustive-deps
  );
}

/**
 * A label pinned to a point in 3D, a fixed size on screen (labels never scale with zoom). Drawn once to a canvas
 * texture in the console's number face and ink, and redrawn when the theme changes.
 */
function Tag({ at, children, strong = false }: { at: THREE.Vector3 | number[]; children: string; strong?: boolean }) {
  const theme = useThemeVersion();
  const sprite = useMemo(() => {
    const scale = 4; // canvas pixels per CSS pixel, so the label stays sharp on Retina
    const font = `${strong ? 500 : 400} ${11 * scale}px Switzer, -apple-system, system-ui, sans-serif`;
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d")!;
    ctx.font = font;
    const w = Math.ceil(ctx.measureText(children).width) + 4 * scale;
    const h = 16 * scale;
    canvas.width = w;
    canvas.height = h;
    ctx.font = font;
    ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(strong ? "--ink" : "--ink-3");
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(children, w / 2, h / 2);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const material = new THREE.SpriteMaterial({ map: texture, sizeAttenuation: false, depthTest: false, transparent: true });
    const s = new THREE.Sprite(material);
    s.renderOrder = 10;
    s.userData.px = [w / scale, h / scale];
    return s;
  }, [children, strong, theme]);
  const { size, camera } = useThree();
  const [pw, ph] = sprite.userData.px as [number, number];
  // sizeAttenuation off: three.js scales the sprite by the projection's 1 / tan(fov / 2), so a CSS pixel is
  // 2 · tan(fov / 2) / canvas height in sprite units.
  const k = (2 * Math.tan(THREE.MathUtils.degToRad((camera as THREE.PerspectiveCamera).fov) / 2)) / size.height;
  sprite.scale.set(pw * k, ph * k, 1);
  const p = Array.isArray(at) ? at : [at.x, at.y, at.z];
  sprite.position.set(p[0], p[1], p[2]);
  useEffect(() => () => {
    sprite.material.map?.dispose();
    sprite.material.dispose();
  }, [sprite]);
  return <primitive object={sprite} />;
}

// The real YAM's colourway: black anodized aluminium, white shells on the two long links. Printed UMI parts,
// TPU fingers and the phone get their own finishes. Physical colours, so they do not change with the theme.
const FINISH: Record<Finish | "shell", THREE.MeshStandardMaterialParameters> = {
  anodized: { color: "#1c1d20", roughness: 0.38, metalness: 0.55 },
  shell: { color: "#f1f2f3", roughness: 0.5, metalness: 0 }, // white plastic; it reads light grey under studio light
  printed: { color: "#2a2b2e", roughness: 0.85, metalness: 0 },
  tpu: { color: "#202123", roughness: 0.95, metalness: 0 },
  phone: { color: "#3a3b3e", roughness: 0.3, metalness: 0.6 },
};

function Robot({ scene, phoneOn }: { scene: SceneView; phoneOn: boolean }) {
  const gltf = useGLTF(`/api/mesh/${scene.variant}.glb?v=${scene.mesh_rev}`);
  const root = useMemo(() => gltf.scene.clone(true), [gltf]);
  const materials = useMemo(
    () => Object.fromEntries(Object.entries(FINISH).map(([k, p]) => [k, new THREE.MeshStandardMaterial(p)])) as Record<string, THREE.Material>,
    [],
  );
  // Each geom is one node, plus a "_shell" node for the split long links; both take the geom's pose.
  const nodes = useMemo(
    () =>
      scene.geoms.map((g) => ({
        main: root.getObjectByName(`geom_${g.g}`) as THREE.Mesh | undefined,
        shell: g.shell ? (root.getObjectByName(`geom_${g.g}_shell`) as THREE.Mesh | undefined) : undefined,
      })),
    [root, scene.geoms],
  );
  useEffect(() => {
    scene.geoms.forEach((g, k) => {
      const { main, shell } = nodes[k];
      const visible = phoneOn || !g.phone;
      if (main) {
        main.material = materials[g.finish] ?? materials.anodized; // a view from an older server has no finish
        main.visible = visible;
      }
      if (shell) {
        shell.material = materials.shell;
        shell.visible = visible;
      }
    });
  }, [nodes, materials, scene.geoms, phoneOn]);
  useEffect(() => {
    // Poses are world coordinates; the GLB's root and its parents are identity, so placing each node is enough.
    scene.solid.forEach((p, k) => {
      const { main, shell } = nodes[k] ?? {};
      if (main) place(main, p);
      if (shell) place(shell, p);
    });
  }, [scene.solid, nodes]);
  return <primitive object={root} />;
}

/**
 * A ghost arm: the same meshes in translucent ink. By default the pose being edited while connected (``scene.ghost``);
 * with ``poses``, any other pose, such as the leader arm's.
 */
function Ghost({ scene, phoneOn, poses, opacity = 0.2 }: { scene: SceneView; phoneOn: boolean; poses?: (Pose | null)[] | null; opacity?: number }) {
  const gltf = useGLTF(`/api/mesh/${scene.variant}.glb?v=${scene.mesh_rev}`);
  const theme = useThemeVersion();
  const root = useMemo(() => gltf.scene.clone(true), [gltf]);
  const material = useMemo(
    () => new THREE.MeshBasicMaterial({ color: cssColor("var(--ink)").color, transparent: true, opacity, depthWrite: false }),
    [theme, opacity], // eslint-disable-line react-hooks/exhaustive-deps
  );
  useEffect(() => {
    root.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) (o as THREE.Mesh).material = material;
    });
  }, [root, material]);
  useEffect(() => {
    const shown = poses === undefined ? scene.ghost : poses;
    scene.geoms.forEach((g, k) => {
      const p = shown?.[k];
      for (const name of [`geom_${g.g}`, `geom_${g.g}_shell`]) {
        const node = root.getObjectByName(name);
        if (!node) continue;
        node.visible = !!p && (phoneOn || !g.phone);
        if (p) place(node, p);
      }
    });
  }, [scene.ghost, poses, scene.geoms, root, phoneOn]);
  return <primitive object={root} />;
}

/** Soft studio reflections, built from shapes (no image to download), so anodized black reads as metal. */
function Studio() {
  return (
    <Environment resolution={256} frames={1}>
      <Lightformer form="rect" intensity={2.2} position={[0, 0, 4]} scale={[6, 6, 1]} />
      <Lightformer form="rect" intensity={1.2} position={[3, -3, 1.5]} rotation-y={Math.PI / 4} scale={[4, 2, 1]} />
      <Lightformer form="rect" intensity={0.8} position={[-3, 2, 1]} rotation-y={-Math.PI / 4} scale={[3, 2, 1]} />
    </Environment>
  );
}

/** A coordinate triad in ink, told apart by its x / y / z letters, never by red / green / blue. */
function Frame({ pose, size, letters = true, faint = false }: { pose: Pose; size: number; letters?: boolean; faint?: boolean }) {
  const { ink, faint: faintInk } = useInk();
  const q = new THREE.Quaternion(pose[4], pose[5], pose[6], pose[3]);
  const o = new THREE.Vector3(pose[0], pose[1], pose[2]);
  const tips = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)].map((v) =>
    o.clone().add(v.applyQuaternion(q).multiplyScalar(size)),
  );
  return (
    <group>
      {tips.map((tip, i) => (
        <Line key={i} points={[o, tip]} color={faint ? faintInk : ink} lineWidth={faint ? 1 : 1.5} />
      ))}
      {letters &&
        tips.map((tip, i) => (
          <Tag key={i} at={o.clone().lerp(tip, 1.25)}>
            {"xyz"[i]}
          </Tag>
        ))}
    </group>
  );
}

function Floor() {
  const theme = useThemeVersion();
  const [cell, section] = useMemo(
    () => [cssColor("var(--grid-cell)"), cssColor("var(--grid-section)")],
    [theme], // eslint-disable-line react-hooks/exhaustive-deps
  );
  return (
    <Grid
      rotation={[Math.PI / 2, 0, 0]}
      args={[1.6, 1.6]}
      cellSize={0.1}
      sectionSize={0.5}
      cellColor={cell.color}
      sectionColor={section.color}
      cellThickness={0.8}
      sectionThickness={1.1}
      fadeDistance={4}
      fadeStrength={1.5}
      infiniteGrid
    />
  );
}

function Background() {
  const theme = useThemeVersion();
  const { scene } = useThree();
  useEffect(() => {
    scene.background = cssColor("var(--figure)").color;
  }, [theme, scene]);
  return null;
}

function JointAxes({ axes }: { axes: SceneView["joint_axes"] }) {
  const { ink } = useInk();
  return (
    <>
      {axes.map((a, i) => (
        <group key={i}>
          <Line points={[a.from as [number, number, number], a.to as [number, number, number]]} color={ink} lineWidth={1.5} dashed dashSize={0.008} gapSize={0.005} />
          <Tag at={a.to} strong>{`J${i + 1}`}</Tag>
        </group>
      ))}
    </>
  );
}

const poseMatrix = (p: Pose) =>
  new THREE.Matrix4().compose(new THREE.Vector3(p[0], p[1], p[2]), new THREE.Quaternion(p[4], p[5], p[6], p[3]), new THREE.Vector3(1, 1, 1));

function matrixPose(m: THREE.Matrix4): number[] {
  const pos = new THREE.Vector3();
  const q = new THREE.Quaternion();
  m.decompose(pos, q, new THREE.Vector3());
  return [pos.x, pos.y, pos.z, q.w, q.x, q.y, q.z];
}

const GOAL_AXES: [string, string, string] = ["#e5484d", "#30a46c", "#3e7bfa"]; // x red, y green, z blue

/**
 * The IK goal: a gizmo to drag (arrows move it, arcs rotate it). Its x / y / z handles are red / green / blue, the
 * one place the console uses RGB axes (asked for, so the handle to grab reads at a glance); the hover highlight and
 * the goal's own triad stay ink, black in light mode and white in dark. While dragging, the gizmo follows the
 * pointer locally and streams the pose; otherwise it shows the server's goal.
 */
function Goal({ pose, visible }: { pose: Pose; visible: boolean }) {
  const send = useStore((st) => st.send);
  const theme = useThemeVersion();
  const [dragging, setDragging] = useState<THREE.Matrix4 | null>(null);
  const [hover] = useMemo(
    () => ["var(--ink)"].map((v) => `#${cssColor(v).color.getHexString()}`),
    [theme], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const matrix = useMemo(() => dragging ?? poseMatrix(pose), [dragging, pose]);
  return (
    <PivotControls
      matrix={matrix}
      autoTransform={false}
      fixed
      scale={60}
      lineWidth={1}
      depthTest={false}
      disableScaling
      axisColors={GOAL_AXES}
      hoveredColor={hover}
      visible={visible}
      enabled={visible}
      onDrag={(l) => {
        setDragging(l.clone());
        send({ type: "set_goal", pose: matrixPose(l) });
      }}
      onDragEnd={() => setDragging(null)}
    >
      {visible && <Frame pose={[0, 0, 0, 1, 0, 0, 0]} size={0.035} />}
    </PivotControls>
  );
}

/** The gripper's position at each solver iteration. */
function IKPath({ points }: { points: number[][] }) {
  const { faint } = useInk();
  if (points.length < 2) return null;
  return <Line points={points as [number, number, number][]} color={faint} lineWidth={1.5} dashed dashSize={0.006} gapSize={0.004} />;
}

/** One arrow per joint from the grasp point: where it goes if only that joint turns. Ink, tagged J1 to J6. */
function JacobianArrows({ arrows }: { arrows: SceneView["jac_arrows"] }) {
  const { ink } = useInk();
  return (
    <>
      {arrows.map((a, i) => {
        const from = new THREE.Vector3(...(a.from as [number, number, number]));
        const to = new THREE.Vector3(...(a.to as [number, number, number]));
        const dir = to.clone().sub(from);
        const len = dir.length();
        if (len < 1e-4) return null;
        const head = Math.min(0.018, len * 0.4);
        const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize());
        const headAt = to.clone().sub(dir.clone().normalize().multiplyScalar(head / 2));
        return (
          <group key={i}>
            <Line points={[from, headAt]} color={ink} lineWidth={1.5} />
            <mesh position={headAt} quaternion={q}>
              <coneGeometry args={[head * 0.35, head, 12]} />
              <meshBasicMaterial color={ink} />
            </mesh>
            <Tag at={to.clone().add(dir.clone().normalize().multiplyScalar(0.015))} strong>{`J${i + 1}`}</Tag>
          </group>
        );
      })}
    </>
  );
}

/** The handheld UMI, posed on (or beside) the arm's grip frame, in one translucent material. */
function Handheld({ hand }: { hand: NonNullable<SceneView["handheld"]> }) {
  const gltf = useGLTF(`/api/handheld/${hand.urdf}.glb?v=${hand.mesh_rev}`);
  const theme = useThemeVersion();
  const root = useMemo(() => gltf.scene.clone(true), [gltf]);
  const material = useMemo(
    () => new THREE.MeshStandardMaterial({ color: cssColor("var(--ink-3)").color, roughness: 0.8, transparent: true, depthWrite: false }),
    [theme], // eslint-disable-line react-hooks/exhaustive-deps
  );
  material.opacity = hand.opacity;
  useEffect(() => {
    hand.parts.forEach((p, i) => {
      const node = root.getObjectByName(`part_${i}`) as THREE.Mesh | undefined;
      if (!node) return;
      node.material = material;
      place(node, p);
    });
  }, [hand.parts, root, material]);
  return <primitive object={root} />;
}

/**
 * ``policy``: a replay tab (Policy or Runs) is open. With a rollout loaded, the rollout's arm at the playhead is a
 * ghost over the solid (real or model) arm, with the chunk and a faint look-ahead ghost in the world frame, and the overlays that follow the console's own pose (ghost, goal, frames) step aside.
 */
export function Viewport({ policy = false, teleop = false }: { policy?: boolean; teleop?: boolean }) {
  const serverScene = useStore((s) => s.view.scene);
  const settings = useStore((s) => s.view.settings);
  const rollout = useRollout((s) => s.rollout);
  // The solid arm is always the console's own: the real arm while connected, else the model. The rollout is
  // drawn over it as ghosts (ChunkOverlay), so scrubbing a replay moves a ghost and never the solid arm.
  const playing = policy && !!rollout && !!serverScene;
  // The rollout's arm can be drawn only on the same end effector's meshes; its paths and poses are world positions.
  const sameArm = playing && rollout.end_effector === serverScene.variant && rollout.geoms === serverScene.geoms.length;
  const scene = serverScene;
  return (
    <Canvas
      camera={{ position: CAMERA_POSITION, up: [0, 0, 1], fov: 38, near: 0.01, far: 30 }}
      dpr={[1, 2]}
      gl={{ antialias: true }}
      className="absolute! inset-0"
    >
      <Background />
      <Studio />
      <hemisphereLight args={["#ffffff", "#8a8f99", 0.7]} />
      <directionalLight position={[1.5, -1, 2.5]} intensity={1.4} />
      <directionalLight position={[-1.5, 1.2, 1]} intensity={0.4} />
      <Floor />
      {scene && settings && (
        <>
          <Suspense fallback={null}>
            <Robot scene={scene} phoneOn={settings.phone_on} />
            {playing ? (
              <ChunkOverlay scene={scene} phoneOn={settings.phone_on} ghosts={sameArm} />
            ) : (
              // In the Teleop tab the leader is the ghost to watch; the pose being edited only drives a sim leader.
              scene.ghost && !(teleop && scene.leader) && <Ghost scene={scene} phoneOn={settings.phone_on} />
            )}
            {/* The leader arm, in the Teleop tab only: its links (it carries the teaching handle, not this end effector). */}
            {teleop && scene.leader && !playing && <Ghost scene={scene} phoneOn={settings.phone_on} poses={scene.leader} opacity={0.28} />}
          </Suspense>
        </>
      )}
      {scene && settings && teleop && !playing && scene.leader_flange && (
        <group>
          <Frame pose={scene.leader_flange} size={0.05} letters={false} />
          <Tag at={scene.leader_flange.slice(0, 3).map((v, i) => v + (i === 2 ? 0.06 : 0))} strong>
            leader
          </Tag>
        </group>
      )}
      {scene && settings && !playing && (
        <>
          <Frame pose={scene.grasp} size={0.07} />
          {settings.show_frames && scene.link_frames.map((p, i) => <Frame key={i} pose={p} size={0.04} letters={false} faint />)}
          {settings.show_axes && <JointAxes axes={scene.joint_axes} />}
          {settings.show_path && scene.ik_path && <IKPath points={scene.ik_path} />}
          {settings.show_jac && scene.jac_arrows && <JacobianArrows arrows={scene.jac_arrows} />}
          {scene.goal && <Goal pose={scene.goal} visible={settings.show_goal} />}
          {scene.handheld && (
            <Suspense fallback={null}>
              <Handheld hand={scene.handheld} />
            </Suspense>
          )}
        </>
      )}
      <OrbitControls target={CAMERA_TARGET} makeDefault enableDamping dampingFactor={0.12} />
    </Canvas>
  );
}
