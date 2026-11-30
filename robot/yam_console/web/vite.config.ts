import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";

// The Python server (yam_console/server.py) owns /ws and /api; in dev, Vite forwards them to it.
const SERVER = process.env.YAM_CONSOLE_SERVER ?? "http://127.0.0.1:8090";

/**
 * Dev only, for the Policy and Runs tabs' mock (``?mock=policy``, src/lib/rollout.ts): /mock/rollouts/ is
 * runs/rollouts/ (python -m yam_console.mock_rollout), and /mock/frames/<demo>/NNNNN.jpg a recorded demo's
 * camera frames from runs/frames/<demo>/.
 */
function mockFrames(): Plugin {
  const runs = path.resolve(__dirname, "../../runs");
  const root = path.join(runs, "frames");
  return {
    name: "yam-mock-frames",
    apply: "serve",
    configureServer(server) {
      // /mock/rollouts/index.json and /mock/rollouts/<id>.json: runs/rollouts/, written by yam_console.mock_rollout
      server.middlewares.use("/mock/rollouts", (req, res, next) => {
        const name = path.basename((req.url ?? "").split("?")[0]);
        const file = /^[\w.-]+\.json$/.test(name) ? path.join(runs, "rollouts", name) : "";
        if (!file || !fs.existsSync(file)) return next();
        res.setHeader("Content-Type", "application/json");
        res.setHeader("Cache-Control", "no-store");
        fs.createReadStream(file).pipe(res);
      });
      // /mock/frames/<demo>/NNNNN.jpg: a recorded demo's camera frames (replay.extract_frames writes them)
      server.middlewares.use("/mock/frames", (req, res, next) => {
        const parts = (req.url ?? "").split("?")[0].split("/").filter(Boolean).map(decodeURIComponent);
        const [demo, name] = parts.length === 2 ? parts : [];
        const ok = demo && !demo.includes("..") && /^\d{5}\.jpg$/.test(name ?? "");
        const file = ok ? path.join(root, demo, name) : "";
        if (!file || !fs.existsSync(file)) return next();
        res.setHeader("Content-Type", "image/jpeg");
        res.setHeader("Cache-Control", "max-age=3600");
        fs.createReadStream(file).pipe(res);
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), mockFrames()],
  server: {
    port: 5173,
    proxy: {
      "/api": SERVER,
      "/ws": { target: SERVER.replace(/^http/, "ws"), ws: true },
    },
  },
});
