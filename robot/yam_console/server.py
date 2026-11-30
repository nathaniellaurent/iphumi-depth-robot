"""YAM console server: the session over a websocket, the meshes over HTTP, and the web app.

Run from the repo root:

    .venv-i2rt/bin/python -m yam_console.server                 # http://localhost:8090
    cd yam_console/web && npm run dev                           # while working on the frontend: :5173

``/ws`` carries JSON both ways. Server to browser: ``{"type": "view", "view": {...}}`` once on connect, then
``{"type": "patch", "patch": {key: value}}`` with only the view keys that changed. Browser to server: intents
(see ``session.Session._apply``), except ``{"type": "stop"}``, which disarms the arm the moment it arrives instead of
waiting for the next tick. ``/api/mesh/<end effector>.glb`` serves the arm's meshes (``meshes.py``), and
``/api/camera/<name>.jpg`` the newest frame a camera pushed to the telemetry hub (port 11500: run
``bridge/camera_stream.py`` from Terminal for the iPhone).
In production the built app in ``web/dist`` is served at ``/``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import List, Optional, Set

import uvicorn
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from yam_console import camera_launcher, demos, episodes, eventlog, umi_model, views
from yam_console.session import DEFAULT_BRIDGE, Session
from yam_console.telemetry import DEFAULT_PORT as DEFAULT_TELEMETRY_PORT, TelemetryHub

TICK_HZ = 30
DEFAULT_PORT = 8090  # the console; the old viser explorer moved to 8094 until it is retired
WEB_DIST = Path(__file__).resolve().parent / "web" / "dist"
# Meshes change when meshes.py does (e.g. how a link is split for its colourway). The browser re-fetches them on
# every page load (cheap on localhost), so a long cache can never show an old split.
MESH_CACHE = {"Cache-Control": "no-cache"}

_NO_BUILD = """<!doctype html><meta charset="utf-8"><title>YAM console</title>
<body style="font:14px system-ui;padding:40px;max-width:560px">
<p>The web app is not built. Either build it once:</p>
<pre>cd yam_console/web &amp;&amp; npm install &amp;&amp; npm run build</pre>
<p>or run the dev server and open <a href="http://localhost:5173">localhost:5173</a>:</p>
<pre>cd yam_console/web &amp;&amp; npm run dev</pre></body>"""


class Hub:
    """The connected browsers, and the thread that ticks the session and pushes what changed to them."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.clients: Set[WebSocket] = set()
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop = threading.Event()

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.session.tick()  # a first view for the first browser
        threading.Thread(target=self._run, name="session-tick", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        period = 1.0 / TICK_HZ
        last_error, repeats = "", 0
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                patch = self.session.tick()
            except Exception:
                # One bad tick must not stop the console: an uncaught error here used to end this thread for
                # good, leaving the page frozen while the server stayed up. Log it (once per distinct error,
                # with a count) to the console log and the terminal, and carry on with the next tick.
                text = traceback.format_exc()
                repeats = repeats + 1 if text == last_error else 0
                if repeats in (0, 30, 300, 3000):
                    print(text, flush=True)
                    eventlog.log("server", f"tick failed{f' ({repeats + 1} times)' if repeats else ''}: {text}", "error")
                last_error = text
                self._stop.wait(period)
                continue
            if patch and self.clients and self.loop is not None:
                text = json.dumps({"type": "patch", "patch": patch}, separators=(",", ":"), default=views.jsonable)
                asyncio.run_coroutine_threadsafe(self.broadcast(text), self.loop)
            self._stop.wait(max(0.0, period - (time.perf_counter() - t0)))

    async def broadcast(self, text: str) -> None:
        dead: List[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


def create_app(session: Session) -> FastAPI:
    hub = Hub(session)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        hub.start(asyncio.get_running_loop())
        yield
        hub.stop()

    app = FastAPI(lifespan=lifespan)
    app.state.hub = hub

    @app.get("/api/mesh/{key}.glb")
    def mesh(key: str) -> Response:
        if key not in umi_model.VARIANTS:
            raise HTTPException(404, f"no end effector {key!r}")
        return Response(
            session.glb(key), media_type="model/gltf-binary", headers=MESH_CACHE
        )

    @app.get("/api/handheld/{urdf}.glb")
    def handheld_mesh(urdf: str) -> Response:
        try:
            body = session.handheld_glb(urdf)
        except KeyError:
            raise HTTPException(404, f"no handheld {urdf!r}")
        return Response(body, media_type="model/gltf-binary", headers=MESH_CACHE)

    @app.get("/api/recording/live.json")
    def recording_live() -> Response:
        """The demonstration being recorded, so far, in the Runs format (``recording`` true); 404 when not recording."""
        live = session.recorder.live()
        if live is None:
            raise HTTPException(404, "not recording")
        return Response(json.dumps(live, separators=(",", ":"), default=views.jsonable), media_type="application/json",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/health")
    def health() -> dict:
        """Whether it is safe to restart this server now (``--reload`` asks before every restart): a restart
        disconnects from the bridge, which disarms the arm."""
        return session.health()

    @app.get("/api/camera/{name}.jpg")
    def camera(name: str) -> Response:
        """The newest frame a camera pushed to the telemetry hub (bridge/camera_stream.py)."""
        jpeg = session.camera_jpeg(name)
        if jpeg is None:
            raise HTTPException(404, f"no frame from camera {name!r}")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # Replays (?mock=policy): the same files the Vite dev server serves, so the console needs no second server.
    runs = Path(__file__).resolve().parent.parent / "runs"

    @app.get("/mock/rollouts/{name}")
    def rollout_file(name: str) -> Response:
        """runs/rollouts/index.json and runs/rollouts/<id>.json (python -m yam_console.mock_rollout)."""
        f = runs / "rollouts" / name
        if not name.endswith(".json") or "/" in name or ".." in name or not f.is_file():
            raise HTTPException(404, f"no rollout file {name!r}")
        return Response(f.read_bytes(), media_type="application/json", headers={"Cache-Control": "no-store"})

    @app.get("/mock/frames/{demo}/{name}")
    def demo_frame(demo: str, name: str) -> Response:
        """A recorded demo's camera frame, runs/frames/<demo>/NNNNN.jpg (replay.extract_frames)."""
        f = runs / "frames" / demo / name
        if ".." in demo or "/" in demo or not (len(name) == 9 and name[:5].isdigit() and name.endswith(".jpg")) or not f.is_file():
            raise HTTPException(404, "no such frame")
        return Response(f.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    # The Demonstrations tab: rename a run, list UMI recordings to import, import one.
    @app.post("/api/runs/{rid}/title")
    def run_title(rid: str, title: str = Body(..., embed=True)) -> dict:
        try:
            return demos.set_title(rid, title)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))

    @app.post("/api/runs/{rid}/delete")
    def run_delete(rid: str) -> dict:
        """Move a run to runs/trash/ (undo with /api/runs/restore). Refused while that run is being recorded."""
        rec = session.recorder.view()
        if rec["status"] != "idle" and rec["id"] == rid:
            raise HTTPException(409, "it is being recorded")
        try:
            out = demos.delete_run(rid)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))
        eventlog.log("demos", f"deleted {rid}: moved to runs/trash/{out['trash']}")
        return out

    @app.post("/api/runs/restore")
    def run_restore(trash: str = Body(..., embed=True)) -> dict:
        try:
            rid = demos.restore(trash)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except (FileNotFoundError, FileExistsError) as exc:
            raise HTTPException(409, str(exc))
        eventlog.log("demos", f"restored {rid} from runs/trash/{trash}")
        return {"id": rid}

    @app.get("/api/demos/scan")
    def demos_scan() -> list:
        """IphUMI demonstrations in ~/Downloads not imported yet."""
        return demos.scan()

    @app.post("/api/demos/import")
    async def demos_import(path: str = Body(..., embed=True)) -> dict:
        """Import one recording that scan() lists (nothing else), in a low-priority process of its own so the copy,
        the placement search and frame extraction never slow this server's loop or the bridge."""
        if path not in {c["path"] for c in demos.scan()}:
            raise HTTPException(404, "not a recording waiting to be imported")
        cmd = ["taskpolicy", "-b", sys.executable, "-m", "yam_console.demos", "import", path]
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(demos.REPO), stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.STDOUT)
        out = (await proc.communicate())[0].decode(errors="replace").strip()
        eventlog.log("demos", f"import {Path(path).name}: {out.splitlines()[-1] if out else proc.returncode}",
                     "info" if proc.returncode == 0 else "error")
        if proc.returncode != 0:
            raise HTTPException(500, out.splitlines()[-1] if out else f"import failed ({proc.returncode})")
        return {"id": demos.run_id(demos.recording_json(Path(path)).stem), "log": out}

    # The Policy tab's Episodes list: the dataset's episodes by number, and one rolled out from where the arm is.
    @app.get("/api/episodes")
    def episodes_list() -> dict:
        """Every episode of the dataset (--episodes): number, length, recording name; or ``error``, one sentence."""
        return episodes.listing()

    @app.post("/api/episodes/rollout")
    def episodes_rollout(episode: int = Body(..., embed=True)) -> dict:
        """Roll one episode out from the arm's pose now (the model's, if no arm is connected) into a rollout file,
        and return its summary. Nothing moves: the rollout is run from the tab's On the arm section. Its re-run speed
        is set to "fit": a handheld demonstration is faster than the bridge lets the arm move."""
        q, start = session.start_pose()
        info = session.link.snapshot().info or {}
        try:
            summary = episodes.rollout(int(episode), q, session.settings["end_effector"], start, step_limit=info.get("step_limit"))
        except (ValueError, OSError, ImportError) as exc:
            raise HTTPException(400, str(exc))
        session.intent({"type": "rerun", "action": "speed", "value": "fit"})
        eventlog.log("episodes", episodes.describe(summary), "warn" if any(summary["limits"].values()) else "info")
        return summary

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await socket.accept()
        await socket.send_text(json.dumps({"type": "view", "view": session.view()}, separators=(",", ":"), default=views.jsonable))
        hub.clients.add(socket)
        try:
            while True:
                msg = json.loads(await socket.receive_text())
                if not isinstance(msg, dict):
                    continue
                if msg.get("type") == "stop":
                    # Straight to the bridge, on a worker thread so the socket keeps reading. Never queued.
                    await asyncio.to_thread(session.stop)
                else:
                    session.intent(msg)
        except (WebSocketDisconnect, json.JSONDecodeError):
            pass
        finally:
            hub.clients.discard(socket)

    if (WEB_DIST / "index.html").exists():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    else:

        @app.get("/")
        def no_build() -> HTMLResponse:
            return HTMLResponse(_NO_BUILD)

    return app


def main(argv: Optional[List[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--reload" in argv:
        # A supervisor that runs this server in a child process and restarts it when the code changes, but only
        # while the arm is disarmed (devreload.py). The child gets the same arguments without --reload.
        from yam_console import devreload

        devreload.supervise([a for a in argv if a != "--reload"])
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default="yam")
    parser.add_argument("--gripper", default="linear_4310")
    parser.add_argument("--end-effector", default="stock", choices=list(umi_model.VARIANTS))
    parser.add_argument("--site", default="grasp_site", help="the point on the gripper that FK reports and IK moves")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach the console from another machine")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--bridge", default=DEFAULT_BRIDGE, help="host:port of bridge/yam_bridge_server.py")
    parser.add_argument("--connect", action="store_true", help="connect to the bridge at start-up (mirror only; Arm stays manual)")
    parser.add_argument("--no-bridge-tab", "--no-vm", dest="no_bridge_tab", action="store_true",
                        help="no Bridge tab (it starts and stops the bridge on this Mac); --no-vm is the old name")
    parser.add_argument("--reload", action="store_true",
                        help="restart when the console's code changes (only while the arm is disarmed) and rebuild the "
                             "web app as its sources change; open pages reload themselves")
    parser.add_argument("--telemetry-port", type=int, default=DEFAULT_TELEMETRY_PORT,
                        help="port camera_stream.py and policy runners push frames to (0 = off)")
    parser.add_argument("--phone-camera", default="iphone", choices=["iphone", "iphumi"],
                        help="what Start camera opens: iphone = Continuity Camera (the phone on this Mac's Apple "
                             "account); iphumi = the iPhUMI app's Deployment screen over USB (any account)")
    parser.add_argument("--episodes", default=str(episodes.DATASET),
                        help="LeRobot dataset folder whose episodes the Policy tab lists and rolls out from the arm's pose")
    args = parser.parse_args(argv)
    episodes.DATASET = Path(args.episodes).expanduser()
    camera_launcher.PHONE = args.phone_camera

    session: Optional[Session] = None

    def bridge_started(addr: str) -> None:  # the Bridge tab started a bridge: point the Arm tab at it and connect
        if session is not None:
            session.intent({"type": "connect", "addr": addr})

    bridge_ctl = None
    if not args.no_bridge_tab:  # the bridge on this Mac: on --bridge's port when that is this Mac, else the default
        from yam_console.bridge_panel import BridgePanel, macctl

        host, _, port = args.bridge.rpartition(":")
        local = host in ("127.0.0.1", "localhost") and port.isdigit()
        bridge_ctl = BridgePanel(bridge_started, port=int(port) if local else macctl.BRIDGE_PORT)
    hub = TelemetryHub(args.telemetry_port) if args.telemetry_port else None
    if hub is not None and hub.error:
        print(f"camera feed off: {hub.error}", flush=True)
    session = Session(args.arm, args.gripper, args.site, args.end_effector, bridge=args.bridge, bridge_ctl=bridge_ctl, telemetry=hub)
    if args.connect:
        session.intent({"type": "connect"})
    print(f"YAM console at http://localhost:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        uvicorn.run(create_app(session), host=args.host, port=args.port, log_level="warning")
    finally:
        if session.recorder.status in ("recording", "paused"):
            session.recorder.stop()  # keep what was recorded
        session.link.disconnect()  # disarms first if armed
        if hub is not None:
            hub.close()


if __name__ == "__main__":
    main()
