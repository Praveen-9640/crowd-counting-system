import asyncio
import gc
import json
import logging
import os
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import psutil
from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool as run
from starlette.websockets import WebSocketState

from .pipeline import Analytics, Detector, Settings, gpu

origins = [
    o.strip().rstrip("/")
    for o in os.getenv(
        "ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if o.strip()
]
limit = int(os.getenv("MAX_MB", "200")) * 1024**2
sessions = {}
log = logging.getLogger("uvicorn.error")


@dataclass
class Session:
    path: Path | None = None
    config: Settings = field(default_factory=Settings)
    stats: Analytics = field(default_factory=Analytics)
    state: str = "ready"
    stamp: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    stop: bool = False
    reset: bool = False
    done_event: asyncio.Event = field(default_factory=asyncio.Event)

    def clean(self):
        if self.path:
            self.path.unlink(missing_ok=True)
            self.path = None

    def report(self):
        return dict(
            status=self.state,
            config=self.config,
            metrics=self.stats.history[-1] if self.stats.history else None,
        )


async def sweep():
    while True:
        await asyncio.sleep(60)
        for key, s in list(sessions.items()):
            if s.state != "running" and time.monotonic() - s.stamp > 1800:
                s.clean()
                del sessions[key]


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(sweep())
    try:
        yield
    finally:
        task.cancel()
        for s in sessions.values():
            s.clean()
        sessions.clear()


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return dict(ok=True, maxBytes=limit)


@app.get("/api/system/info")
def system():
    return dict(
        cpu=psutil.cpu_percent(), ram=psutil.virtual_memory().percent, gpu=gpu()
    )


def register(s):
    if len(sessions) >= 24:
        removable = next(
            (
                k
                for k, v in sessions.items()
                if v.state in ("finished", "stopped", "error")
            ),
            None,
        )
        if not removable:
            s.clean()
            raise HTTPException(429, "Session capacity reached")
        sessions.pop(removable).clean()
    key = uuid.uuid4().hex
    sessions[key] = s
    return dict(id=key)


@app.post("/api/webcam", status_code=201)
async def webcam():
    return register(Session())


def save(file):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in (".mp4", ".mov", ".avi", ".mkv"):
        raise HTTPException(415, "Choose MP4, MOV, AVI or MKV")
    if file.size and file.size > limit:
        raise HTTPException(413, "Video exceeds upload limit")
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as out:
        path = Path(out.name)
    try:
        with path.open("wb") as out:
            while block := file.file.read(1024**2):
                if out.tell() + len(block) > limit:
                    raise HTTPException(413, "Video exceeds upload limit")
                out.write(block)
        with path.open("rb") as f:
            head = f.read(16)
        if not (
            head.startswith((b"RIFF", b"\x1aE\xdf\xa3"))
            or head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free")
        ):
            raise HTTPException(422, "Invalid container")
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.read()[0]:
                raise HTTPException(422, "Cannot decode video")
        finally:
            cap.release()
        return Session(path)
    except Exception:
        path.unlink(missing_ok=True)
        raise


@app.post("/api/video/upload", status_code=201)
async def upload(file: UploadFile):
    return register(await run(save, file))


def get(key):
    if key not in sessions:
        raise HTTPException(404, "Unknown or expired session")
    return sessions[key]


@app.post("/api/model/configure/{key}")
async def configure(key: str, c: Settings):
    s = get(key)
    if s.state != "ready":
        raise HTTPException(409, "Start a fresh session to change settings")
    s.config = c
    return c


@app.get("/api/video/{key}/status")
@app.get("/api/analytics/{key}")
@app.get("/api/benchmark/{key}")
async def status(key: str):
    return get(key).report()


@app.get("/api/analytics/{key}/history")
async def history(key: str):
    return list(get(key).stats.history)


@app.post("/api/video/{key}/stop")
async def stop(key: str):
    s = get(key)
    s.stop = True
    if s.state == "ready":
        s.state = "stopped"
        s.clean()
    return dict(ok=True)


@app.post("/api/analytics/{key}/reset")
async def reset(key: str):
    get(key).reset = True
    return dict(ok=True)


def step(s, model, cap, raw, overlay=False, target_t=None, video_fps=30.0):
    if s.reset:
        s.stats.heat.fill(0)
        s.reset = False
    if cap is not None:
        if target_t is not None:
            cur_t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            dt = 1.0 / max(video_fps, 1.0)
            if target_t < cur_t - 0.3 or target_t > cur_t + 2.0:
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, target_t * 1000.0))
                ok, img = cap.read()
            elif target_t > cur_t + dt * 1.5:
                # Fast-forward without decoding intermediate frames
                steps_ahead = int((target_t - cur_t) / dt)
                grabbed = True
                for _ in range(min(steps_ahead, 120)):
                    if not cap.grab():
                        grabbed = False
                        break
                    s.stats.skipped += 1
                ok, img = cap.retrieve() if grabbed else (False, None)
            else:
                ok, img = cap.read()
        else:
            # Fallback/legacy sequential read with optional mode-based skipping
            skip_n = 2 if (overlay and s.config.mode == "performance") else 0
            for _ in range(skip_n):
                if cap.grab():
                    s.stats.skipped += 1
                else:
                    break
            ok, img = cap.read()
        if not ok:
            total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if total_frames > s.stats.frames + s.stats.skipped + 1 and target_t is None:
                raise ValueError("Video ended prematurely")
            return None
        frame_t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    else:
        if not raw or len(raw) > 2000000 or raw[:2] != b"\xff\xd8":
            raise ValueError("Send JPEG frames under 2 MB")
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Unreadable camera frame")
        frame_t = None
    if overlay:
        jpeg, data = model.process(
            img, s.config, s.stats, render=False, skipped=s.stats.skipped
        )
    else:
        jpeg, data = model.process(img, s.config, s.stats)
    if frame_t is not None:
        data["t"] = round(frame_t, 3)
    return jpeg, data


@app.websocket("/ws/{mode}/{key}")
async def stream(ws: WebSocket, mode: str, key: str):
    origin_hdr = (ws.headers.get("origin") or "").rstrip("/")
    if origin_hdr not in origins:
        return await ws.close(1008)
    await ws.accept()
    overlay = ws.query_params.get("overlay") == "1"
    s = sessions.get(key)
    if not s:
        await ws.send_json(dict(error="Session expired or not found. Please upload again."))
        return await ws.close()
    if s.state != "ready":
        await ws.send_json(dict(error=f"Session is already {s.state}. Please start a new upload."))
        return await ws.close()
    if mode != ("monitor" if s.path else "webcam"):
        await ws.send_json(dict(error="Invalid stream mode for this session."))
        return await ws.close()

    # If a previous session is stopping or stale (>60s idle), wait briefly for it to release
    for v in list(sessions.values()):
        if v is not s and v.state == "running":
            stale = not v.stop and time.monotonic() - v.last_seen > 60
            if stale:
                log.warning("Force-stopping stale running session")
                v.stop = True
            if v.stop:
                try:
                    await asyncio.wait_for(
                        v.done_event.wait(), timeout=0.2 if stale else 5.0
                    )
                except TimeoutError:
                    pass
                if stale and v.state == "running":
                    v.state = "stopped"
                    v.clean()
                    v.done_event.set()

    if any(v is not s and v.state == "running" for v in sessions.values()):
        await ws.send_json(
            dict(error="Another stream is currently running. Stop it or wait for it to finish.")
        )
        return await ws.close()

    s.state = "running"
    s.last_seen = time.monotonic()
    s.done_event.clear()
    cap = None
    end = "stopped"
    recv_task = None
    disconnected = False
    try:
        video_fps = 30.0
        if s.path:
            cap = await run(cv2.VideoCapture, str(s.path))
            fps_val = cap.get(cv2.CAP_PROP_FPS)
            if fps_val and fps_val > 0:
                video_fps = fps_val
        # Keep WebSocket alive with periodic status pings while model downloads/loads
        init_task = asyncio.create_task(run(Detector, s.config))
        while not init_task.done():
            done_set, _ = await asyncio.wait({init_task}, timeout=10.0)
            if init_task in done_set:
                break
            if s.stop or ws.client_state != WebSocketState.CONNECTED:
                disconnected = ws.client_state != WebSocketState.CONNECTED
                return
            try:
                await ws.send_json(dict(status="loading_model"))
            except Exception:
                disconnected = True
                return
        model = await init_task
        if s.stop:
            return

        if overlay and cap is None:
            # Bounded latest-frame-only buffer for webcam overlay mode
            latest = {"raw": None}
            has_frame = asyncio.Event()

            recv_err = None

            async def receiver():
                nonlocal recv_err
                try:
                    while not s.stop:
                        msg = await asyncio.wait_for(ws.receive(), 45)
                        s.last_seen = time.monotonic()
                        if msg.get("type") == "websocket.disconnect":
                            return
                        if "text" in msg and msg["text"]:
                            ctrl = json.loads(msg["text"])
                            if ctrl.get("done") or ctrl.get("stop"):
                                return
                        raw_bytes = msg.get("bytes")
                        if raw_bytes is not None:
                            if latest["raw"] is not None:
                                s.stats.skipped += 1
                            latest["raw"] = raw_bytes
                            has_frame.set()
                except (WebSocketDisconnect, TimeoutError, asyncio.CancelledError):
                    pass
                except Exception as exc:
                    recv_err = exc
                finally:
                    s.stop = True
                    has_frame.set()

            recv_task = asyncio.create_task(receiver())
            while not s.stop:
                await has_frame.wait()
                has_frame.clear()
                if recv_err is not None:
                    raise recv_err
                if s.stop:
                    break
                raw_frame = latest["raw"]
                latest["raw"] = None
                if raw_frame is None:
                    continue
                result = await run(step, s, model, None, raw_frame, True)
                if result is None:
                    break
                _, data = result
                await ws.send_json(data)
            if recv_err is not None:
                raise recv_err
        else:
            while not s.stop:
                msg = await asyncio.wait_for(ws.receive(), 45)
                s.last_seen = time.monotonic()
                if msg.get("type") == "websocket.disconnect":
                    disconnected = True
                    raise WebSocketDisconnect()
                if s.stop:
                    break
                target_t = None
                raw = msg.get("bytes") or b""
                if "text" in msg and msg["text"]:
                    ctrl = json.loads(msg["text"])
                    if ctrl.get("done"):
                        end = "finished"
                        await ws.send_json(dict(done=True))
                        break
                    if "t" in ctrl:
                        target_t = float(ctrl["t"])
                result = await run(step, s, model, cap, raw, overlay, target_t, video_fps)
                if result is None:
                    end = "finished"
                    await ws.send_json(dict(done=True))
                    break
                jpeg, data = result
                await ws.send_json(data)
                if jpeg is not None:
                    await ws.send_bytes(jpeg)
    except WebSocketDisconnect:
        disconnected = True
    except TimeoutError:
        pass
    except Exception as exc:
        end = "error"
        log.exception("Processing failed")
        if not disconnected and ws.client_state == WebSocketState.CONNECTED:
            try:
                await ws.send_json(
                    dict(
                        error=str(exc)
                        if isinstance(exc, ValueError)
                        else "Processing failed. Check server log and model download."
                    )
                )
            except Exception:
                disconnected = True
    finally:
        s.state = end
        s.stamp = time.monotonic()
        if recv_task is not None:
            recv_task.cancel()
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
            gc.collect()
        s.clean()
        s.done_event.set()
        if not disconnected and ws.client_state == WebSocketState.CONNECTED:
            try:
                await ws.close()
            except Exception:
                pass
