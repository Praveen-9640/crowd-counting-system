import asyncio
import json
import logging
import os
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import psutil
from anyio import CancelScope
from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool as run

from .pipeline import Analytics, Detector, Settings, event, gpu

origins = os.getenv("ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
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
    stopped: asyncio.Event = field(default_factory=asyncio.Event)
    reset: bool = False

    def clean(self):
        if self.path:
            self.path.unlink(missing_ok=True)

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
    app.state.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flowline")
    task = asyncio.create_task(sweep())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await run(app.state.worker.shutdown, True)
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
    s.stopped.set()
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


async def close_socket(ws, code=1000, reason=""):
    with suppress(WebSocketDisconnect, RuntimeError, OSError):
        await ws.close(code=code, reason=reason)


async def receive_frames(ws, s, queue, latest):
    """The sole socket reader also observes disconnects while the model loads."""
    while not s.stopped.is_set():
        msg = await ws.receive()
        if msg["type"] == "websocket.disconnect":
            event(
                "Client disconnected code=%s reason=%s",
                msg.get("code"),
                msg.get("reason", ""),
            )
            return
        ctrl = json.loads(msg["text"]) if msg.get("text") else {}
        if ctrl.get("stop"):
            return
        if queue.full():
            if not latest:
                raise ValueError("Wait for a response before requesting another frame.")
            queue.get_nowait()
            s.stats.skipped += 1
        queue.put_nowait((ctrl, msg.get("bytes") or b""))


def initialize(config, key):
    start = time.monotonic()
    event(
        "Session %s initializing %s device=%s size=%s",
        key,
        config.model,
        config.device,
        config.size,
    )
    try:
        detector = Detector(config)
    except Exception:
        log.exception(
            "%s Session %s detector initialization failed",
            datetime.now(timezone.utc).isoformat(),
            key,
        )
        raise
    event(
        "Session %s model ready in %.2fs rss=%.1f MiB",
        key,
        time.monotonic() - start,
        psutil.Process().memory_info().rss / 2**20,
    )
    return detector


async def wait_active(work, reader, stopped, timeout):
    # Cancelling the asyncio future cannot preempt PyTorch. The single worker
    # serializes the next request behind any native call still finishing.
    future = asyncio.ensure_future(work)
    try:
        done, _ = await asyncio.wait(
            (future, reader, stopped),
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if reader in done:
            reader.result()
            raise WebSocketDisconnect()
        if stopped in done:
            raise WebSocketDisconnect()
        if not done:
            raise TimeoutError()
        return future.result()
    finally:
        future.cancel()
        await asyncio.gather(future, return_exceptions=True)


@app.websocket("/ws/{mode}/{key}")
async def stream(ws: WebSocket, mode: str, key: str):
    if ws.headers.get("origin") not in origins:
        return await close_socket(ws, 1008)
    await ws.accept()
    overlay = ws.query_params.get("overlay") == "1"
    handshake = ws.query_params.get("events") == "1"
    s = sessions.get(key)
    error = None
    if not s or s.state != "ready":
        error = "Session expired or already used. Start a new analysis."
    elif mode != ("monitor" if s.path else "webcam"):
        error = "Video source does not match the session."
    elif any(
        v.state == "running" and not v.stopped.is_set() for v in sessions.values()
    ):
        error = "Another stream is active. Stop it before starting a new analysis."
    if error:
        with suppress(WebSocketDisconnect, RuntimeError, OSError):
            await ws.send_json(dict(error=error))
        return await close_socket(ws, 1008, "Session rejected")

    s.state = "running"
    cap = None
    end = "stopped"
    stage = "model initialization"
    loop = asyncio.get_running_loop()
    worker = app.state.worker
    queue = asyncio.Queue(maxsize=1 if overlay and not s.path else 2)
    reader = asyncio.create_task(receive_frames(ws, s, queue, overlay and not s.path))
    stopped = asyncio.create_task(s.stopped.wait())
    try:
        if handshake:
            await ws.send_json({"event": "model_loading"})
        model = await wait_active(
            loop.run_in_executor(worker, initialize, s.config, key),
            reader,
            stopped,
            120,
        )
        video_fps = 30.0
        if s.path:
            stage = "opening video"
            cap = await run(cv2.VideoCapture, str(s.path))
            if not cap.isOpened():
                raise ValueError("Could not reopen uploaded video.")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps > 0:
                video_fps = fps
        if s.stopped.is_set() or reader.done():
            return
        if handshake:
            await ws.send_json(
                {"event": "model_ready", "device": getattr(model, "device", "cpu")}
            )
        while not s.stopped.is_set():
            stage = "waiting for a frame"
            ctrl, raw = await wait_active(queue.get(), reader, stopped, 45)
            if ctrl.get("done"):
                end = "finished"
                await ws.send_json(dict(done=True))
                break
            target = float(ctrl["t"]) if "t" in ctrl else None
            stage = "frame processing"
            result = await wait_active(
                loop.run_in_executor(
                    worker, step, s, model, cap, raw, overlay, target, video_fps
                ),
                reader,
                stopped,
                120,
            )
            if result is None:
                end = "finished"
                await ws.send_json(dict(done=True))
                break
            jpeg, data = result
            await ws.send_json(data)
            if jpeg is not None:
                await ws.send_bytes(jpeg)
    except WebSocketDisconnect:
        event("Session %s stopped during %s", key, stage)
    except Exception as exc:
        end = "error"
        log.exception(
            "%s Session %s failed during %s",
            datetime.now(timezone.utc).isoformat(),
            key,
            stage,
        )
        if isinstance(exc, TimeoutError):
            detail = f"Timed out during {stage}."
        elif (
            isinstance(exc, (ValueError, FileNotFoundError))
            and stage == "model initialization"
        ):
            detail = f"Model initialization failed for {s.config.model}: {exc}"
        elif isinstance(exc, ValueError):
            detail = str(exc)
        else:
            detail = f"Failed during {stage} ({type(exc).__name__}). See server logs for session {key[:8]}."
        with suppress(WebSocketDisconnect, RuntimeError, OSError):
            await ws.send_json(dict(error=detail, stage=stage))
    finally:
        s.state = end
        s.stamp = time.monotonic()
        s.stopped.set()
        reader.cancel()
        stopped.cancel()
        with CancelScope(shield=True):
            await asyncio.gather(reader, stopped, return_exceptions=True)
            # Never release a decoder while a native frame read is in flight.
            if cap is not None:
                await loop.run_in_executor(worker, cap.release)
            s.clean()
            await close_socket(ws, 1011 if end == "error" else 1000, end)
