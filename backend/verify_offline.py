"""Run from backend with prepared weights, or in the image with --network none."""

import gc
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["FLOWLINE_OFFLINE"] = "1"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"


_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def reject_network(name, args):
    if name == "socket.connect":
        addr = args[-1]
        if isinstance(addr, (str, bytes)):
            return
        if isinstance(addr, tuple) and addr and addr[0] in _LOOPBACK:
            return
        raise RuntimeError(f"Outbound network access attempted: {name} {addr!r}")
    if name == "socket.getaddrinfo":
        host = args[0] if args else None
        if host in _LOOPBACK or host is None:
            return
        raise RuntimeError(f"Outbound network access attempted: {name} {host!r}")


sys.addaudithook(reject_network)
import cv2
import psutil
import torch
from fastapi.testclient import TestClient
from ultralytics.utils import ASSETS

from app import main, pipeline
from app.weights import checkpoint


def verify():
    checkpoint("yolo11n")
    img = cv2.imread(str(ASSETS / "bus.jpg"))
    assert img is not None
    rss = []
    start = time.monotonic()
    origin = {"origin": main.origins[0]}
    with TemporaryDirectory() as folder, TestClient(main.app) as client:
        path = Path(folder) / "sample.avi"
        out = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (480, 640)
        )
        assert out.isOpened()
        for _ in range(3):
            out.write(cv2.resize(img, (480, 640)))
        out.release()
        uploads = {}
        for i in range(10):
            response = client.post(
                "/api/video/upload", files={"file": ("sample.avi", path.read_bytes())}
            )
            assert response.status_code == 201, response.text
            key = response.json()["id"]
            upload = main.get(key).path
            assert upload is not None and upload.is_file(), key
            uploads[key] = upload
            cfg = {"debug": i == 3, "tiled": i == 4, "size": 416 if i == 5 else 640}
            assert client.post("/api/model/configure/" + key, json=cfg).is_success
            with client.websocket_connect(
                "/ws/monitor/" + key + "?events=1&overlay=1", headers=origin
            ) as ws:
                assert ws.receive_json()["event"] == "model_loading"
                msg = ws.receive_json()
                assert msg.get("event") == "model_ready", msg
                if "FLOWLINE_THREADS" in os.environ:
                    assert torch.get_num_threads() == int(
                        os.environ["FLOWLINE_THREADS"]
                    )
                if i == 0:
                    model = pipeline.cache.value[0]
                assert model is pipeline.cache.value[0]
                for j in range(3):
                    ws.send_bytes(b"")
                    data = ws.receive_json()
                    assert data.get("frame") == j + 1 and data["current"] > 0, data
                    if j == 0:
                        ids = [box[0] for box in data["boxes"]]
                        assert min(ids) == 1 and len(ids) == data["unique"]
                        if i == 0:
                            baseline = ids
                        if i not in (4, 5):
                            assert ids == baseline
                ws.send_bytes(b"")
                assert ws.receive_json()["done"]
            assert main.get(key).state == "finished"
            assert not main.get(key).path.exists()
            gc.collect()
            rss.append(round(psutil.Process().memory_info().rss / 2**20, 1))
            print("Run", i + 1, "initial IDs", ids, "RSS MiB", rss[-1])

        # Inspect retained sessions before TestClient triggers lifespan shutdown.
        assert len(uploads) == 10, f"Expected 10 distinct sessions, got {len(uploads)}"
        for key, upload in uploads.items():
            session = main.get(key)
            assert session.state == "finished", (key, session.state)
            assert not upload.exists(), f"Upload still present: {upload}"
        running = [key for key, s in main.sessions.items() if s.state == "running"]
        assert not running, f"Sessions still running: {running}"
        print("Verified before shutdown: 10 finished, 10 uploads removed, 0 running")
    print("Elapsed", round(time.monotonic() - start, 2), "s")
    print("Same predictor, fresh IDs, no network. Final four RSS MiB", rss[-4:])


if __name__ == "__main__":
    verify()
