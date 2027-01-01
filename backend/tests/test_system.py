import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from app.pipeline import Analytics, Settings

origin = {"origin": "http://localhost:5173"}


class Fake:
    def __init__(self, c):
        pass

    def process(self, img, c, s, render=True, skipped=0):
        row = s.update([(1, 0.5, 0.2)], c)
        row.update(s.measure(5, 10, track_ms=1.0, encode_ms=0.0 if not render else 2.0, skipped=skipped))
        if not render:
            row["boxes"] = [[1, 0.1, 0.1, 0.4, 0.8, 0.9]]
        s.history.append(row)
        jpeg = cv2.imencode(".jpg", img)[1].tobytes() if render else None
        return jpeg, row


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "Detector", Fake)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    assert client.get("/api/health").json()["ok"]
    assert client.get("/api/video/missing/status").status_code == 404
    key = client.post("/api/webcam").json()["id"]
    assert (
        client.post("/api/model/configure/" + key, json={"confidence": 2}).status_code
        == 422
    )
    assert (
        client.post(
            "/api/model/configure/" + key, json={"model": "../untrusted"}
        ).status_code
        == 422
    )


@pytest.mark.parametrize(
    "name,data,status",
    [
        ("x.exe", b"abc", 415),
        ("x.mov", b"bad", 422),
        ("x.avi", b"RIFFbad", 422),
        ("x.mkv", b"123456789", 413),
    ],
)
def test_upload(client, monkeypatch, name, data, status):
    monkeypatch.setattr(main, "limit", 8)
    assert (
        client.post("/api/video/upload", files={"file": (name, data)}).status_code
        == status
    )


def test_counter():
    s = Analytics()
    for y in [0.2, 0.49, 0.51, 0.7, 0.8, 0.2]:
        d = s.update([(2, 0.3, y)], Settings())
    assert (d["entries"], d["exits"], d["unique"]) == (1, 1, 1)
    for _ in range(31):
        s.update([], Settings())
    assert s.update([(2, 0.3, 0.9)], Settings())["entries"] == 1
    assert Analytics().update([(2, 0.3, 0.9)], Settings())["entries"] == 0


def test_density_heat():
    s = Analytics()
    c = Settings(grid=2, heat=0.7, density=True)
    d = s.update([(i, 0.3, 0.4) for i in range(8)], c)
    assert d["distribution"] == [3, 0, 0, 1] and s.heat.sum() == 8
    img = np.zeros((90, 160, 3), np.uint8)
    s.draw(img, c, d)
    assert img.any()


def test_timing():
    s = Analytics()
    for ms in [4, 6]:
        s.update([], Settings())
        d = s.measure(ms, 20)
    assert (d["fps"], d["minMs"], d["maxMs"], d["avgMs"]) == (50, 4, 6, 5)


def test_camera(client):
    key = client.post("/api/webcam").json()["id"]
    with client.websocket_connect("/ws/webcam/" + key, headers=origin) as ws:
        frame = cv2.imencode(".jpg", np.zeros((60, 80, 3), np.uint8))[1].tobytes()
        for i in range(2):
            ws.send_bytes(frame)
            assert ws.receive_json()["frame"] == i + 1
            assert ws.receive_bytes().startswith(b"\xff\xd8")
            client.post("/api/analytics/" + key + "/reset")
        assert main.get(key).stats.heat.sum() == 1
        ws.send_bytes(b"invalid")
        assert "error" in ws.receive_json()
    assert len(client.get("/api/analytics/" + key + "/history").json()) == 2


def test_video(client, tmp_path):
    path = tmp_path / "test.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    out.write(np.zeros((64, 64, 3), np.uint8))
    out.release()
    key = client.post(
        "/api/video/upload", files={"file": ("../../v.avi", path.read_bytes())}
    ).json()["id"]
    temp = main.get(key).path
    with client.websocket_connect("/ws/monitor/" + key, headers=origin) as ws:
        ws.send_bytes(b"")
        assert ws.receive_json()["unique"] == 1
        ws.receive_bytes()
        ws.send_bytes(b"")
        assert ws.receive_json()["done"]
    assert client.get("/api/benchmark/" + key).json()["metrics"]["fps"] == 100
    assert not temp.exists()


def test_modes_and_overlay_monitor(client, tmp_path):
    path = tmp_path / "multi.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    for _ in range(10):
        out.write(np.zeros((64, 64, 3), np.uint8))
    out.release()
    key = client.post(
        "/api/video/upload", files={"file": ("multi.avi", path.read_bytes())}
    ).json()["id"]
    cfg = client.post(
        "/api/model/configure/" + key, json={"mode": "performance", "size": 320}
    )
    assert cfg.status_code == 200
    assert cfg.json()["mode"] == "performance"
    with client.websocket_connect("/ws/monitor/" + key + "?overlay=1", headers=origin) as ws:
        ws.send_text('{"t": 0.0}')
        d1 = ws.receive_json()
        assert "boxes" in d1 and d1["encodeMs"] == 0.0
        ws.send_text('{"t": 0.5}')
        d2 = ws.receive_json()
        assert d2["skipped"] > 0
        ws.send_text('{"done": true}')
        assert ws.receive_json()["done"]


def test_overlay_webcam(client):
    key = client.post("/api/webcam").json()["id"]
    with client.websocket_connect("/ws/webcam/" + key + "?overlay=1", headers=origin) as ws:
        frame = cv2.imencode(".jpg", np.zeros((60, 80, 3), np.uint8))[1].tobytes()
        ws.send_bytes(frame)
        d = ws.receive_json()
        assert d["frame"] == 1 and "boxes" in d
        ws.send_text('{"stop": true}')


def test_occupancy_invariant():
    # 1. Exit before entry: netFlow is -1, estimated occupancy stays >= 0
    s = Analytics()
    c = Settings(initialOccupancy=0)
    s.update([(1, 0.5, 0.6)], c)
    d = s.update([(1, 0.5, 0.4)], c)
    assert (d["entries"], d["exits"], d["netFlow"], d["occupancy"]) == (0, 1, -1, 0)

    # 2. Entry before exit & multiple crossings (3 entries, 6 exits -> netFlow=-3, occupancy=0)
    s2 = Analytics()
    for pid in range(1, 4):
        s2.update([(pid, 0.5, 0.4)], c)
        s2.update([(pid, 0.5, 0.6)], c)
    for pid in range(10, 16):
        s2.update([(pid, 0.5, 0.6)], c)
        d2 = s2.update([(pid, 0.5, 0.4)], c)
    assert (d2["entries"], d2["exits"], d2["netFlow"], d2["occupancy"]) == (3, 6, -3, 0)

    # 3. Nonzero initial occupancy (5 + 3 - 6 = 2)
    s3 = Analytics()
    c3 = Settings(initialOccupancy=5, size=768)
    for pid in range(1, 4):
        s3.update([(pid, 0.5, 0.4)], c3)
        s3.update([(pid, 0.5, 0.6)], c3)
    for pid in range(10, 16):
        s3.update([(pid, 0.5, 0.6)], c3)
        d3 = s3.update([(pid, 0.5, 0.4)], c3)
    assert (d3["entries"], d3["exits"], d3["netFlow"], d3["occupancy"]) == (3, 6, -3, 2)

    # 4. Reverse flow (y: 0.4 -> 0.6 becomes exit instead of entry)
    s4 = Analytics()
    c4 = Settings(reverse=True)
    s4.update([(1, 0.5, 0.4)], c4)
    d4 = s4.update([(1, 0.5, 0.6)], c4)
    assert (d4["entries"], d4["exits"], d4["netFlow"], d4["occupancy"]) == (0, 1, -1, 0)

    # 5. Vertical counting-line orientation (x: 0.4 -> 0.6 is entry)
    s5 = Analytics()
    c5 = Settings(axis="vertical")
    s5.update([(1, 0.4, 0.5)], c5)
    d5 = s5.update([(1, 0.6, 0.5)], c5)
    assert (d5["entries"], d5["exits"], d5["netFlow"], d5["occupancy"]) == (1, 0, 1, 1)


def test_occluded_tracks_tracking():
    s = Analytics()
    c = Settings()
    d1 = s.update([(1, 0.3, 0.3), (2, 0.7, 0.3)], c)
    assert d1["occludedTracks"] == 0
    # Track 2 disappears temporarily (occluded)
    d2 = s.update([(1, 0.3, 0.35)], c)
    assert d2["occludedTracks"] == 1
    # Track 2 reappears
    d3 = s.update([(1, 0.3, 0.4), (2, 0.7, 0.35)], c)
    assert d3["occludedTracks"] == 0


def test_diagnostics_and_tiled_settings(client):
    key = client.post("/api/webcam").json()["id"]
    res = client.post(
        "/api/model/configure/" + key,
        json={"model": "yolo11s", "debug": True, "tiled": True, "size": 960},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["debug"] is True and body["tiled"] is True and body["size"] == 960


def test_configure_regression(client):
    key = client.post("/api/webcam").json()["id"]

    # 1. tiled=false and debug=false
    r1 = client.post(
        "/api/model/configure/" + key, json={"tiled": False, "debug": False}
    )
    assert r1.status_code == 200
    assert r1.json()["tiled"] is False and r1.json()["debug"] is False

    # 2. tiled=true and debug=true
    r2 = client.post(
        "/api/model/configure/" + key, json={"tiled": True, "debug": True}
    )
    assert r2.status_code == 200
    assert r2.json()["tiled"] is True and r2.json()["debug"] is True

    # 3. Missing optional fields use defaults (accuracy, 640, debug=True, tiled=False)
    r3 = client.post("/api/model/configure/" + key, json={})
    assert r3.status_code == 200
    d = r3.json()
    assert (d["tiled"], d["debug"], d["mode"], d["size"], d["initialOccupancy"]) == (
        False,
        True,
        "accuracy",
        640,
        0,
    )

    # 4. Invalid configuration values (out of range & unknown extra field)
    assert (
        client.post(
            "/api/model/configure/" + key, json={"confidence": 1.5}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/model/configure/" + key, json={"unknown_field": True}
        ).status_code
        == 422
    )

    # 5. Invalid session ID
    assert (
        client.post(
            "/api/model/configure/nonexistent_session_id", json={"tiled": False}
        ).status_code
        == 404
    )

    # 6. Correct HTTP method (POST allowed, GET returns 405)
    assert client.get("/api/model/configure/" + key).status_code == 405

    # 7. Exact frontend defaults payload compatibility
    frontend_payload = {
        "confidence": 0.10,
        "mode": "accuracy",
        "size": 640,
        "device": "cpu",
        "model": "yolo11n",
        "line": 0.5,
        "axis": "horizontal",
        "reverse": False,
        "initialOccupancy": 0,
        "grid": 4,
        "heat": 0,
        "density": False,
        "tiled": False,
        "debug": True,
    }
    r7 = client.post("/api/model/configure/" + key, json=frontend_payload)
    assert r7.status_code == 200
    assert r7.json() == frontend_payload

    # 8. Manually switching to balanced or performance still works
    for m, sz in (("balanced", 416), ("performance", 320)):
        rm = client.post("/api/model/configure/" + key, json={"mode": m, "size": sz})
        assert rm.status_code == 200
        assert rm.json()["mode"] == m and rm.json()["size"] == sz


def test_default_confidence_010(client):
    # 1. Fresh configuration defaults to accuracy, 640px, confidence 0.10, debug=True
    s_default = Settings()
    assert s_default.confidence == pytest.approx(0.10)
    assert (s_default.mode, s_default.size, s_default.debug, s_default.tiled) == (
        "accuracy",
        640,
        True,
        False,
    )

    key = client.post("/api/webcam").json()["id"]
    r_def = client.post("/api/model/configure/" + key, json={})
    assert r_def.status_code == 200
    assert r_def.json()["confidence"] == pytest.approx(0.10)

    # 3. Custom confidence values can still be selected
    r_custom = client.post("/api/model/configure/" + key, json={"confidence": 0.55})
    assert r_custom.status_code == 200
    assert r_custom.json()["confidence"] == pytest.approx(0.55)

    # 4 & 5. Confidence 0.10 works with debug=false/true and tiled=false/true
    for dbg in (False, True):
        for tld in (False, True):
            r = client.post(
                "/api/model/configure/" + key,
                json={"confidence": 0.10, "debug": dbg, "tiled": tld},
            )
            assert r.status_code == 200
            body = r.json()
            assert body["confidence"] == pytest.approx(0.10)
            assert body["debug"] is dbg and body["tiled"] is tld


def test_session_lifecycle_and_recovery(client, monkeypatch):
    # 1. Stop followed by a new session
    k1 = client.post("/api/webcam").json()["id"]
    assert client.post(f"/api/video/{k1}/stop").status_code == 200
    assert main.get(k1).state == "stopped"

    # 2. Cleanup after WebSocket disconnection allows immediate new session
    k2 = client.post("/api/webcam").json()["id"]
    with client.websocket_connect(f"/ws/webcam/{k2}?overlay=1", headers=origin) as ws:
        frame = cv2.imencode(".jpg", np.zeros((60, 80, 3), np.uint8))[1].tobytes()
        ws.send_bytes(frame)
        assert ws.receive_json()["frame"] == 1
    assert main.get(k2).state == "stopped"

    k3 = client.post("/api/webcam").json()["id"]
    with client.websocket_connect(f"/ws/webcam/{k3}?overlay=1", headers=origin) as ws:
        ws.send_bytes(frame)
        assert ws.receive_json()["frame"] == 1

    # 3. Genuine concurrent-session rejection while another stream is active
    main.sessions[k3].state = "running"
    main.sessions[k3].stop = False
    main.sessions[k3].last_seen = main.time.monotonic()
    k4 = client.post("/api/webcam").json()["id"]
    with client.websocket_connect(f"/ws/webcam/{k4}", headers=origin) as ws:
        err = ws.receive_json()["error"]
        assert "Another stream is currently running" in err

    # 4. Stale session (>60s idle) is force-stopped so new session is not blocked
    main.sessions[k3].last_seen = main.time.monotonic() - 120
    k5 = client.post("/api/webcam").json()["id"]
    with client.websocket_connect(f"/ws/webcam/{k5}?overlay=1", headers=origin) as ws:
        ws.send_bytes(frame)
        assert ws.receive_json()["frame"] == 1
        ws.send_text('{"stop": true}')
    main.sessions[k3].state = "stopped"

    # 5. Cleanup after Detector initialization failure
    class BrokenDetector:
        def __init__(self, c):
            raise RuntimeError("Model init failed")

    monkeypatch.setattr(main, "Detector", BrokenDetector)
    k_fail = client.post("/api/webcam").json()["id"]
    with client.websocket_connect(f"/ws/webcam/{k_fail}", headers=origin) as ws:
        assert "error" in ws.receive_json()
    assert main.get(k_fail).state == "error"


def test_disconnect_during_init_and_inference(client, monkeypatch, tmp_path):
    import time as _t

    class SlowInitDetector:
        def __init__(self, c):
            _t.sleep(0.15)

        def process(self, img, c, s, render=True, skipped=0):
            _t.sleep(0.1)
            row = s.update([(1, 0.5, 0.2)], c)
            row.update(s.measure(5, 10, skipped=skipped))
            s.history.append(row)
            return None, row

    monkeypatch.setattr(main, "Detector", SlowInitDetector)

    # 1. Client disconnects during model initialization
    k1 = client.post("/api/webcam").json()["id"]
    with client.websocket_connect(f"/ws/webcam/{k1}?overlay=1", headers=origin):
        pass
    assert main.get(k1).state == "stopped"

    # 2. Client disconnects during inference; next session is not blocked
    path = tmp_path / "clip.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    out.write(np.zeros((64, 64, 3), np.uint8))
    out.write(np.zeros((64, 64, 3), np.uint8))
    out.release()
    k2 = client.post(
        "/api/video/upload", files={"file": ("clip.avi", path.read_bytes())}
    ).json()["id"]
    temp_path = main.get(k2).path
    with client.websocket_connect(f"/ws/monitor/{k2}?overlay=1", headers=origin) as ws:
        ws.send_text('{"t": 0.0}')
        assert ws.receive_json()["frame"] == 1
    assert main.get(k2).state == "stopped"
    assert not temp_path.exists()

    # 3. Subsequent session succeeds cleanly
    k3 = client.post("/api/webcam").json()["id"]
    with client.websocket_connect(f"/ws/webcam/{k3}?overlay=1", headers=origin) as ws:
        frame = cv2.imencode(".jpg", np.zeros((60, 80, 3), np.uint8))[1].tobytes()
        ws.send_bytes(frame)
        assert ws.receive_json()["frame"] == 1
        ws.send_text('{"stop": true}')


def test_stop_during_init_and_cleanup_once(client, monkeypatch, tmp_path):
    import time as _t

    clean_calls = []
    orig_clean = main.Session.clean

    def tracked_clean(self):
        if self.path is not None:
            clean_calls.append(str(self.path))
        orig_clean(self)

    class SlowInitDetector:
        def __init__(self, c):
            _t.sleep(0.2)

        def process(self, img, c, s, render=True, skipped=0):
            return None, s.update([], c)

    monkeypatch.setattr(main.Session, "clean", tracked_clean)
    monkeypatch.setattr(main, "Detector", SlowInitDetector)

    path = tmp_path / "stop_init.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    out.write(np.zeros((64, 64, 3), np.uint8))
    out.release()

    key = client.post(
        "/api/video/upload", files={"file": ("stop_init.avi", path.read_bytes())}
    ).json()["id"]
    with client.websocket_connect(f"/ws/monitor/{key}?overlay=1", headers=origin):
        assert client.post(f"/api/video/{key}/stop").status_code == 200
    for _ in range(20):
        if main.get(key).state == "stopped":
            break
        _t.sleep(0.05)
    assert main.get(key).state == "stopped"
    # Temp file unlinked exactly once (idempotent clean)
    assert len(clean_calls) == 1
