import asyncio
from threading import Event

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import main, weights


def test_missing_or_corrupt_never_fetches(tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "ROOT", tmp_path)
    monkeypatch.setattr(
        weights, "urlopen", lambda *a, **k: pytest.fail("unexpected download")
    )
    with pytest.raises(FileNotFoundError):
        weights.checkpoint("yolo11n")
    (tmp_path / "yolo11n.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        weights.checkpoint("yolo11n")


def test_disconnect_and_immediate_retry(monkeypatch):
    entered, release = Event(), Event()
    calls = []

    def slow(config):
        calls.append(config)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        return object()

    monkeypatch.setattr(main, "Detector", slow)
    with TestClient(main.app) as client:

        def session():
            key = client.post("/api/webcam").json()["id"]
            return key, client.websocket_connect(
                "/ws/webcam/" + key + "?events=1", headers={"origin": main.origins[0]}
            )

        key, first = session()
        try:
            with first as ws:
                assert ws.receive_json()["event"] == "model_loading"
                assert entered.wait(3)
                _, busy = session()
                with busy as other:
                    assert "Another stream" in other.receive_json()["error"]
                ws.close()
            assert main.get(key).state == "stopped"
            _, second = session()
            with second as retry:
                assert retry.receive_json()["event"] == "model_loading"
                assert len(calls) == 1
                release.set()
                assert retry.receive_json()["event"] == "model_ready"
                retry.send_json({"done": True})
                assert retry.receive_json()["done"]
            assert len(calls) == 2
        finally:
            release.set()


def test_failure_is_actionable(monkeypatch, caplog):
    def missing(config):
        raise FileNotFoundError("yolo11n.pt missing")

    monkeypatch.setattr(main, "Detector", missing)
    with TestClient(main.app) as client:
        key = client.post("/api/webcam").json()["id"]
        with client.websocket_connect(
            "/ws/webcam/" + key + "?events=1", headers={"origin": main.origins[0]}
        ) as ws:
            assert ws.receive_json()["event"] == "model_loading"
            result = ws.receive_json()
            assert result["stage"] == "model initialization"
            assert "yolo11n.pt missing" in result["error"]
        assert main.get(key).state == "error"
        assert key in caplog.text


def test_close_after_disconnect():
    class Closed:
        async def close(self, **kwargs):
            raise WebSocketDisconnect(1006)

    asyncio.run(main.close_socket(Closed()))


def test_timeout_cancels_waiter():
    async def check():
        waiter = asyncio.create_task(asyncio.sleep(60))
        reader = asyncio.create_task(asyncio.sleep(60))
        stop = asyncio.create_task(asyncio.sleep(60))
        try:
            with pytest.raises(TimeoutError):
                await main.wait_active(waiter, reader, stop, 0.01)
            assert waiter.cancelled()
        finally:
            reader.cancel()
            stop.cancel()
            await asyncio.gather(reader, stop, return_exceptions=True)

    asyncio.run(check())
