# Flowline startup and offline verification

Use one Uvicorn worker. Session ownership and the single cached predictor live in memory. The inference executor serializes model construction and prediction. A new stream creates fresh ByteTrack and analytics objects. Changing PT model or requested device replaces the cached predictor. TensorRT engines are additionally keyed by size. The CPU deployment uses one inference thread. The dashboard keeps Accuracy at 640 px and makes the extra debug detection pass opt-in.

## Weights

The image build fetches all three supported checkpoints from the Ultralytics v8.3.0 release and checks pinned SHA-256 values in backend/app/weights.py. Local models are excluded from the Docker context. The final image runs verification as the app user and requires the files in /app/backend/models. A failed download or mismatch fails the build. No checkpoint is stored in Git. Stock checkpoints only are supported by this manifest. A new official release requires reviewing the hashes.

For Windows development, run from backend after the usual setup. Fetching is optional if the required official weights already exist. The fetch command never replaces a mismatched checkpoint.

```powershell
.\.venv\Scripts\python.exe app\weights.py --fetch
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe verify_offline.py
```

The verification uses a short generated AVI with the Ultralytics bus sample. It denies outbound Python connections, runs ten sessions including debug and tiled modes, checks ID restarts, predictor identity, file cleanup and prints RSS. Session history retains up to 24 runs. This is a smoke test, not a long-term memory or accuracy guarantee.

## Image checks on a Docker host

From the repository root, build locally. No registry push or production configuration is required.

```powershell
docker build --progress=plain -t flowline:check .
docker run --rm --network none flowline:check python app/weights.py
docker run --rm --network none flowline:check python verify_offline.py
docker run --rm --network none --memory=512m --memory-swap=512m flowline:check python verify_offline.py
```

The last run tests a constrained container. The test harness and production workloads differ. Confirm the real workload stays within available RAM. If it fails, inspect exit status and memory before proceeding. Try Balanced at 416 px on a representative video and check accuracy before adopting a lower resolution.

## Protocol and rollout

Deploy the backend first after approval. The original client remains compatible without events. Updated clients add events=1 to the socket query string. They receive model_loading followed by model_ready after initialization and decoder opening. Only then does the updated client play video or send a frame. Failed initialization sends an error and stage. The 120 second initialization deadline also covers waiting for the worker. A separate 45 second idle timeout applies after readiness. A native inference call already in progress cannot be interrupted safely, so an immediate retry can wait behind it. A wedged native library may require operator intervention.

Use the session prefix, UTC timestamps, load duration and resident memory log to diagnose startup. Confirm the backend revision, playback, first detection, disconnect and retry on staging. Release the frontend only after readiness events are verified. If rolling back, restore the prior frontend before the prior backend.
