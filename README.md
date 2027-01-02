# Flowline · Crowd Counting and Object Tracking

Project 039 is a single-stream computer vision dashboard for Windows 11. Use a browser camera or a local video to measure visible tracks, directional crossings and relative crowd density. CPU inference is the default for an i5-1335U with 16 GB RAM. Iris Xe is not used for CUDA.

## Quick start

Extract the entire ZIP. Open PowerShell inside the folder containing this README. Install 64-bit Python 3.12 with pip and Node.js 24 with npm 11. Internet access is needed for packages and the first model download. No Docker, database or NVIDIA runtime is needed.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

The execution policy option applies to the launched process. Review the scripts before running. Setup creates a dedicated virtual environment, installs CPU PyTorch and dependencies, then installs and builds the UI. On later visits use only start.ps1. Open http://127.0.0.1:5173 and wait for Connected. Check http://127.0.0.1:8000/docs for interactive REST documentation. Stop the stream and press Ctrl+C in each server window to shut down.

## Manual installation and launch

From the extracted root in terminal A, create the environment, install packages and start FastAPI.

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --ws-max-size 2000000
```

From the extracted root in terminal B, install and launch React.

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1
```

Open http://127.0.0.1:5173. For custom settings copy each .env.example to .env in its own directory. Add --env-file .env to the manual Uvicorn command if using a backend .env. Restart both services after edits. Use comma-separated origins without trailing slashes or spaces.

## First session

1. Choose Upload video and drop or browse for an MP4, MOV, AVI or MKV up to 200 MiB by default. Preview depends on browser codec support. Server decoding uses OpenCV. Alternatively choose Webcam and grant permission when starting. The camera belongs to the browser.
2. Start with YOLO11n, CPU, size 416 and confidence 0.35. For slower machines try 320. Choose a horizontal or vertical line, set its percentage from the top or left and check the entry arrow. Reverse flow if required. Settings lock during processing.
3. Check Show grid for relative density. Raise heat opacity above zero to see historical centers. Start analysis. Local development fetches and verifies missing stock weights in backend/models on first use. Docker builds bundle verified weights. See [startup and offline checks](docs/MODEL_STARTUP.md). For offline operation place trusted yolo11n.pt or yolov8n.pt there ahead of time.
4. Inspect track IDs, scores, short paths and the blue line. Reset heat clears accumulated positions on the next frame. Stop releases the browser camera. Each new run starts with fresh counters and ByteTrack state. Uploaded files run as quickly as the processing loop permits.
5. Visible counts assigned tracks. Unique IDs can overcount people after occlusion. Net occupancy starts at zero, adds entries and subtracts exits with a floor of zero per frame. Use an initially empty room and a view covering the only doorway. Peak and mean are available separately for visible tracks and occupancy. Heat and grid values describe the image plane. No physical area is inferred.
6. Repeat the same video at several sizes or thresholds. Compare measured latency and FPS in Recent sessions. Refresh clears browser comparisons. See docs/PERFORMANCE.md for timing boundaries.

## Project map

| Location | Responsibility |
|---|---|
| backend/app/main.py | FastAPI, Uvicorn entry point, uploads, REST, WebSockets, session lifecycle |
| backend/app/pipeline.py | Pydantic settings, PyTorch, YOLO, ByteTrack, OpenCV, NumPy, measurements |
| backend/tests and backend/smoke.py | Offline tests and optional CPU inference check |
| frontend/src | React, Tailwind CSS, Recharts, Lucide, REST client and browser capture |
| frontend/package-lock.json | npm dependency versions for Vite |
| scripts | Windows installation and launch |
| docs | Architecture, API, counting, benchmarking, NVIDIA setup and test record |

## Tests

Run from the extracted root after setup. The smoke test downloads weights when necessary. The other tests use local fixtures.

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe smoke.py
cd ..\frontend
npm.cmd test
npm.cmd run build
```

## Troubleshooting

- Offline indicator or rejected socket — check /api/health, the VITE_API_URL and the exact browser origin in ORIGINS. Use one Uvicorn worker. Ports 8000 and 5173 must be free.
- Windows DLL load errors — confirm x64 Python, a working Microsoft Visual C++ x64 runtime and matched torch and torchvision wheels. Run the manual commands to keep startup errors visible.
- Camera blocked — allow camera access in Windows privacy settings and the browser. Close other camera apps. Use localhost, loopback or HTTPS.
- Model loading — allow time for first download. Check the server console and write permission on backend/models. Retry with trusted local weights if network access fails.
- Unsupported media — try an H.264 MP4. A browser preview failure can still allow server processing. A corrupt stream can terminate early.
- Busy session — close other streams. An in-flight model call must finish before another session can begin. A socket waiting for input expires after 45 seconds.

## Deployment and future work

Keep this unauthenticated demo on loopback. For a future deployment, build frontend/dist with VITE_API_URL pointing to an HTTPS API. A static host such as Vercel can serve the UI. Use a separate WebSocket-capable Python host with adequate compute, temporary disk, model storage and request timeouts. Set ORIGINS to your UI origin. Test with actual video before choosing hosting capacity. Free tiers may sleep, time out or lack RAM.

Before public use add authentication, authorization per session, rate and request limits before multipart parsing, isolated media decoding, retention controls and consent procedures. Move jobs and state to dedicated workers and shared storage for concurrent streams. Validate against hand-counted footage before operational decisions. Other extensions include calibrated zones, selectable GPU indices and persistent benchmark exports.

## References

- [Architecture](docs/ARCHITECTURE.md)
- [REST and WebSocket API](docs/API.md)
- [Tracking and counting](docs/AI_PIPELINE.md)
- [Benchmarks](docs/PERFORMANCE.md)
- [CUDA and TensorRT](docs/TENSORRT_SETUP.md)
- [Verification](docs/VERIFICATION.md)

The included project license is AGPL-3.0. Third-party packages and downloaded models retain their own terms. Review them before distribution or hosting.
