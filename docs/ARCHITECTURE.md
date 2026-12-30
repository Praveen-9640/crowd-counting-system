# Runtime architecture

```mermaid
flowchart TD
    A[React dashboard] -->|Multipart upload| B[Temporary video]
    A -->|Camera JPEG| C[FastAPI socket]
    B --> D[OpenCV decoder]
    C --> D
    D --> E[YOLO person detection]
    E --> F[ByteTrack]
    F --> G[Analytics and overlays]
    G -->|JSON and JPEG| A
```

Each socket owns one detector and tracker. One active stream per process limits memory use and prevents concurrent changes to tracker ID allocation. Use one server process. CPU operations run in a worker thread. The client sends the next request after drawing the last result, avoiding a growing frame backlog.

The backend keeps up to 24 sessions. Completed sessions may be evicted at capacity. Inactive sessions expire after about 30 minutes. Temporary uploads use server-generated paths and are removed on completion, stop, expiry or graceful shutdown. A hard crash may leave temporary files. Camera JPEGs stay in memory. The browser keeps 120 chart points and 12 run summaries. The server keeps 600 recent samples and a set of all observed IDs for each retained run.
