# Local API

Use http://127.0.0.1:8000. Visit /docs for request schemas. Replace {id} with the id returned by a creation call. REST failures carry a detail field. Missing sessions return 404. Unsupported types return 415, oversized videos 413, invalid settings or undecodable media 422.

| Method | Path | Semantics |
|---|---|---|
| GET | /api/health | Readiness and maxBytes |
| GET | /api/system/info | Host CPU and RAM percentages and first CUDA GPU name |
| POST | /api/video/upload | Multipart file field, creates session with 201 |
| POST | /api/webcam | Create browser camera session with 201 |
| POST | /api/model/configure/{id} | Replace settings before processing, omitted keys take defaults |
| GET | /api/video/{id}/status | State, settings and latest measurements |
| GET | /api/analytics/{id} | Same snapshot |
| GET | /api/analytics/{id}/history | Recent frame metrics |
| GET | /api/benchmark/{id} | Snapshot with cumulative timing statistics |
| POST | /api/analytics/{id}/reset | Clear heat on next frame |
| POST | /api/video/{id}/stop | Request stop, close client socket too |

Example configuration

```json
{"model":"yolo11n","device":"cpu","size":416,"confidence":0.35,"grid":4,"density":true,"heat":0.55,"axis":"vertical","line":0.4,"reverse":false}
```

Opening the socket starts processing. Supply an allowed Origin. Use ws://127.0.0.1:8000/ws/monitor/{id} for files and send an empty binary message per frame. For /ws/webcam/{id} send a binary JPEG of at most 2,000,000 bytes. Wait for metrics JSON then one binary JPEG before requesting another frame. Terminal messages contain done or error and no image. Close to stop. A finished session cannot be reused.
