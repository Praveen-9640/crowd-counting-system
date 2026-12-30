# Benchmark protocol

Use a fixed clip, identical overlay settings and the same power profile. Download weights before comparison. Run each configuration three times, record frame counts and compare the median run. Vary one setting per experiment. Try 320, 416 and 640 first. Confirm the actual device in Recent sessions because acceleration can fall back to CPU.

| Field | Measurement |
|---|---|
| latency, minMs, avgMs, maxMs | Ultralytics inference milliseconds for the latest frame and run extrema and mean |
| frameMs | Mean server processing time from decoded image through resizing, prediction, tracking, overlays and JPEG encoding |
| fps | Processed frames divided by accumulated server processing seconds |
| roundTrip | Browser time from preparing the request to drawing its response, including transport and decoding |
| cpu, ram | Host utilization samples from psutil. The comparison table uses the latest sample |

The first request can include model loading in roundTrip. Processor startup and warm-up may affect the first frame. Server FPS excludes network, video decoding and chart rendering. Browser roundTrip excludes camera sensor latency, upload of the original file and final display refresh. CPU readings can initially be zero. Intel GPU utilization is not measured. Chart x axes use processed frame numbers. Measure count accuracy on annotated footage alongside speed.
