# Reading the counts

The processor downscales the longest frame edge to at most 960 pixels. Ultralytics applies the selected inference size, confidence filter and COCO class 0. ByteTrack matches detections over time with persistent state. Higher confidence thresholds can discard weak boxes needed to recover occluded tracks. Visible counts use boxes with IDs. A drawn box without an ID is excluded from counting.

A track center must move from one stable side of the line to the other. The dead band extends 1.8% of the frame dimension each way. Down or right normally means entry. A return crossing counts as an exit. After more than 30 frames without an observation the previous side is discarded. The last 12 center positions form each trail. ID swaps, camera motion and long occlusions can cause errors. Unique tracks are session-local identifiers, with no identity recognition.

The square grid uses 0–1 centers for low, 2–3 moderate, 4–6 high and 7 or more critical. Empty cells contribute to low. These are illustrative image counts, with no calibration or safety thresholds. A 160 by 90 accumulator records one sample per track per processed frame. Gaussian smoothing and normalization against the hottest location produce the heat overlay. Stationary people accumulate heat. Comparisons depend on sampling rate, perspective and duration.
