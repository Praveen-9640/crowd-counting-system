import gc
import logging
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Literal

import cv2
import numpy as np
import psutil
from pydantic import BaseModel, ConfigDict, Field

from .weights import ROOT, checkpoint

log = logging.getLogger("uvicorn.error")


def event(message, *args):
    log.info("%s " + message, datetime.now(timezone.utc).isoformat(), *args)


class ModelCache:
    """Access only from the single inference worker. Never cache a tracker."""

    def __init__(self):
        self.key = self.value = None

    def acquire(self, c, load):
        key = (c.model, c.device, c.size if c.device == "engine" else None)
        if self.key != key:
            self.value = self.key = None
            gc.collect()
            self.value = load(c)
            self.key = key
        return self.value


cache = ModelCache()


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Literal["yolo11n", "yolo11s", "yolov8n"] = "yolo11n"
    device: Literal["cpu", "cuda", "engine"] = "cpu"
    mode: Literal["performance", "balanced", "accuracy"] = "accuracy"
    size: Literal[320, 416, 512, 640, 768, 960] = 640
    confidence: float = Field(0.10, ge=0.1, le=0.95)
    grid: int = Field(4, ge=2, le=10)
    line: float = Field(0.5, ge=0.05, le=0.95)
    axis: Literal["horizontal", "vertical"] = "horizontal"
    reverse: bool = False
    initialOccupancy: int = Field(0, ge=0)
    heat: float = Field(0, ge=0, le=0.9)
    density: bool = False
    debug: bool = True
    tiled: bool = False


class Analytics:
    def __init__(self):
        self.seen = set()
        self.trails = {}
        self.net = self.max_net = self.total_net = 0
        self.sides = {}
        self.heat = np.zeros((90, 160), np.float32)
        self.entries = self.exits = self.peak = self.frames = self.total = 0
        self.skipped = 0
        self.history = deque(maxlen=600)
        self.infer = self.elapsed = self.high = self.low = 0.0

    def update(self, tracks, c):
        self.frames += 1
        delta = 0
        cells = np.zeros((c.grid, c.grid), int)
        for key, x, y in tracks:
            self.seen.add(key)
            cells[int(y * c.grid), int(x * c.grid)] += 1
            self.heat[int(y * 90), int(x * 160)] += 1
            d = (y if c.axis == "horizontal" else x) - c.line
            old, last = self.sides.get(key, (0, 0))
            if self.frames - last > 30:
                old = 0
                self.trails.pop(key, None)
            side = 1 if d > 0.018 else -1 if d < -0.018 else old
            if old and side != old:
                if (side > 0) != c.reverse:
                    self.entries += 1
                    delta += 1
                else:
                    self.exits += 1
                    delta -= 1
            self.sides[key] = (side, self.frames)
            self.trails.setdefault(key, deque(maxlen=12)).append((x, y))
        active_keys = {k for k, _, _ in tracks}
        occluded = sum(
            1
            for k, (_, last) in self.sides.items()
            if k not in active_keys and 0 < self.frames - last <= 30
        )
        net_flow = self.entries - self.exits
        self.net = max(0, c.initialOccupancy + net_flow)
        self.max_net = max(self.max_net, self.net)
        self.total_net += self.net
        if self.frames % 60 == 0:
            self.sides = {
                k: v for k, v in self.sides.items() if self.frames - v[1] <= 30
            }
            self.trails = {k: v for k, v in self.trails.items() if k in self.sides}
        n = len(tracks)
        self.total += n
        self.peak = max(self.peak, n)
        levels = np.digitize(cells, [2, 4, 7])
        return dict(
            current=n,
            unique=len(self.seen),
            entries=self.entries,
            exits=self.exits,
            netFlow=net_flow,
            occupancy=self.net,
            occludedTracks=occluded,
            maxOccupancy=self.max_net,
            avgOccupancy=round(self.total_net / self.frames, 2),
            peak=self.peak,
            average=round(self.total / self.frames, 2),
            cells=cells.tolist(),
            distribution=np.bincount(levels.flatten(), minlength=4).tolist(),
        )

    def measure(self, ms, total, track_ms=0.0, encode_ms=0.0, skipped=None):
        n = self.frames
        self.infer += ms
        self.elapsed += total
        self.high = max(ms, self.high)
        self.low = min(ms, self.low) if n > 1 else ms
        if skipped is not None:
            self.skipped = skipped
        out = {
            k: round(v, 2)
            for k, v in dict(
                frame=n,
                latency=ms,
                minMs=self.low,
                maxMs=self.high,
                avgMs=self.infer / n,
                frameMs=self.elapsed / n,
                totalMs=total,
                trackMs=track_ms,
                encodeMs=encode_ms,
                fps=1000 * n / max(self.elapsed, 0.001),
                instantFps=1000 / max(total, 0.001),
                cpu=psutil.cpu_percent(interval=None),
                ram=psutil.virtual_memory().percent,
            ).items()
        }
        out["skipped"] = self.skipped
        return out

    def draw(self, img, c, data):
        h, w = img.shape[:2]
        if c.heat:
            field = cv2.GaussianBlur(self.heat, (0, 0), 3)
            norm = (field / max(float(field.max()), 1e-8)).astype(np.float32)
            color_small = cv2.applyColorMap(
                (norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO
            )
            color = cv2.resize(color_small, (w, h), interpolation=cv2.INTER_LINEAR)
            alpha = cv2.resize(
                norm * np.float32(c.heat), (w, h), interpolation=cv2.INTER_LINEAR
            )
            img[:] = cv2.blendLinear(img, color, 1.0 - alpha, alpha)
        if c.density:
            layer = img.copy()
            for i, row in enumerate(data["cells"]):
                for j, n in enumerate(row):
                    x, y = j * w // c.grid, i * h // c.grid
                    color = [
                        (125, 215, 42),
                        (20, 220, 240),
                        (10, 114, 255),
                        (55, 30, 255),
                    ][int(np.digitize(n, [2, 4, 7]))]
                    cv2.rectangle(
                        layer,
                        (x, y),
                        ((j + 1) * w // c.grid, (i + 1) * h // c.grid),
                        color,
                        -1,
                    )
                    cv2.putText(
                        img, str(n), (x + 4, y + 16), 0, 0.45, (255, 255, 255), 1
                    )
            cv2.addWeighted(layer, 0.26, img, 0.74, 0, img)
        x, y = int(c.line * w), int(c.line * h)
        a, b = ((0, y), (w, y)) if c.axis == "horizontal" else ((x, 0), (x, h))
        cv2.line(img, a, b, (255, 175, 68), 2)


def gpu():
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


class Detector:
    def __init__(self, c):
        import torch
        import yaml
        from ultralytics.trackers.byte_tracker import BYTETracker

        self._torch = torch
        self.model, self.device, self.note = cache.acquire(c, self._load)
        params = yaml.safe_load(
            Path(__file__).with_name("bytetrack_crowd.yaml").read_text()
        )
        self._tracker = BYTETracker(SimpleNamespace(**params), frame_rate=30)
        self._tiled_tracker = None

    @staticmethod
    def _load(c):
        import torch
        from ultralytics import YOLO

        threads = int(os.getenv("FLOWLINE_THREADS", min(4, os.cpu_count() or 1)))
        from ultralytics.utils import torch_utils

        # Ultralytics 8.3.228 select_device resets torch threads on first predict.
        # This service has a single inference worker and one process-wide policy.
        torch_utils.NUM_THREADS = max(1, threads)
        torch.set_num_threads(torch_utils.NUM_THREADS)
        cv2.setNumThreads(1)
        device, note = "cpu", ""
        if c.device != "cpu":
            try:
                if not gpu():
                    raise RuntimeError("CUDA unavailable")
                if c.device == "engine":
                    import tensorrt  # noqa: F401

                    path = ROOT / f"{c.model}-{c.size}.engine"
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    model = YOLO(str(path), task="detect")
                    model.predict(
                        np.zeros((c.size, c.size, 3), np.uint8),
                        device=0,
                        imgsz=c.size,
                        verbose=False,
                    )
                    return model, "engine", ""
                device = "cuda"
            except Exception:
                log.warning("Acceleration unavailable, using CPU", exc_info=True)
                note = "Acceleration unavailable or incompatible. Using CPU."
        event("Checking %s weights", c.model)
        path = checkpoint(c.model, download=os.getenv("FLOWLINE_OFFLINE") != "1")
        event("Loading %s on %s", path.name, device)
        model = YOLO(str(path))
        # PT accepts dynamic input shapes. Warm once with a small tensor.
        event("Warm-up started for %s", c.model)
        with torch.inference_mode():
            model.predict(
                np.zeros((320, 320, 3), np.uint8),
                device="cpu" if device == "cpu" else 0,
                imgsz=320,
                verbose=False,
            )
        return model, device, note

    def _tiled_track(self, img, c):
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker

        if self._tiled_tracker is None:
            args = SimpleNamespace(
                track_high_thresh=0.15,
                track_low_thresh=0.05,
                new_track_thresh=0.12,
                track_buffer=60,
                match_thresh=0.88,
                fuse_score=True,
            )
            self._tiled_tracker = BYTETracker(args, frame_rate=30)

        h, w = img.shape[:2]
        tw, th = int(w * 0.58), int(h * 0.58)
        windows = [
            (0, 0, tw, th),
            (max(0, w - tw), 0, w, th),
            (0, max(0, h - th), tw, h),
            (max(0, w - tw), max(0, h - th), w, h),
        ]
        all_boxes = []
        all_scores = []
        infer_ms = 0.0
        post_ms = 0.0
        max_small_area = 0.05 * w * h
        with self._torch.inference_mode():
            # Full-frame pass for medium/large people (avoids splitting across tile seams)
            full_res = self.model.predict(
                img,
                classes=[0],
                conf=c.confidence,
                iou=0.70,
                max_det=150,
                imgsz=c.size,
                device="cpu" if self.device == "cpu" else 0,
                verbose=False,
                rect=self.device != "engine",
            )[0]
            infer_ms += float(full_res.speed.get("inference", 0.0))
            post_ms += float(full_res.speed.get("postprocess", 0.0))
            if len(full_res.boxes):
                b_cpu = full_res.boxes.cpu()
                for (bx1, by1, bx2, by2), conf in zip(
                    b_cpu.xyxy.tolist(), b_cpu.conf.tolist()
                ):
                    all_boxes.append([bx1, by1, bx2 - bx1, by2 - by1])
                    all_scores.append(float(conf))

            # 2x2 overlapping tiles contribute small/distant detections
            for x0, y0, x1, y1 in windows:
                crop = img[y0:y1, x0:x1]
                res = self.model.predict(
                    crop,
                    classes=[0],
                    conf=c.confidence,
                    iou=0.70,
                    max_det=100,
                    imgsz=c.size,
                    device="cpu" if self.device == "cpu" else 0,
                    verbose=False,
                    rect=self.device != "engine",
                )[0]
                infer_ms += float(res.speed.get("inference", 0.0))
                post_ms += float(res.speed.get("postprocess", 0.0))
                if len(res.boxes):
                    b_cpu = res.boxes.cpu()
                    for (bx1, by1, bx2, by2), conf in zip(
                        b_cpu.xyxy.tolist(), b_cpu.conf.tolist()
                    ):
                        bw, bh = bx2 - bx1, by2 - by1
                        if bw * bh <= max_small_area:
                            all_boxes.append([bx1 + x0, by1 + y0, bw, bh])
                            all_scores.append(float(conf))

        merged = []
        if all_boxes:
            keep = cv2.dnn.NMSBoxes(all_boxes, all_scores, c.confidence, 0.50)
            for idx in np.array(keep).flatten().tolist():
                x, y, bw, bh = all_boxes[idx]
                merged.append([x, y, x + bw, y + bh, all_scores[idx], 0.0])

        det_tensor = (
            self._torch.tensor(merged, dtype=self._torch.float32)
            if merged
            else self._torch.zeros((0, 6), dtype=self._torch.float32)
        )
        det_boxes = Boxes(det_tensor, (h, w))
        tracked = self._tiled_tracker.update(det_boxes.numpy(), img)
        xyxy_list = []
        xyxyn_list = []
        xywhn_list = []
        ids_list = []
        confs_list = []
        for row in tracked:
            x1, y1, x2, y2, tid, score = (
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                int(row[4]),
                float(row[5]),
            )
            xyxy_list.append([int(x1), int(y1), int(x2), int(y2)])
            xyxyn_list.append([x1 / w, y1 / h, x2 / w, y2 / h])
            xywhn_list.append(
                [((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h, (x2 - x1) / w, (y2 - y1) / h]
            )
            ids_list.append(tid)
            confs_list.append(score)
        return (
            infer_ms,
            post_ms,
            len(merged),
            xyxy_list,
            xyxyn_list,
            xywhn_list,
            ids_list,
            confs_list,
        )

    def process(self, img, c, stats, render=True, skipped=None):
        t = perf_counter()
        h, w = img.shape[:2]
        infer_size = c.size
        max_dim = max(1280, infer_size)
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(
                img,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            h, w = img.shape[:2]

        filtered_count = 0
        raw_boxes = None
        if c.tiled:
            (
                infer_ms,
                post_ms,
                filtered_count,
                xyxy,
                xyxyn,
                xywhn,
                ids_list,
                confs,
            ) = self._tiled_track(img, c)
        else:
            # Single-pass inference: when debug=True, predict once at 0.05 and filter in memory
            pred_conf = min(0.05, c.confidence) if c.debug else c.confidence
            with self._torch.inference_mode():
                result = self.model.predict(
                    img,
                    classes=[0],
                    conf=pred_conf,
                    iou=0.60,
                    max_det=200,
                    imgsz=infer_size,
                    device="cpu" if self.device == "cpu" else 0,
                    verbose=False,
                    rect=self.device != "engine",
                )[0]
            infer_ms = float(result.speed["inference"])
            post_ms = float(result.speed.get("postprocess", 0.0))
            raw_boxes = result.boxes.cpu()
            if len(raw_boxes):
                b_xyxy = raw_boxes.xyxy
                bw = b_xyxy[:, 2] - b_xyxy[:, 0]
                bh = b_xyxy[:, 3] - b_xyxy[:, 1]
                # Filter by user confidence and reject implausible tiny/flat noise fragments
                keep_mask = (raw_boxes.conf >= c.confidence) & (bw >= 6) & (bh >= 12) & (bw <= bh * 2.5)
                filt_boxes = raw_boxes[keep_mask]
            else:
                filt_boxes = raw_boxes
            filtered_count = len(filt_boxes)

            # YOLO.track installs persistent callbacks on the predictor. Keep
            # ByteTrack outside YOLO so debug predictions cannot advance it.
            track_start = perf_counter()
            tracked = self._tracker.update(filt_boxes.numpy(), img)
            post_ms += (perf_counter() - track_start) * 1000
            filt_xyxy = filt_boxes.xyxy.tolist() if filtered_count else []
            xyxy, xyxyn, xywhn, ids_list, confs = [], [], [], [], []
            for row in tracked:
                x1, y1, x2, y2, tid, score = map(float, row[:6])
                # Snap to exact YOLO detection box when index is valid (avoids Kalman lag on skipped frames)
                if len(row) > 7:
                    idx = int(row[7])
                    if 0 <= idx < filtered_count:
                        x1, y1, x2, y2 = filt_xyxy[idx]
                xyxy.append([int(x1), int(y1), int(x2), int(y2)])
                xyxyn.append([x1 / w, y1 / h, x2 / w, y2 / h])
                xywhn.append(
                    [
                        (x1 + x2) / (2 * w),
                        (y1 + y2) / (2 * h),
                        (x2 - x1) / w,
                        (y2 - y1) / h,
                    ]
                )
                ids_list.append(int(tid))
                confs.append(score)

        t_track0 = perf_counter()
        tracks = []
        if ids_list is not None:
            for key, (x, y, _, _) in zip(ids_list, xywhn):
                tracks.append(
                    (int(key), min(0.99999, max(0, x)), min(0.99999, max(0, y)))
                )
        data = stats.update(tracks, c)
        track_ms = (perf_counter() - t_track0) * 1000 + post_ms
        avg_conf = round(float(np.mean(confs)) * 100, 1) if confs else 0.0
        data["avgConfidence"] = avg_conf

        if c.debug:
            if raw_boxes is None:
                with self._torch.inference_mode():
                    raw_res = self.model.predict(
                        img,
                        classes=[0],
                        conf=0.05,
                        iou=0.60,
                        max_det=200,
                        imgsz=infer_size,
                        device="cpu" if self.device == "cpu" else 0,
                        verbose=False,
                        rect=self.device != "engine",
                    )[0]
                raw_boxes = raw_res.boxes.cpu()
            raw_confs = raw_boxes.conf.tolist() if len(raw_boxes) else []
            raw_xyxyn = raw_boxes.xyxyn.tolist() if len(raw_boxes) else []
            raw_n = len(raw_confs)
            filt_n = filtered_count if not c.tiled else max(
                sum(1 for sc in raw_confs if sc >= c.confidence), filtered_count
            )
            active_n = len(tracks)
            data["diagnostics"] = dict(
                rawDetections=raw_n,
                filteredDetections=filt_n,
                outsideThreshold=max(0, raw_n - filt_n),
                activeTracks=active_n,
                rejectedDetections=max(0, filt_n - active_n),
                occludedTracks=data["occludedTracks"],
                avgConfidence=avg_conf,
                detectMs=round(infer_ms, 2),
                trackMs=round(track_ms, 2),
            )
            if not render:
                data["rawBoxes"] = [
                    [
                        round(raw_xyxyn[i][0], 4),
                        round(raw_xyxyn[i][1], 4),
                        round(raw_xyxyn[i][2], 4),
                        round(raw_xyxyn[i][3], 4),
                        round(raw_confs[i], 3),
                    ]
                    for i in range(raw_n)
                    if raw_confs[i] >= 0.08
                ]

        encode_ms = 0.0
        jpeg = None
        if render:
            stats.draw(img, c, data)
            for key, _, _ in tracks:
                points = (np.array(stats.trails[key]) * [w, h]).astype(np.int32)
                cv2.polylines(img, [points], False, (255, 194, 95), 2)
            for i, (x, y, r, b) in enumerate(xyxy):
                label = (
                    f"ID: {int(ids_list[i])} | "
                    if ids_list is not None
                    else "Person | "
                ) + f"{confs[i]:.0%}"
                cv2.rectangle(img, (x, y), (r, b), (164, 246, 61), 3)
                cv2.putText(img, label, (x, max(20, y - 6)), 0, 0.55, (164, 246, 61), 2)
            te0 = perf_counter()
            jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[
                1
            ].tobytes()
            encode_ms = (perf_counter() - te0) * 1000
        else:
            # Lightweight normalized overlay payload for client-side canvas rendering
            data["boxes"] = [
                [
                    int(ids_list[i]) if ids_list is not None else None,
                    round(xyxyn[i][0], 4),
                    round(xyxyn[i][1], 4),
                    round(xyxyn[i][2], 4),
                    round(xyxyn[i][3], 4),
                    round(confs[i], 3),
                ]
                for i in range(len(xyxyn))
            ]
            data["trails"] = [
                [[round(px, 4), round(py, 4)] for px, py in stats.trails[key]]
                for key, _, _ in tracks
                if key in stats.trails and len(stats.trails[key]) > 1
            ]
            if c.heat:
                field = cv2.GaussianBlur(stats.heat, (0, 0), 3)
                fmax = max(float(field.max()), 1e-8)
                small = cv2.resize(
                    (field / fmax * 255).astype(np.uint8),
                    (80, 45),
                    interpolation=cv2.INTER_AREA,
                )
                data["heatGrid"] = small.flatten().tolist()
        data.update(
            stats.measure(
                infer_ms,
                (perf_counter() - t) * 1000,
                track_ms=track_ms,
                encode_ms=encode_ms,
                skipped=skipped,
            )
        )
        data.update(device=self.device, note=self.note, size=c.size, mode=c.mode)
        # Keep history lightweight (exclude per-frame geometry/heatmap arrays)
        stats.history.append(
            {
                k: v
                for k, v in data.items()
                if k not in ("boxes", "trails", "heatGrid", "rawBoxes")
            }
        )
        return jpeg, data
