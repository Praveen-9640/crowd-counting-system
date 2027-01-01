import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Users,
  ArrowDownLeft,
  ArrowUpRight,
  Activity,
  Clock,
  ChartNoAxesCombined,
  ScanLine,
  LayoutGrid,
  Video,
  Upload,
  Settings,
  Play,
  Square,
  Monitor,
  Flame,
} from "lucide-react";
import { api, base, upload } from "./api";
import { Chart, Density } from "./Charts";
import { drawOverlay, syncCanvasSize } from "./overlay";
import { UploadOverlay } from "./UploadOverlay";
import "./style.css";

const MODES = {
  performance: {
    label: "Performance",
    size: 320,
    minIntervalMs: 90,
    camWidth: 480,
    camQuality: 0.65,
    desc: "320px · Fast CPU · Smart skip",
  },
  balanced: {
    label: "Balanced (Recommended)",
    size: 416,
    minIntervalMs: 30,
    camWidth: 640,
    camQuality: 0.72,
    desc: "416px · Balanced · Moderate skip",
  },
  accuracy: {
    label: "Accuracy",
    size: 640,
    minIntervalMs: 0,
    camWidth: 800,
    camQuality: 0.8,
    desc: "640px · High detail · Full frames",
  },
};

const defaults = {
  confidence: 0.1,
  mode: "accuracy",
  size: 640,
  device: "cpu",
  model: "yolo11n",
  line: 0.5,
  axis: "horizontal",
  reverse: false,
  initialOccupancy: 0,
  grid: 4,
  heat: 0,
  density: false,
  tiled: false,
  debug: true,
};

const cards = [
  ["Visible", "current", Users],
  ["Entries", "entries", ArrowDownLeft],
  ["Exits", "exits", ArrowUpRight],
  ["Peak visible", "peak", ChartNoAxesCombined],
  ["Mean inference FPS", "fps", Activity],
  ["Inference · ms", "latency", Clock],
];

function App() {
  const [online, connect] = useState(null),
    [system, report] = useState({}),
    [config, set] = useState(defaults),
    [file, select] = useState(null),
    [preview, url] = useState(""),
    [camera, mode] = useState(false),
    [busy, lock] = useState(false),
    [status, label] = useState("Idle"),
    [error, warn] = useState(""),
    [rows, plot] = useState([]),
    [runs, save] = useState([]),
    [frame, show] = useState(""),
    [playbackFps, setPlaybackFps] = useState(0),
    [videoPaused, setVideoPaused] = useState(false),
    [uploadState, setUploadState] = useState(null);

  const active = useRef(),
    video = useRef(),
    input = useRef(),
    image = useRef(),
    overlayCanvas = useRef(),
    videoError = useRef(false),
    overlayState = useRef({ data: null, stamp: 0 });

  const m = rows.at(-1) || {};

  function clearCanvases() {
    for (const ref of [overlayCanvas, image]) {
      const c = ref.current;
      if (c) c.getContext("2d")?.clearRect(0, 0, c.width, c.height);
    }
  }

  function finish(s, message = "Stopped", err = "") {
    if (!s || active.current !== s) return;
    active.current = null;
    if (s.rafId) cancelAnimationFrame(s.rafId);
    if (s.timerId) clearTimeout(s.timerId);
    s.resizeObserver?.disconnect();
    s.req?.abort();
    if (s.socket) {
      s.socket.onclose = null;
      if (s.socket.readyState <= 1) s.socket.close();
    }
    s.stream?.getTracks().forEach((t) => t.stop());
    if (video.current) {
      if (camera || s.camera) video.current.srcObject = null;
      else video.current.pause();
    }
    if (s.id && message !== "Finished")
      api("video/" + s.id + "/stop", {}).catch(() => {});
    if (s.pendingRows?.length) {
      const batch = s.pendingRows.splice(0);
      plot((prev) => [...prev, ...batch].slice(-120));
    }
    if (s.last)
      save((prev) =>
        [
          {
            ...s.last,
            ...s.config,
            device: s.last.device,
            source: s.name,
            status: message,
          },
          ...prev,
        ].slice(0, 12),
      );
    setPlaybackFps(0);
    setVideoPaused(false);
    setUploadState(null);
    lock(false);
    label(message);
    warn(err);
  }

  async function checkBackend(alive = () => true) {
    try {
      const h = await api("health");
      if (alive()) connect(h);
      const info = await api("system/info");
      if (alive()) report(info);
    } catch {
      if (alive()) connect(false);
    }
  }

  useEffect(() => {
    let alive = true;
    const isAlive = () => alive;
    checkBackend(isAlive);
    // Poll every 15s only when idle and tab is visible to avoid saturating 0.1 vCPU
    const timer = setInterval(() => {
      if (!active.current && !document.hidden) checkBackend(isAlive);
    }, 15000);
    const leave = () => finish(active.current);
    window.addEventListener("pagehide", leave);
    return () => {
      alive = false;
      clearInterval(timer);
      leave();
      window.removeEventListener("pagehide", leave);
    };
  }, []);

  useEffect(() => {
    videoError.current = false;
    const link = file ? URL.createObjectURL(file) : "";
    url(link);
    return () => URL.revokeObjectURL(link);
  }, [file]);

  function choose(f) {
    if (!f || busy) return;
    select(null);
    warn("");
    show("");
    plot([]);
    mode(false);
    label("Idle");
    if (!/\.(mp4|mov|avi|mkv)$/i.test(f.name))
      return warn("Select MP4, AVI, MOV or MKV.");
    if (f.size > online?.maxBytes) return warn("File exceeds server limit.");
    select(f);
  }

  async function start() {
    if (active.current) return;
    const runConfig = { ...config };
    const modeCfg = MODES[runConfig.mode] || MODES.balanced;
    const s = (active.current = {
      config: runConfig,
      camera,
      name: camera ? "Webcam" : file.name,
      pendingRows: [],
      lastUiFlush: 0,
    });
    const live = () => s === active.current;
    const fail = (e) => finish(s, "Error", e.message || "Connection lost");
    overlayState.current = { data: null, stamp: 0 };
    clearCanvases();
    if (!camera && video.current) {
      video.current.pause();
      video.current.currentTime = 0;
    }
    lock(true);
    warn("");
    plot([]);
    show("");
    setPlaybackFps(0);
    setUploadState(camera ? null : { phase: "uploading", percent: 0 });
    label(camera ? "Opening camera" : "Uploading");

    try {
      const capCanvas = document.createElement("canvas");
      const capCtx = capCanvas.getContext("2d");

      if (camera) {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: modeCfg.camWidth },
            height: { ideal: Math.round((modeCfg.camWidth * 9) / 16) },
          },
          audio: false,
        });
        if (!live()) return stream.getTracks().forEach((t) => t.stop());
        s.stream = stream;
        video.current.srcObject = stream;
        await video.current.play();
        stream.getVideoTracks()[0].onended = () =>
          fail(Error("Camera disconnected"));
      }
      if (!live()) return;

      const result = camera
        ? await api("webcam", {})
        : await upload(
            file,
            (txt, pct) => {
              if (!live()) return;
              label(txt);
              if (pct >= 100) {
                setUploadState({
                  phase: "preparing",
                  text: "Upload complete. Preparing video...",
                });
              } else if (typeof pct === "number") {
                setUploadState({ phase: "uploading", percent: pct });
              }
            },
            s,
          );
      s.id = result.id;
      if (!live()) return api("video/" + s.id + "/stop", {});
      label("Connecting…");
      if (!camera) {
        setUploadState({
          phase: "preparing",
          text: "Connecting to monitoring session...",
        });
      }
      await api("model/configure/" + s.id, runConfig);
      if (!live()) return;

      const useOverlay = camera || !videoError.current;
      label("Initializing model…");
      if (!camera) {
        setUploadState({ phase: "preparing", text: "Initializing model..." });
      }

      const ws = (s.socket = new WebSocket(
        base.replace(/^http/, "ws") +
          "/ws/" +
          (camera ? "webcam" : "monitor") +
          "/" +
          s.id +
          (useOverlay ? "?overlay=1" : ""),
      ));

      // Native playback FPS + responsive resize + adaptive stale overlay guard loop
      let pbFrames = 0;
      let pbWindowStart = performance.now();
      let lastVideoTime = -1;

      function redrawCurrentOverlay(stale = false) {
        const ovCanvas = overlayCanvas.current;
        const v = video.current;
        if (!ovCanvas || !v) return;
        const { displayW, displayH, dpr } = syncCanvasSize(ovCanvas, v);
        if (!displayW || !displayH) return;
        drawOverlay(ovCanvas, overlayState.current.data, runConfig, {
          stale,
          displayW,
          displayH,
          dpr,
          videoW: v.videoWidth,
          videoH: v.videoHeight,
        });
      }

      if (
        useOverlay &&
        video.current &&
        typeof ResizeObserver !== "undefined"
      ) {
        const ro = (s.resizeObserver = new ResizeObserver(() => {
          if (live() && overlayState.current.data) redrawCurrentOverlay(false);
        }));
        ro.observe(video.current);
      }

      function startPlaybackLoop() {
        const v = video.current;
        if (!v || !useOverlay) return;
        const tick = () => {
          if (!live()) return;
          const now = performance.now();
          const pausedNow = !camera && v.paused && !v.ended;
          setVideoPaused((prev) => (prev === pausedNow ? prev : pausedNow));
          if (camera || (!v.paused && !v.ended)) {
            if (camera || v.currentTime !== lastVideoTime) {
              pbFrames++;
              lastVideoTime = v.currentTime;
            }
            if (now - pbWindowStart >= 500) {
              const fps = Math.round((pbFrames * 1000) / (now - pbWindowStart));
              setPlaybackFps(fps);
              pbFrames = 0;
              pbWindowStart = now;
            }
            // Adaptive stale-overlay expiration (4x inference time, clamped [900, 2500] ms)
            const ov = overlayState.current;
            const expireMs = Math.max(
              900,
              Math.min(2500, ((ov.data && ov.data.totalMs) || 200) * 4),
            );
            if (ov.data && now - ov.stamp > expireMs) {
              ov.data = null;
              redrawCurrentOverlay(true);
            }
          }
          s.rafId = requestAnimationFrame(tick);
        };
        s.rafId = requestAnimationFrame(tick);
      }

      function scheduleNext() {
        if (!live() || ws.readyState !== 1) return;
        const elapsed = performance.now() - (s.time || 0);
        const wait = Math.max(0, modeCfg.minIntervalMs - elapsed);
        if (wait > 0) {
          s.timerId = setTimeout(sendNext, wait);
        } else {
          sendNext();
        }
      }

      function sendNext() {
        if (!live() || ws.readyState !== 1) return;
        const v = video.current;
        if (!camera && useOverlay && v) {
          if (v.ended) {
            ws.send(JSON.stringify({ done: true }));
            return;
          }
          if (v.paused) {
            s.timerId = setTimeout(sendNext, 100);
            return;
          }
          s.time = performance.now();
          ws.send(JSON.stringify({ t: v.currentTime }));
          return;
        }
        s.time = performance.now();
        if (!camera) return ws.send(new Uint8Array(0));
        if (!v || !v.videoWidth) {
          s.timerId = setTimeout(sendNext, 50);
          return;
        }
        capCanvas.width = Math.min(modeCfg.camWidth, v.videoWidth);
        capCanvas.height = Math.max(
          1,
          Math.round((capCanvas.width * v.videoHeight) / v.videoWidth),
        );
        capCtx.drawImage(v, 0, 0, capCanvas.width, capCanvas.height);
        capCanvas.toBlob(
          (blob) => {
            if (live() && ws.readyState === 1)
              blob ? ws.send(blob) : fail(Error("Camera frame unavailable"));
          },
          "image/jpeg",
          modeCfg.camQuality,
        );
      }

      if (!camera && useOverlay && video.current) {
        video.current.currentTime = 0;
        video.current.onended = () => {
          if (live() && ws.readyState === 1) {
            ws.send(JSON.stringify({ done: true }));
          }
        };
      }

      ws.onopen = async () => {
        if (!live()) return;
        if (useOverlay) {
          show("overlay");
          startPlaybackLoop();
        }
        if (!camera && useOverlay && video.current) {
          // Request frame 0 first; start native playback once model is ready
          s.time = performance.now();
          s.awaitingFirstFrame = true;
          setUploadState({
            phase: "preparing",
            text: "Preparing first frame...",
          });
          ws.send(JSON.stringify({ t: 0 }));
        } else {
          sendNext();
        }
      };

      ws.onclose = (ev) => {
        if (live())
          fail(
            Error(
              `Stream closed unexpectedly (code ${ev?.code || 1006}). Backend may be waking from sleep, out of memory, or unreachable.`,
            ),
          );
      };

      ws.onmessage = async (e) => {
        if (!live()) return;
        try {
          if (typeof e.data === "string") {
            const data = JSON.parse(e.data);
            if (data.error) return fail(Error(data.error));
            if (data.done) return finish(s, "Finished");
            if (data.status === "loading_model") return;
            setUploadState((prev) => (prev ? null : prev));
            if (s.awaitingFirstFrame) {
              s.awaitingFirstFrame = false;
              if (!camera && useOverlay && video.current) {
                try {
                  await video.current.play();
                } catch {
                  // Autoplay fallback
                }
              }
            }

            if (useOverlay) {
              const now = performance.now();
              const ovCanvas = overlayCanvas.current;
              const v = video.current;
              if (ovCanvas && v && v.videoWidth) {
                const { displayW, displayH, dpr } = syncCanvasSize(ovCanvas, v);
                overlayState.current = { data, stamp: now };
                drawOverlay(ovCanvas, data, runConfig, {
                  stale: false,
                  displayW,
                  displayH,
                  dpr,
                  videoW: v.videoWidth,
                  videoH: v.videoHeight,
                });
              }
              const point = (s.last = {
                ...data,
                roundTrip: Math.round(now - s.time),
              });
              s.pendingRows.push(point);
              if (now - s.lastUiFlush >= 250) {
                s.lastUiFlush = now;
                const batch = s.pendingRows.splice(0);
                plot((prev) => [...prev, ...batch].slice(-120));
                label("Processing");
              }
              scheduleNext();
            } else {
              s.pending = data;
            }
            return;
          }

          // Fallback JPEG binary path
          setUploadState((prev) => (prev ? null : prev));
          const bitmap = await createImageBitmap(e.data);
          if (!live()) {
            bitmap.close();
            return;
          }
          const el = image.current;
          if (el) {
            el.width = bitmap.width;
            el.height = bitmap.height;
            el.getContext("2d").drawImage(bitmap, 0, 0);
          }
          bitmap.close();

          const now = performance.now();
          const point = (s.last = {
            ...s.pending,
            roundTrip: Math.round(now - s.time),
          });
          show("ready");
          s.pendingRows.push(point);
          if (now - s.lastUiFlush >= 250) {
            s.lastUiFlush = now;
            const batch = s.pendingRows.splice(0);
            plot((prev) => [...prev, ...batch].slice(-120));
            label("Processing");
          }
          scheduleNext();
        } catch (err) {
          fail(err);
        }
      };
    } catch (e) {
      fail(e);
    }
  }

  function change(k, value) {
    if (k === "mode") {
      const mCfg = MODES[value] || MODES.balanced;
      set({ ...config, mode: value, size: mCfg.size });
    } else {
      set({ ...config, [k]: value });
    }
  }

  function options(k, title, values) {
    return (
      <label>
        {title}
        <select
          value={config[k]}
          onChange={(e) =>
            change(
              k,
              typeof config[k] === "number" ? +e.target.value : e.target.value,
            )
          }
        >
          {values.map((v) => (
            <option key={v} value={v}>
              {v}
            </option>
          ))}
        </select>
      </label>
    );
  }

  function slider(k, title, min, max) {
    return (
      <label>
        {title} · {Math.round(config[k] * 100)}%
        <input
          type="range"
          min={min}
          max={max}
          step=".01"
          value={config[k]}
          onChange={(e) => change(k, +e.target.value)}
        />
      </label>
    );
  }

  const activeMode = MODES[config.mode] || MODES.balanced;
  const hasCuda = Boolean(system.gpu);
  const actualDevice =
    m.device || (config.device !== "cpu" && !hasCuda ? "cpu" : config.device);
  const deviceLabel =
    config.device !== "cpu" && !hasCuda
      ? "CPU (fallback from " + config.device.toUpperCase() + ")"
      : actualDevice.toUpperCase();

  return (
    <div id="overview">
      <aside>
        <b>
          <ScanLine /> Flowline
        </b>
        {[
          ["overview", LayoutGrid, "Overview"],
          ["monitor", Monitor, "Monitor"],
          ["settings", Settings, "Settings"],
          ["analytics", ChartNoAxesCombined, "Analytics"],
          ["performance", Activity, "Performance"],
        ].map(([id, Icon, title]) => (
          <a key={id} href={"#" + id}>
            <Icon />
            {title}
          </a>
        ))}
      </aside>
      <main>
        <header>
          <div>
            <small>PROJECT 039 / VISION</small>
            <h1>Crowd monitoring</h1>
          </div>
          <div className="text-right">
            <span className={online ? "text-teal-300" : "text-orange-300"}>
              ●{" "}
              {online
                ? "Connected"
                : online === null
                  ? "Connecting"
                  : "Offline"}
            </span>
            {online === false && !busy && (
              <button
                className="ml-2 px-2 py-0.5 text-xs"
                onClick={() => {
                  connect(null);
                  checkBackend();
                }}
              >
                Retry
              </button>
            )}
            <p>{status}</p>
          </div>
        </header>
        <section className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3">
          {cards.map(([title, k, Icon]) => (
            <article key={k} title={title}>
              <Icon />
              <p>{title}</p>
              <strong>{m[k] ?? "—"}</strong>
            </article>
          ))}
        </section>
        <section
          id="monitor"
          className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_310px]"
        >
          <article>
            <header>
              <h3>Video monitor</h3>
              <small>
                {deviceLabel} / {config.model} · {activeMode.label} (
                {m.size || config.size}px
                {config.tiled ? " · 2x2 tiled" : ""})
              </small>
            </header>
            <div className="flex gap-2 my-3">
              <button
                disabled={busy}
                className={!camera ? "active" : ""}
                onClick={() => {
                  mode(false);
                  show("");
                  plot([]);
                  warn("");
                }}
              >
                <Upload />
                Upload video
              </button>
              <button
                disabled={busy}
                className={camera ? "active" : ""}
                onClick={() => {
                  mode(true);
                  show("");
                  plot([]);
                  warn("");
                }}
              >
                <Video />
                Webcam
              </button>
            </div>
            <input
              hidden
              ref={input}
              type="file"
              accept=".avi,.mp4,.mov,.mkv"
              onChange={(e) => {
                choose(e.target.files[0]);
                e.target.value = "";
              }}
            />
            <div
              className="stage"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                choose(e.dataTransfer.files[0]);
              }}
            >
              <canvas ref={image} hidden={frame !== "ready"} />
              {!frame && !camera && !file && (
                <button className="drop" onClick={() => input.current.click()}>
                  <Upload />
                  Drop a video here or browse
                  <small>
                    MP4 · MOV · AVI · MKV{" "}
                    {online && " / " + online.maxBytes / 1048576 + " MB"}
                  </small>
                </button>
              )}
              {camera && !busy && !frame && <p>Start to allow camera access</p>}
              <div
                className="overlay-wrap"
                hidden={frame === "ready" || (camera ? !busy : !preview)}
              >
                <video
                  key={camera ? "camera" : preview}
                  ref={video}
                  src={camera ? undefined : preview}
                  controls={!camera && !busy}
                  playsInline
                  muted
                  onError={() => {
                    if (!camera) {
                      videoError.current = true;
                      warn(
                        "Browser preview unavailable. Using server-rendered frames.",
                      );
                    }
                  }}
                />
                <canvas
                  ref={overlayCanvas}
                  className="overlay-layer"
                  hidden={frame !== "overlay"}
                />
              </div>
              <UploadOverlay state={uploadState} />
            </div>
            <div className="flex gap-2 flex-wrap items-center my-4">
              {busy ? (
                <button onClick={() => finish(active.current)}>
                  <Square />
                  Stop
                </button>
              ) : (
                <button
                  className="primary"
                  disabled={!online || (!camera && !file)}
                  onClick={start}
                >
                  <Play />
                  Start analysis
                </button>
              )}
              {!busy && !camera && file && (
                <button onClick={() => input.current.click()}>
                  Replace file
                </button>
              )}
              {busy && frame && (
                <button
                  onClick={() =>
                    api("analytics/" + active.current.id + "/reset", {}).catch(
                      (e) => warn(e.message),
                    )
                  }
                >
                  <Flame />
                  Reset heat
                </button>
              )}
              <small className="truncate">
                {camera ? "Browser camera" : file?.name}
              </small>
            </div>
            {error && (
              <p role="alert" className="text-orange-300">
                {error}
              </p>
            )}
            {m.note && <p>{m.note}</p>}
            {config.debug && m.diagnostics && (
              <div className="my-3 p-3 rounded border border-slate-700 bg-slate-900/70">
                <div className="grid grid-cols-3 md:grid-cols-5 gap-2">
                  {[
                    ["Raw YOLO", m.diagnostics.rawDetections],
                    ["Filtered", m.diagnostics.filteredDetections],
                    ["Below conf", m.diagnostics.outsideThreshold],
                    ["Active tracks", m.diagnostics.activeTracks],
                    ["Tracker rejected", m.diagnostics.rejectedDetections],
                    ["Occluded", m.diagnostics.occludedTracks],
                    ["Avg conf", m.diagnostics.avgConfidence + "%"],
                    ["Detect · ms", m.diagnostics.detectMs],
                    ["Track · ms", m.diagnostics.trackMs],
                  ].map(([t, val]) => (
                    <div key={t}>
                      <small>{t}</small>
                      <p className="text-white font-semibold m-0">{val}</p>
                    </div>
                  ))}
                </div>
                <small className="block mt-2">
                  Green solid: active ByteTrack IDs · Dashed amber: raw YOLO
                  candidates (distinguishes missed YOLO detections vs tracker
                  rejections).
                </small>
              </div>
            )}
            <div className="grid grid-cols-3 gap-2">
              {[
                ["Unique IDs", "unique"],
                ["Estimated occupancy", "occupancy"],
                ["Net flow", "netFlow"],
                ["Mean visible", "average"],
                ["Peak occupancy", "maxOccupancy"],
                ["Round trip · ms", "roundTrip"],
              ].map(([title, k]) => (
                <div key={k}>
                  <small>{title}</small>
                  <h3>{m[k] ?? "—"}</h3>
                </div>
              ))}
            </div>
          </article>
          <article id="settings">
            <h3>Analysis settings</h3>
            <small>Applies to the next session</small>
            <fieldset disabled={busy} className="grid grid-cols-2 gap-3 mt-4">
              <label className="col-span-2">
                Performance mode
                <select
                  value={config.mode}
                  onChange={(e) => change("mode", e.target.value)}
                >
                  {Object.entries(MODES).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v.label}
                    </option>
                  ))}
                </select>
                <small>{activeMode.desc}</small>
              </label>
              {options("model", "Detector", ["yolo11n", "yolo11s", "yolov8n"])}
              <label>
                Device
                <select
                  value={config.device}
                  onChange={(e) => change("device", e.target.value)}
                >
                  <option value="cpu">cpu</option>
                  <option value="cuda">
                    {hasCuda ? "cuda" : "cuda (unavailable -> cpu)"}
                  </option>
                  <option value="engine">
                    {hasCuda ? "engine" : "engine (unavailable -> cpu)"}
                  </option>
                </select>
              </label>
              {options("size", "Input size", [320, 416, 512, 640, 768, 960])}
              {options("grid", "Grid width", [2, 3, 4, 5, 6, 8, 10])}
              {slider("confidence", "Confidence", 0.1, 0.95)}
              {options("axis", "Line", ["horizontal", "vertical"])}
              {slider("line", "Line position", 0.05, 0.95)}
              {slider("heat", "Heat opacity", 0, 0.9)}
              <label>
                Initial occupancy
                <input
                  type="number"
                  min={0}
                  step={1}
                  value={config.initialOccupancy}
                  onChange={(e) =>
                    change(
                      "initialOccupancy",
                      Math.max(0, parseInt(e.target.value || "0", 10) || 0),
                    )
                  }
                  style={{
                    background: "#1b2942",
                    color: "#d9e3fb",
                    borderRadius: 7,
                    padding: "7px 8px",
                    marginTop: 5,
                    width: "100%",
                  }}
                />
              </label>
              {[
                ["density", "Show grid"],
                ["reverse", "Reverse flow"],
                ["tiled", "Tiled 2x2 (slow CPU)"],
                ["debug", "Debug diagnostics"],
              ].map(([k, lbl]) => (
                <label key={k}>
                  <input
                    type="checkbox"
                    checked={config[k]}
                    onChange={(e) => change(k, e.target.checked)}
                  />{" "}
                  {lbl}
                </label>
              ))}
            </fieldset>
            <p>
              Entry direction{" "}
              {config.axis === "horizontal"
                ? config.reverse
                  ? "↑"
                  : "↓"
                : config.reverse
                  ? "←"
                  : "→"}
            </p>
            <small>
              Estimated occupancy = max(0, Initial ({config.initialOccupancy}) +
              Entries − Exits). Net flow = Entries − Exits. Visible people
              counts everyone in-frame.
              {config.size >= 768 &&
                " High-detail size (≥768px) is slower on CPU."}
            </small>
          </article>
        </section>
        <section id="analytics" className="grid md:grid-cols-2 gap-4">
          <Chart title="Visible people" fields={["current"]} rows={rows} />
          <Chart title="Crossings" fields={["entries", "exits"]} rows={rows} />
          <Chart
            title="Occupancy & net flow"
            fields={["occupancy", "netFlow"]}
            rows={rows}
          />
          <Density values={m.distribution} />
        </section>
        <section id="performance" className="grid md:grid-cols-2 gap-4">
          <Chart
            title="Timing · ms"
            fields={["latency", "frameMs", "roundTrip"]}
            rows={rows}
          />
          <article>
            <h3>System & benchmark</h3>
            {[
              ["Performance mode", activeMode.label, ""],
              ["Inference resolution", m.size || config.size, " px"],
              ["Processing device", deviceLabel, ""],
              [
                "Video playback FPS",
                !busy ? "Stopped" : videoPaused ? "Paused" : playbackFps || "—",
                "",
              ],
              [
                "Current inference FPS",
                !busy ? "Stopped" : videoPaused ? "Paused" : m.instantFps,
                "",
              ],
              ["Average inference FPS", m.fps, ""],
              [
                "YOLO inference (latest / mean)",
                m.frame ? `${m.latency} / ${m.avgMs}` : null,
                " ms",
              ],
              ["Tracking latency", m.trackMs, " ms"],
              ["Frame encoding latency", m.encodeMs, " ms"],
              [
                "Total processing (latest / mean)",
                m.frame ? `${m.totalMs} / ${m.frameMs}` : null,
                " ms",
              ],
              [
                "Frames processed / skipped",
                m.frame ? `${m.frame} / ${m.skipped ?? 0}` : null,
                "",
              ],
              ["CPU", m.cpu ?? system.cpu, "%"],
              ["RAM", m.ram ?? system.ram, "%"],
              ["CUDA GPU", system.gpu || "None detected", ""],
            ].map(([k, v, u]) => (
              <p key={k} className="flex justify-between">
                {k}
                <span className="text-white">
                  {v ?? "—"}
                  {v != null && u}
                </span>
              </p>
            ))}
          </article>
        </section>
        <article className="overflow-auto">
          <h3>Recent sessions</h3>
          <small>Compare runs on the same clip · Times in milliseconds</small>
          {runs.length ? (
            <table>
              <thead>
                <tr>
                  {[
                    "Source",
                    "Status",
                    "Mode",
                    "Model",
                    "Device",
                    "Size",
                    "Conf.",
                    "Frames",
                    "Skipped",
                    "FPS",
                    "Mean infer",
                    "Frame",
                    "CPU %",
                    "RAM %",
                  ].map((k) => (
                    <th key={k}>{k}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {runs.map((r, i) => (
                  <tr key={i}>
                    {[
                      "source",
                      "status",
                      "mode",
                      "model",
                      "device",
                      "size",
                      "confidence",
                      "frame",
                      "skipped",
                      "fps",
                      "avgMs",
                      "frameMs",
                      "cpu",
                      "ram",
                    ].map((k) => (
                      <td key={k}>{r[k] ?? "—"}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p>Completed runs appear here until you reload.</p>
          )}
        </article>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
