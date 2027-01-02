// Responsive client-side 2D canvas overlay renderer for decoupled video playback
const GRID_COLORS = [
  "rgba(42, 215, 125, 0.26)",
  "rgba(240, 220, 20, 0.28)",
  "rgba(255, 114, 10, 0.32)",
  "rgba(255, 30, 55, 0.36)",
];

let heatCanvas = null;

function turboColor(v) {
  const t = v / 255;
  const r = Math.min(255, Math.max(0, Math.round(255 * Math.min(1, Math.max(0, t * 2.2 - 0.3)))));
  const g = Math.min(255, Math.max(0, Math.round(255 * Math.sin(t * Math.PI))));
  const b = Math.min(255, Math.max(0, Math.round(255 * Math.max(0, 1 - t * 2.1))));
  return [r, g, b];
}

export function computeContentRect(displayW, displayH, videoW, videoH) {
  if (!videoW || !videoH || !displayW || !displayH) {
    return { ox: 0, oy: 0, cw: displayW || 0, ch: displayH || 0 };
  }
  const videoAR = videoW / videoH;
  const boxAR = displayW / displayH;
  if (Math.abs(videoAR - boxAR) < 0.01) {
    return { ox: 0, oy: 0, cw: displayW, ch: displayH };
  }
  if (videoAR > boxAR) {
    const ch = displayW / videoAR;
    return { ox: 0, oy: (displayH - ch) / 2, cw: displayW, ch };
  }
  const cw = displayH * videoAR;
  return { ox: (displayW - cw) / 2, oy: 0, cw, ch: displayH };
}

export function syncCanvasSize(canvas, video) {
  if (!canvas || !video) return { displayW: 0, displayH: 0, dpr: 1 };
  const rect = video.getBoundingClientRect();
  const displayW = rect.width;
  const displayH = rect.height;
  const dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
  const targetW = Math.max(1, Math.round(displayW * dpr));
  const targetH = Math.max(1, Math.round(displayH * dpr));
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  return { displayW, displayH, dpr };
}

export function drawOverlay(canvas, data, config, options = {}) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = options.dpr || 1;
  const displayW = options.displayW || canvas.width / dpr;
  const displayH = options.displayH || canvas.height / dpr;
  if (!displayW || !displayH) return;

  const stale = Boolean(options.stale);
  const { ox, oy, cw, ch } = computeContentRect(
    displayW,
    displayH,
    options.videoW || 0,
    options.videoH || 0,
  );

  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, displayW, displayH);

  // Counting line
  ctx.strokeStyle = "rgba(68, 175, 255, 0.92)";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  if (config.axis === "horizontal") {
    const y = oy + Math.round(config.line * ch);
    ctx.moveTo(ox, y);
    ctx.lineTo(ox + cw, y);
  } else {
    const x = ox + Math.round(config.line * cw);
    ctx.moveTo(x, oy);
    ctx.lineTo(x, oy + ch);
  }
  ctx.stroke();

  if (!data || stale) {
    ctx.restore();
    return;
  }

  // Heatmap overlay (80x45 grid)
  if (config.heat > 0 && data.heatGrid && data.heatGrid.length === 80 * 45) {
    if (!heatCanvas) {
      heatCanvas = document.createElement("canvas");
      heatCanvas.width = 80;
      heatCanvas.height = 45;
    }
    const hctx = heatCanvas.getContext("2d");
    const imgData = hctx.createImageData(80, 45);
    const px = imgData.data;
    const grid = data.heatGrid;
    for (let i = 0; i < grid.length; i++) {
      const val = grid[i];
      if (val < 4) {
        px[i * 4 + 3] = 0;
        continue;
      }
      const [r, g, b] = turboColor(val);
      px[i * 4] = r;
      px[i * 4 + 1] = g;
      px[i * 4 + 2] = b;
      px[i * 4 + 3] = Math.round(val * config.heat);
    }
    hctx.putImageData(imgData, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(heatCanvas, ox, oy, cw, ch);
    ctx.restore();
  }

  // Density grid overlay
  if (config.density && data.cells) {
    const rows = data.cells.length;
    const cols = rows ? data.cells[0].length : config.grid;
    ctx.save();
    ctx.font = "600 13px Inter, Segoe UI, sans-serif";
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const n = data.cells[i][j];
        const x = ox + (j * cw) / cols;
        const y = oy + (i * ch) / rows;
        const cellW = cw / cols;
        const cellH = ch / rows;
        const level = n < 2 ? 0 : n < 4 ? 1 : n < 7 ? 2 : 3;
        ctx.fillStyle = GRID_COLORS[level];
        ctx.fillRect(x, y, cellW, cellH);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(String(n), x + 6, y + 18);
      }
    }
    ctx.restore();
  }

  // Motion trails
  if (data.trails && data.trails.length) {
    ctx.save();
    ctx.strokeStyle = "rgba(95, 194, 255, 0.88)";
    ctx.lineWidth = 2.2;
    for (const trail of data.trails) {
      if (trail.length < 2) continue;
      ctx.beginPath();
      ctx.moveTo(ox + trail[0][0] * cw, oy + trail[0][1] * ch);
      for (let i = 1; i < trail.length; i++) {
        ctx.lineTo(ox + trail[i][0] * cw, oy + trail[i][1] * ch);
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  // Optional debug raw YOLO detections (faint dashed amber boxes)
  if (config.debug && data.rawBoxes && data.rawBoxes.length) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "rgba(255, 194, 95, 0.7)";
    for (const [x1, y1, x2, y2] of data.rawBoxes) {
      ctx.strokeRect(
        ox + x1 * cw,
        oy + y1 * ch,
        Math.max(2, (x2 - x1) * cw),
        Math.max(2, (y2 - y1) * ch),
      );
    }
    ctx.restore();
  }

  // Bounding boxes + readable Tracking ID labels
  if (data.boxes && data.boxes.length) {
    const boxLineWidth = displayW < 500 ? 2 : 2.5;
    const fontSize = displayW < 500 ? 12 : 14;
    const padX = 6;
    const padY = 4;
    const labelH = fontSize + padY * 2;

    ctx.save();
    ctx.font = `700 ${fontSize}px Inter, Segoe UI, sans-serif`;
    ctx.textBaseline = "middle";

    for (const [id, x1, y1, x2, y2, conf] of data.boxes) {
      const bx = ox + x1 * cw;
      const by = oy + y1 * ch;
      const bw = Math.max(2, (x2 - x1) * cw);
      const bh = Math.max(2, (y2 - y1) * ch);

      ctx.lineWidth = boxLineWidth;
      ctx.strokeStyle = "#a4f63d";
      ctx.strokeRect(bx, by, bw, bh);

      const label =
        (id !== null && id !== undefined ? `ID: ${id} | ` : "Person | ") +
        `${Math.round(conf * 100)}%`;
      const textW = ctx.measureText(label).width;
      const labelW = textW + padX * 2;

      // Clamp label inside video container; place inside top of box if near top edge
      const lx = Math.min(Math.max(ox + 2, bx), Math.max(ox + 2, ox + cw - labelW - 2));
      const ly = by - labelH - 2 >= oy + 2 ? by - labelH - 2 : Math.min(oy + ch - labelH - 2, by + 2);

      ctx.fillStyle = "rgba(8, 15, 29, 0.86)";
      ctx.fillRect(lx, ly, labelW, labelH);
      ctx.fillStyle = "#a4f63d";
      ctx.fillText(label, lx + padX, ly + labelH / 2);
    }
    ctx.restore();
  }

  ctx.restore();
}
