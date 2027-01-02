import React from "react";
import { renderToStaticMarkup as render } from "react-dom/server";
import { expect, test, vi } from "vitest";
import { Chart, Density } from "./Charts";
import { api } from "./api";
import { computeContentRect, drawOverlay } from "./overlay";
test("empty chart has no invented data", () =>
  expect(render(<Chart fields={["fps"]} rows={[]} />)).toContain(
    "Waiting for frames",
  ));
test("grid proportions", () =>
  expect(render(<Density values={[2, 1, 1, 0]} />)).toContain("width:50%"));
test("API errors surface detail", async () => {
  vi.stubGlobal("fetch", async () => ({
    ok: false,
    json: async () => ({ detail: "Expired" }),
  }));
  await expect(api("health")).rejects.toThrow("Expired");
  vi.unstubAllGlobals();
});
test("content rect handles letterboxing and pillarboxing", () => {
  expect(computeContentRect(800, 600, 1920, 1080)).toEqual({
    ox: 0,
    oy: 75,
    cw: 800,
    ch: 450,
  });
  expect(computeContentRect(800, 450, 1920, 1080)).toEqual({
    ox: 0,
    oy: 0,
    cw: 800,
    ch: 450,
  });
});
test("overlay draws readable labels and clears when stale", () => {
  const calls = [];
  const ctx = {
    save: () => {},
    restore: () => {},
    setTransform: () => {},
    clearRect: () => {},
    beginPath: () => {},
    moveTo: () => {},
    lineTo: () => {},
    stroke: () => {},
    strokeRect: (...a) => calls.push(["strokeRect", ...a]),
    fillRect: (...a) => calls.push(["fillRect", ...a]),
    fillText: (...a) => calls.push(["fillText", ...a]),
    measureText: (t) => ({ width: t.length * 7 }),
  };
  const canvas = { width: 800, height: 450, getContext: () => ctx };
  const cfg = { axis: "horizontal", line: 0.5, heat: 0, density: false, grid: 4 };
  drawOverlay(
    canvas,
    { boxes: [[42, 0.1, 0.01, 0.3, 0.5, 0.88]] },
    cfg,
    { displayW: 800, displayH: 450, dpr: 1, videoW: 1920, videoH: 1080 },
  );
  const textCall = calls.find((c) => c[0] === "fillText");
  expect(textCall[1]).toBe("ID: 42 | 88%");
  expect(textCall[3]).toBeGreaterThanOrEqual(0);

  calls.length = 0;
  drawOverlay(
    canvas,
    { boxes: [[42, 0.1, 0.01, 0.3, 0.5, 0.88]] },
    cfg,
    { stale: true, displayW: 800, displayH: 450, dpr: 1 },
  );
  expect(calls.some((c) => c[0] === "strokeRect")).toBe(false);
});

test("portrait footage uses the full height of a landscape video panel", () => {
  expect(computeContentRect(800, 600, 360, 480)).toEqual({
    ox: 175, oy: 0, cw: 450, ch: 600,
  });
});
