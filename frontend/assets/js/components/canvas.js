// The photo with its overlays: empty tiles, labelled gaps (dashed blue), the model's gaps
// (solid orange) with their confidence.

import { cssVar, hideTip, showTip } from "../utils/dom.js";
import { GRID, key } from "../utils/format.js";

function fit(bitmap, maxW, maxH) {
  const ratio = bitmap.width / bitmap.height;
  let w = maxW;
  let h = w / ratio;
  if (h > maxH) [h, w] = [maxH, maxH * ratio];
  return [Math.floor(w), Math.floor(h)];
}

function strokeBox(ctx, [x1, y1, x2, y2], w, h, stroke, dash) {
  const rect = [x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h];
  ctx.setLineDash(dash);
  ctx.lineWidth = 4; // dark halo keeps the line visible on light and dark shelves
  ctx.strokeStyle = "rgba(0, 0, 0, 0.55)";
  ctx.strokeRect(...rect);
  ctx.lineWidth = 2;
  ctx.strokeStyle = stroke;
  ctx.strokeRect(...rect);
  ctx.setLineDash([]);
}

function confChip(ctx, box, w, h) {
  const text = box[4].toFixed(2);
  ctx.font = "600 11px system-ui, -apple-system, 'Segoe UI', sans-serif";
  const tw = ctx.measureText(text).width + 8;
  if (tw + 4 > (box[2] - box[0]) * w || 20 > (box[3] - box[1]) * h) return; // too small: tooltip only
  const x = box[0] * w + 2;
  const y = box[1] * h + 2;
  ctx.fillStyle = "rgba(0, 0, 0, 0.72)";
  ctx.fillRect(x, y, tw, 16);
  ctx.fillStyle = "#fff";
  ctx.fillText(text, x + 4, y + 12);
}

/** Draws photo + overlays; returns the drawn size and the boxes at `conf`. */
export function draw(canvas, bitmap, result, conf, show, maxW, maxH) {
  const [w, h] = fit(bitmap, maxW, maxH);
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.drawImage(bitmap, 0, 0, w, h);

  const pred = cssVar("--pred");
  if (show.tiles) {
    const tiles = result.tiles[key(conf)];
    const tw = w / GRID;
    const th = h / GRID;
    ctx.fillStyle = pred;
    ctx.globalAlpha = 0.38;
    for (let i = 0; i < tiles.length; i++) {
      if (tiles[i] !== "1") continue;
      const r = Math.floor(i / GRID);
      const c = i % GRID;
      ctx.fillRect(c * tw + 1, r * th + 1, tw - 2, th - 2); // 2px gap between tiles
    }
    ctx.globalAlpha = 1;
  }
  if (show.truth && result.truth) {
    for (const b of result.truth.boxes) strokeBox(ctx, b, w, h, cssVar("--truth"), [6, 4]);
  }
  const boxes = result.boxes.filter((b) => b[4] >= conf);
  if (show.boxes) {
    for (const b of boxes) strokeBox(ctx, b, w, h, pred, []);
    if (show.chips) for (const b of boxes) confChip(ctx, b, w, h);
  }
  return { w, h, boxes };
}

/** Pointer tooltip for the innermost box under the cursor. */
export function boxTooltip(canvas, getShown, enabled) {
  canvas.addEventListener("pointermove", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const px = ev.clientX - rect.left;
    const py = ev.clientY - rect.top;
    const hits = getShown().filter(({ box: b, w, h }) =>
      px >= b[0] * w - 4 && px <= b[2] * w + 4 && py >= b[1] * h - 4 && py <= b[3] * h + 4);
    if (!enabled() || !hits.length) { hideTip(); return; }
    const area = ({ box: b }) => (b[2] - b[0]) * (b[3] - b[1]);
    const { box: b } = hits.reduce((a, c) => (area(c) < area(a) ? c : a));
    showTip(ev.clientX, ev.clientY, `${b[4].toFixed(2)} confidence`, [
      `gap, ${Math.round((b[2] - b[0]) * 100)}% × ${Math.round((b[3] - b[1]) * 100)}% of the photo`,
    ]);
  });
  canvas.addEventListener("pointerleave", hideTip);
}
