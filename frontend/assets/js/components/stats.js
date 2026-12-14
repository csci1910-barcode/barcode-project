// Stat tiles for the photo in view: empty share against the restock alert, gaps found, the
// labelled share and tile F1 (validation photos only), time per photo.

import { $, el } from "../utils/dom.js";
import { key, ones, pct, tileCounts } from "../utils/format.js";

const DEVICES = { mps: "Apple GPU (MPS)", cpu: "CPU", cuda: "NVIDIA GPU", 0: "NVIDIA GPU" };
export const deviceName = (device) => DEVICES[device] || device;

export function renderStats(result, conf, boxes, alert, device) {
  const tiles = result.tiles[key(conf)];
  const share = ones(tiles) / tiles.length;

  $("share").textContent = pct(share);
  $("meter-fill").style.width = `${Math.min(share / 0.5, 1) * 100}%`;
  $("meter-mark").style.left = `${(alert / 0.5) * 100}%`;
  $("mark-label").textContent = `alert at ${Math.round(alert * 100)}%`;

  const restock = share >= alert;
  const status = $("status");
  status.className = `status ${restock ? "critical" : "good"}`;
  status.replaceChildren(
    el("span", { className: "icon", attrs: { "aria-hidden": "true" } }, restock ? "!" : "✓"),
    el("span", {}, restock ? "Restock needed" : "Shelf OK"),
    el("span", { className: "why" },
      restock ? `empty share at or above ${Math.round(alert * 100)}%` : `below ${Math.round(alert * 100)}%`),
  );

  $("gaps").textContent = String(boxes.length);
  $("gaps-note").textContent = `boxes at confidence ≥ ${conf.toFixed(2)}`;
  $("ms").textContent = `${Math.round(result.ms)} ms`;
  $("device").textContent = `on ${deviceName(device)}`;

  if (!result.truth) {
    for (const id of ["truth-share", "img-f1"]) $(id).textContent = "–";
    for (const id of ["truth-note", "f1-note"]) $(id).textContent = "only for validation photos";
    return;
  }
  const truth = result.truth.tiles;
  const tshare = ones(truth) / truth.length;
  const diff = (share - tshare) * 100;
  $("truth-share").textContent = pct(tshare);
  $("truth-note").textContent = `model ${diff >= 0 ? "+" : "−"}${Math.abs(diff).toFixed(1)} points`;
  const { tp, fp, fn, f1 } = tileCounts(tiles, truth);
  $("img-f1").textContent = f1.toFixed(2);
  $("f1-note").textContent = tp + fn
    ? `${tp} of ${tp + fn} labelled empty tiles found, ${fp} extra`
    : `no labelled gaps; ${fp} tiles flagged`;
}
