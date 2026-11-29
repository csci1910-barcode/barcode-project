// "All models on this photo": a small multiple per model (each at the confidence tuned for it on
// validation) and a table of the same per-photo measures, best per column marked.

import { predict } from "../api/client.js";
import { el } from "../utils/dom.js";
import { key, ones, pct, tileCounts } from "../utils/format.js";
import { draw } from "./canvas.js";

function photoTable(rows, hasTruth) {
  // the best value per column; "closest to labelled" where the photo has labels
  const best = {
    gaps: hasTruth ? Math.min(...rows.map((r) => Math.abs(r.gaps - r.labelled))) : null,
    share: hasTruth ? Math.min(...rows.map((r) => Math.abs(r.share - r.tshare))) : null,
    f1: hasTruth ? Math.max(...rows.map((r) => r.f1)) : null,
    ms: Math.min(...rows.map((r) => r.ms)),
  };
  const cell = (text, isBest) => el("td", { className: isBest ? "best" : "" }, `${isBest ? "★ " : ""}${text}`,
    isBest ? el("span", { className: "sr-only" }, " (best)") : null);
  const head = el("tr", {}, ...[["Model", ""], ["Gaps found", hasTruth ? "closest to labelled" : ""],
    ["Empty share", hasTruth ? "closest to labelled" : ""], ["Labelled share", ""],
    ["Tile F1, this photo", "↑ higher is better"], ["Time", "↓ lower is better"]]
    .map(([t, dir]) => el("th", { scope: "col" }, t, dir ? el("span", { className: "dir" }, dir) : null)));
  const body = rows.map((r) => el("tr", {}, el("th", { scope: "row" }, r.label),
    cell(`${r.gaps}${hasTruth ? ` (labelled ${r.labelled})` : ""}`, hasTruth && Math.abs(r.gaps - r.labelled) === best.gaps),
    cell(pct(r.share), hasTruth && Math.abs(r.share - r.tshare) === best.share),
    el("td", {}, hasTruth ? pct(r.tshare) : "–"),
    hasTruth ? cell(r.f1.toFixed(2), r.f1 === best.f1) : el("td", {}, "–"),
    cell(`${Math.round(r.ms)} ms`, r.ms === best.ms)));
  return el("div", { className: "table-wrap" }, el("table", { className: "matrix" },
    el("caption", {}, "The same measures for every model on this photo, each at its tuned confidence. "
      + "★ and bold: best in the column."),
    el("thead", {}, head), el("tbody", {}, ...body)));
}

export async function compareAll({ grid, tableHost, photo, models, selected, flags, onSelect, stillCurrent, stretch }) {
  const cards = models.map((m) => {
    const card = el("button", { type: "button", className: `mini${m.name === selected ? " selected" : ""}`,
      dataset: { model: m.name } }, el("strong", {}, m.label), el("canvas"),
    el("div", { className: "stats" }, "running…"));
    card.addEventListener("click", () => onSelect(m.name));
    return card;
  });
  grid.replaceChildren(...cards);
  tableHost.replaceChildren();

  const rows = [];
  let truth = null;
  for (const [i, m] of models.entries()) {
    const card = cards[i];
    try {
      const r = await predict(m.name, photo, stretch);
      if (!stillCurrent()) return;
      const { boxes } = draw(card.querySelector("canvas"), photo.bitmap, r, m.tuned_conf,
        { ...flags, tiles: false, chips: false }, card.clientWidth - 22, 240);
      const tiles = r.tiles[key(m.tuned_conf)];
      truth = r.truth;
      const row = { label: m.label, gaps: boxes.length, share: ones(tiles) / tiles.length, ms: r.ms };
      if (r.truth) {
        Object.assign(row, { labelled: r.truth.boxes.length, tshare: ones(r.truth.tiles) / r.truth.tiles.length,
          f1: tileCounts(tiles, r.truth.tiles).f1 });
      }
      rows.push(row);
      card.querySelector(".stats").textContent = `${boxes.length} gaps · empty share ${pct(row.share)} · `
        + `${Math.round(r.ms)} ms · conf ${m.tuned_conf.toFixed(2)}`;
    } catch (err) {
      card.querySelector(".stats").textContent = err.message;
    }
  }
  if (rows.length) tableHost.replaceChildren(photoTable(rows, Boolean(truth)));
}

export function markCompareSelected(grid, name) {
  for (const node of grid.children) node.classList.toggle("selected", node.dataset.model === name);
}
