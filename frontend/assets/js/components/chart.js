// "Models on the validation split": emphasis bar chart of mAP50-95 (the model in use in the
// prediction colour, the others gray), with its table view.

import { cssVar, el, svgEl, withTip } from "../utils/dom.js";
import { METRIC_INFO, fmtMetric } from "../utils/format.js";

function modelRows(m) {
  const k = m.metrics;
  return [
    `${m.label}, trained on ${m.trained_on}`,
    `mAP50 ${k.mAP50.toFixed(3)} · precision ${k.precision.toFixed(3)} · recall ${k.recall.toFixed(3)}`,
    `tile F1 ${k["tile_f1@tuned"].toFixed(3)} at confidence ${m.tuned_conf.toFixed(2)}`,
    `${k.params_M.toFixed(1)}M parameters · ${k.ms_per_image.toFixed(0)} ms per photo`,
  ];
}

export function renderChart(host, models, selected, onSelect) {
  host.replaceChildren();
  const rows = models.filter((m) => m.metrics);
  if (!rows.length) {
    host.append(el("p", { className: "chart-empty" },
      "No scores yet. Run: python -m barcode.modeling.detectors compare"));
    return;
  }
  const W = host.clientWidth || 340;
  // label column as wide as the longest model name (measured), so no bar covers a label
  const ctx = document.createElement("canvas").getContext("2d");
  ctx.font = "12px system-ui, -apple-system, 'Segoe UI', sans-serif";
  const labelW = Math.min(190, 12 + Math.max(...rows.map((m) => Math.max(ctx.measureText(m.label).width,
    ctx.measureText(`${m.trained_on} · ${m.metrics.params_M.toFixed(1)}M params`).width))));
  const right = 46;
  const rowH = 40;
  const barH = 14;
  const axisH = 20;
  const plotW = W - labelW - right;
  const H = rows.length * rowH + axisH;
  const svg = svgEl("svg", { width: W, height: H, role: "img",
    "aria-label": "Validation mAP50-95 per model; the same values are in the table" }, host);
  const x = (v) => labelW + v * plotW;

  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    svgEl("line", { x1: x(v), x2: x(v), y1: 0, y2: rows.length * rowH, stroke: cssVar("--grid") }, svg);
    svgEl("text", { x: x(v), y: H - 4, "text-anchor": "middle", class: "tick" }, svg)
      .textContent = v === 0 ? "0" : v.toFixed(2);
  }
  svgEl("line", { x1: x(0), x2: x(0), y1: 0, y2: rows.length * rowH, stroke: cssVar("--axis") }, svg);

  rows.forEach((m, i) => {
    const y = i * rowH + (rowH - barH) / 2;
    const v = m.metrics["mAP50-95"];
    const bw = Math.max(v * plotW, 5);
    svgEl("text", { x: 0, y: y + 6, fill: cssVar("--text-primary") }, svg).textContent = m.label;
    svgEl("text", { x: 0, y: y + 20, class: "tick" }, svg)
      .textContent = `${m.trained_on} · ${m.metrics.params_M.toFixed(1)}M params`;
    // hit target: the whole row, larger than the bar
    const hit = svgEl("rect", { x: 0, y: i * rowH, width: W, height: rowH, fill: "transparent",
      class: "bar-hit", tabindex: 0, role: "button", "aria-label": `Use ${m.label}` }, svg);
    // 4px rounded data end, square at the baseline
    svgEl("path", {
      class: "bar",
      d: `M${x(0)},${y} h${bw - 4} a4,4 0 0 1 4,4 v${barH - 8} a4,4 0 0 1 -4,4 h${-(bw - 4)} z`,
      fill: m.name === selected ? cssVar("--pred") : cssVar("--deemph"),
      "pointer-events": "none",
    }, svg);
    svgEl("text", { x: x(0) + bw + 6, y: y + barH - 3, fill: cssVar("--text-primary"),
      "font-weight": 600, "pointer-events": "none" }, svg).textContent = v.toFixed(3);

    withTip(hit, `${v.toFixed(3)} mAP50-95`, modelRows(m));
    hit.addEventListener("click", () => onSelect(m.name));
    hit.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); onSelect(m.name); }
    });
  });
}

export function renderTable(host, models) {
  const keys = ["mAP50-95", "mAP50", "precision", "recall", "tile_f1@tuned", "empty_share_MAE@tuned",
    "params_M", "ms_per_image"];
  const head = el("tr", {}, el("th", { scope: "col" }, "Model"), el("th", { scope: "col" }, "Trained on"),
    ...keys.map((k) => el("th", { scope: "col" }, METRIC_INFO[k].label)),
    el("th", { scope: "col" }, "Tuned conf"));
  const body = models.map((m) => el("tr", {}, el("th", { scope: "row" }, m.label), el("td", {}, m.trained_on),
    ...(m.metrics
      ? [...keys.map((k) => el("td", {}, fmtMetric(k, m.metrics[k]))), el("td", {}, m.tuned_conf.toFixed(2))]
      : [el("td", { colSpan: keys.length + 1 }, "not scored yet")])));
  host.replaceChildren(
    el("table", {}, el("thead", {}, head), el("tbody", {}, ...body)),
    el("p", { className: "footnote" }, "Split v1 runs (the E1 and E3 pilots) picked their best epoch on a "
      + "validation set that contained these photos, so their scores here are slightly optimistic."),
  );
}
