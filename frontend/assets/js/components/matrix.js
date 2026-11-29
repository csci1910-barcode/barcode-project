// The two comparison matrices, both from /api/comparison (every model on the same validation
// photos, scored by `python -m barcode.modeling.detectors compare`):
//  - metric matrix: models x metrics, ★ + bold for the best in each column, the change against
//    the YOLO11n reference, shading per column on the blue ramp (stronger blue = better)
//  - head-to-head: model x model, row minus column mAP50-95 on a diverging blue <-> red scale
//    with a neutral gray for differences within noise, plus the bootstrap CI, metrics won and
//    photos won

import { el, withTip } from "../utils/dom.js";
import { METRIC_INFO, fmtDelta, fmtMetric, signed } from "../utils/format.js";

const STEPS = [0.02, 0.04, 0.08]; // |difference| bins above the tie band: step 1 .. 4

function scaleLegend(items) {
  return el("div", { className: "scale" }, ...items);
}

const swatches = (names) => el("span", { className: "steps", attrs: { "aria-hidden": "true" } },
  ...names.map((n) => el("span", { className: `sw ${n}` })));

export function renderMetricsMatrix(host, cmp, selected, onSelect) {
  const models = cmp.models;
  const ref = models.find((m) => m.name === cmp.reference);
  const cols = cmp.metrics.map((m) => ({ ...m, ...METRIC_INFO[m.key], sign: m.better === "higher" ? 1 : -1 }));
  for (const c of cols) {
    const vals = models.map((m) => c.sign * m[c.key]);
    c.best = Math.max(...vals);
    c.worst = Math.min(...vals);
  }

  const head = el("tr", {}, el("th", { scope: "col" }, "Model"), ...cols.map((c) =>
    el("th", { scope: "col" }, c.label, el("span", { className: "dir" }, c.sign > 0 ? "↑ higher is better" : "↓ lower is better"))));
  const rows = models.map((m) => {
    const pick = el("button", { type: "button", className: "pick" }, m.label);
    pick.addEventListener("click", () => onSelect(m.name));
    const cells = cols.map((c) => {
      const v = m[c.key];
      const t = c.best === c.worst ? 1 : (c.sign * v - c.worst) / (c.best - c.worst);
      const step = 1 + Math.min(3, Math.floor(t * 4));
      const isBest = c.sign * v === c.best;
      const delta = !ref ? "" : m.name === ref.name ? "reference" : `${fmtDelta(c.key, v - ref[c.key])} vs ref.`;
      const rank = 1 + models.filter((o) => c.sign * o[c.key] > c.sign * v).length;
      const td = el("td", { className: `s-${step} pos${isBest ? " best" : ""}`, tabIndex: 0 },
        el("span", { className: "v" }, `${isBest ? "★ " : ""}${fmtMetric(c.key, v)}`),
        isBest ? el("span", { className: "sr-only" }, " (best in column)") : null,
        el("span", { className: "d" }, delta));
      withTip(td, `${fmtMetric(c.key, v)} ${c.label}`, [
        `${m.label}: rank ${rank} of ${models.length} (${c.sign > 0 ? "higher" : "lower"} is better)`,
        ref && m.name !== ref.name ? `${fmtDelta(c.key, v - ref[c.key])} compared with ${ref.label}` : "",
      ].filter(Boolean));
      return td;
    });
    const runLength = m.epochs_done ? ` · ${m.epochs_done}/${m.epochs_planned} epochs` : "";
    return el("tr", { className: m.name === selected ? "selected" : "" },
      el("th", { scope: "row" }, pick, el("span", { className: "sub" }, `${m.trained_on}${runLength}`)), ...cells);
  });

  host.replaceChildren(
    el("div", { className: "table-wrap" }, el("table", { className: "matrix" },
      el("caption", {}, `Every model on the same ${cmp.n_photos} validation photos. `
        + (ref ? `Second line in each cell: the change against ${ref.label}, the YOLO11n reference.` : "")),
      el("thead", {}, head), el("tbody", {}, ...rows))),
    scaleLegend([el("span", {}, "Shading within each column: worse"), swatches(["pos-1", "pos-2", "pos-3", "pos-4"]),
      el("span", {}, "better (the stronger the blue, the better). ★ and bold: best in the column.")]),
  );
}

function pairFor(cmp, a, b) {
  const p = cmp.pairs.find((x) => x.model_a === a && x.model_b === b);
  if (p) return p;
  const q = cmp.pairs.find((x) => x.model_a === b && x.model_b === a);
  return q && {
    "d_mAP50-95": -q["d_mAP50-95"], ci_low: -q.ci_high, ci_high: -q.ci_low,
    metrics_a_better: q.metrics_b_better, metrics_b_better: q.metrics_a_better, n_metrics: q.n_metrics,
    photos_a_better: q.photos_b_better, photos_b_better: q.photos_a_better, photos_tied: q.photos_tied,
  };
}

export function renderHeadToHead(host, cmp) {
  const { models, ties, n_photos: n } = cmp;
  const head = el("tr", {}, el("th", { scope: "col" }, "Row − column"),
    ...models.map((m) => el("th", { scope: "col" }, m.label)));
  const rows = models.map((a) => el("tr", {}, el("th", { scope: "row" }, a.label), ...models.map((b) => {
    if (a.name === b.name) return el("td", { className: "diag" }, "—");
    const p = pairFor(cmp, a.name, b.name);
    if (!p) return el("td", { className: "diag" }, "n/a");
    const d = p["d_mAP50-95"];
    const tie = Math.abs(d) < ties;
    const step = tie ? 0 : 1 + STEPS.filter((s) => Math.abs(d) >= s).length;
    const ci = `${signed(p.ci_low, 3)} to ${signed(p.ci_high, 3)}`;
    const td = el("td", { className: tie ? "s-0" : `s-${step} ${d > 0 ? "pos" : "neg"}`, tabIndex: 0 },
      el("span", { className: "v" }, signed(d, 3)),
      el("span", { className: "d" }, tie ? "≈ tie (within noise)" : d > 0 ? "row better" : "column better"),
      el("span", { className: "d" }, `95% CI ${ci}`),
      el("span", { className: "d" }, `wins ${p.metrics_a_better} of ${p.n_metrics} metrics`),
      el("span", { className: "d" }, `better on ${p.photos_a_better} of ${n} photos`));
    withTip(td, `${signed(d, 3)} mAP50-95`, [
      `${a.label} minus ${b.label}`,
      tie ? `≈ tie: within ±${ties} (noise on ${n} photos)` : `${d > 0 ? a.label : b.label} is better`,
      `paired bootstrap 95% CI over photos: ${ci}${p.ci_low <= 0 && p.ci_high >= 0 ? " (includes 0)" : ""}`,
      `${a.label} better on ${p.metrics_a_better} of ${p.n_metrics} metrics, worse on ${p.metrics_b_better}`,
      `tile F1 per photo: better on ${p.photos_a_better}, worse on ${p.photos_b_better}, same on ${p.photos_tied}`,
    ]);
    return td;
  })));

  host.replaceChildren(
    el("div", { className: "table-wrap" }, el("table", { className: "matrix h2h" },
      el("caption", {}, `Each cell: row model minus column model, mAP50-95 on the same ${n} validation photos, `
        + "with a paired bootstrap 95% confidence interval, the metrics won (of the columns above) and the "
        + "photos where the row model's tile F1 is higher."),
      el("thead", {}, head), el("tbody", {}, ...rows))),
    scaleLegend([el("span", {}, "Column model better"), swatches(["neg-4", "neg-3", "neg-2", "neg-1"]),
      swatches(["mid"]), swatches(["pos-1", "pos-2", "pos-3", "pos-4"]), el("span", {}, "row model better."),
      el("span", {}, `Gray: |difference| < ${ties}, a tie within noise on ${n} photos. `
        + `Steps at ${[ties, ...STEPS].join(", ")}.`)]),
  );
}
