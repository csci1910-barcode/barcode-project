// Number formats and the metric definitions shared by the chart, the table and the matrices.

export const GRID = 13; // tiles per side, as in barcode/modeling/baselines.py
export const pct = (x) => `${(x * 100).toFixed(1)}%`;
export const ones = (s) => [...s].filter((ch) => ch === "1").length;
export const key = (conf) => conf.toFixed(2); // the server's tile grids are keyed by slider step
export const signed = (v, digits) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`;

// label, digits, unit; the direction (higher or lower is better) comes from the server
export const METRIC_INFO = {
  "mAP50-95": { label: "mAP50-95", digits: 3, unit: "" },
  mAP50: { label: "mAP50", digits: 3, unit: "" },
  precision: { label: "Precision", digits: 3, unit: "" },
  recall: { label: "Recall", digits: 3, unit: "" },
  "tile_f1@tuned": { label: "Tile F1", digits: 3, unit: "" },
  "empty_share_MAE@tuned": { label: "Empty-share error", digits: 3, unit: "" },
  ms_per_image: { label: "Time per photo", digits: 1, unit: " ms" },
  params_M: { label: "Parameters", digits: 1, unit: "M" },
};

export const fmtMetric = (k, v) => `${v.toFixed(METRIC_INFO[k].digits)}${METRIC_INFO[k].unit}`;
export const fmtDelta = (k, d) => `${signed(d, METRIC_INFO[k].digits)}${METRIC_INFO[k].unit}`;

/** Per-photo tile F1 from two "0101..." grids; no labelled and no predicted tile scores 1. */
export function tileCounts(pred, truth) {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  for (let i = 0; i < pred.length; i++) {
    if (pred[i] === "1" && truth[i] === "1") tp++;
    else if (pred[i] === "1") fp++;
    else if (truth[i] === "1") fn++;
  }
  return { tp, fp, fn, f1: tp + fp + fn ? (2 * tp) / (2 * tp + fp + fn) : 1 };
}
