// Empty shelf finder: front end for barcode/app/server.py (plain ES modules, no build step).
// The server sends every box at confidence >= 0.05 and the 13x13 tile grid for each slider
// step, so moving the slider redraws instantly without running the model again.

import { getComparison, getModels, getSamples, predict, sampleUrl } from "./api/client.js";
import { boxTooltip, draw } from "./components/canvas.js";
import { renderChart, renderTable } from "./components/chart.js";
import { compareAll, markCompareSelected } from "./components/compare.js";
import { buildGallery, markSelected } from "./components/gallery.js";
import { renderHeadToHead, renderMetricsMatrix } from "./components/matrix.js";
import { deviceName, renderStats } from "./components/stats.js";
import { modelInfo, state } from "./state.js";
import { $, el } from "./utils/dom.js";

const flags = () => ({
  boxes: $("show-boxes").checked,
  tiles: $("show-tiles").checked,
  truth: $("show-truth").checked,
  chips: true,
});

function render() {
  const { photo, result } = state;
  if (!photo || !result) return;
  const maxW = $("drop").clientWidth;
  const maxH = Math.max(320, window.innerHeight * 0.68);
  const { w, h, boxes } = draw($("canvas"), photo.bitmap, result, state.conf, flags(), maxW, maxH);
  state.shown = boxes.map((box) => ({ box, w, h }));
  $("empty").hidden = true;
  renderStats(result, state.conf, boxes, Number($("alert").value) / 100, state.device);
}

function renderModelViews() {
  renderChart($("chart"), state.models, state.model, (name) => setModel(name, true));
  if (state.comparison?.available) {
    renderMetricsMatrix($("metrics-matrix"), state.comparison, state.model, (name) => setModel(name, true));
  }
}

function setCaption(error) {
  const cap = $("caption");
  cap.classList.toggle("error", Boolean(error));
  if (error) { cap.textContent = error; return; }
  const { photo, result } = state;
  const what = photo.kind === "sample" ? `Validation photo ${photo.name.split("_jpg")[0]}` : `Your photo (${photo.file.name})`;
  const fed = result.stretched && (result.width !== 416 || result.height !== 416)
    ? ", stretched to 416 × 416 for the model" : "";
  cap.textContent = `${what}, ${result.width} × ${result.height}${fed}. ${modelInfo(state.model)?.label} found `
    + `${result.boxes.length} candidate boxes at confidence ≥ 0.05; the slider decides which count.`;
}

function setModel(name, rerun) {
  const m = modelInfo(name);
  if (!m) return;
  state.model = name;
  state.conf = m.tuned_conf;
  $("model").value = name;
  $("conf").value = String(m.tuned_conf);
  $("conf-out").textContent = m.tuned_conf.toFixed(2);
  $("conf-hint").textContent = m.metrics ? "tuned on validation" : "";
  renderModelViews();
  markCompareSelected($("compare-grid"), name);
  if (rerun) run();
}

async function run() {
  if (!state.photo || !state.model) return;
  const token = ++state.token;
  $("stage").classList.add("busy"); // keep the previous picture, dimmed, while the model runs
  try {
    const result = await predict(state.model, state.photo, $("stretch").checked);
    if (token !== state.token) return;
    state.result = result;
    setCaption();
    render();
  } catch (err) {
    if (token === state.token) setCaption(err.message);
  } finally {
    if (token === state.token) $("stage").classList.remove("busy");
  }
}

async function choose(photo) {
  try {
    if (photo.kind === "sample") {
      const img = new Image();
      img.src = sampleUrl(photo.name);
      await img.decode();
      photo.bitmap = img;
    } else {
      photo.bitmap = await createImageBitmap(photo.file); // honours the photo's EXIF rotation
    }
  } catch {
    setCaption("This file could not be opened as an image (use JPEG or PNG).");
    return;
  }
  state.photo = photo;
  markSelected($("gallery"), photo.name);
  $("compare").hidden = true;
  await run();
}

async function runCompare() {
  if (!state.photo) return;
  $("compare").hidden = false;
  $("compare").scrollIntoView({ behavior: "smooth", block: "nearest" });
  const photo = state.photo;
  await compareAll({
    grid: $("compare-grid"), tableHost: $("compare-table"), photo, models: state.models, selected: state.model,
    flags: flags(), onSelect: (name) => setModel(name, true), stillCurrent: () => photo === state.photo,
    stretch: $("stretch").checked,
  });
}

function applyTheme(theme) {
  if (theme) document.documentElement.dataset.theme = theme;
  const dark = theme ? theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  $("theme").textContent = dark ? "Light mode" : "Dark mode";
  renderModelViews();
  render();
}

function wire() {
  $("model").addEventListener("change", (ev) => setModel(ev.target.value, true));
  $("conf").addEventListener("input", (ev) => {
    state.conf = Number(ev.target.value);
    $("conf-out").textContent = state.conf.toFixed(2);
    $("conf-hint").textContent = state.conf === modelInfo(state.model)?.tuned_conf ? "tuned on validation" : "";
    render();
  });
  $("alert").addEventListener("input", (ev) => {
    $("alert-out").textContent = `${ev.target.value}%`;
    render();
  });
  for (const id of ["show-boxes", "show-tiles", "show-truth"]) $(id).addEventListener("change", render);
  $("stretch").addEventListener("change", () => { $("compare").hidden = true; run(); });
  $("file").addEventListener("change", (ev) => {
    const file = ev.target.files[0];
    if (file) choose({ kind: "upload", name: file.name, file });
    ev.target.value = "";
  });
  const drop = $("drop");
  drop.addEventListener("dragover", (ev) => { ev.preventDefault(); drop.classList.add("dragging"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
  drop.addEventListener("drop", (ev) => {
    ev.preventDefault();
    drop.classList.remove("dragging");
    const file = ev.dataTransfer.files[0];
    if (file) choose({ kind: "upload", name: file.name, file });
  });
  boxTooltip($("canvas"), () => state.shown, () => $("show-boxes").checked);
  $("compare-btn").addEventListener("click", runCompare);
  $("table-toggle").addEventListener("click", (ev) => {
    const table = $("table");
    table.hidden = !table.hidden;
    ev.target.textContent = table.hidden ? "Show table" : "Hide table";
    ev.target.setAttribute("aria-expanded", String(!table.hidden));
  });
  $("theme").addEventListener("click", () => {
    const dark = $("theme").textContent === "Dark mode";
    localStorage.setItem("theme", dark ? "dark" : "light");
    applyTheme(dark ? "dark" : "light");
  });
  let timer;
  window.addEventListener("resize", () => {
    clearTimeout(timer);
    timer = setTimeout(() => { renderModelViews(); render(); }, 120);
  });
}

async function init() {
  wire();
  try {
    const [info, samples, comparison] = await Promise.all([getModels(), getSamples(), getComparison()]);
    state.models = info.models;
    state.device = info.device;
    state.comparison = comparison;
    $("device-pill").textContent = `Running on ${deviceName(info.device)}`;
    $("device-pill").hidden = false;
    $("model").replaceChildren(...state.models.map((m) => el("option", { value: m.name },
      `${m.label} · ${m.trained_on}${m.metrics ? ` · mAP50-95 ${m.metrics["mAP50-95"].toFixed(3)}` : ""}`)));
    $("matrices").hidden = !comparison.available;
    $("no-comparison").hidden = comparison.available;
    if (comparison.available) renderHeadToHead($("h2h-matrix"), comparison);
    renderTable($("table"), state.models);
    buildGallery($("gallery"), $("sample-count"), samples, choose);
    if (!state.models.length) {
      setCaption("No trained models found in runs/detect.");
      return;
    }
    setModel(state.models[0].name, false); // best on validation first
    applyTheme(localStorage.getItem("theme"));
    const first = samples.find((s) => s.source === "store");
    if (first) await choose({ kind: "sample", name: first.name });
    if (location.hash === "#compare") await runCompare(); // link straight to all models on this photo
  } catch (err) {
    setCaption(`Could not reach the demo server: ${err.message}`);
  }
}

init();
