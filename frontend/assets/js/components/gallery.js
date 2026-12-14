// Validation photos to pick from (test and shift-lab are never offered).

import { sampleUrl } from "../api/client.js";
import { el } from "../utils/dom.js";

export function buildGallery(host, countEl, samples, onChoose) {
  countEl.textContent = `(${samples.length})`;
  host.replaceChildren(...samples.map((s) => {
    const full = s.source === "sku110k";
    const title = full ? "Fully stocked shelf (SKU-110K), no gaps" : `${s.gaps} labelled gaps`;
    const btn = el("button", { type: "button", className: "thumb", title, dataset: { name: s.name } },
      el("img", { loading: "lazy", src: sampleUrl(s.name), alt: title }),
      el("span", { className: "badge", attrs: { "aria-hidden": "true" } },
        full ? "full shelf" : `${s.gaps} gap${s.gaps === 1 ? "" : "s"}`));
    btn.addEventListener("click", () => onChoose({ kind: "sample", name: s.name }));
    return btn;
  }));
}

export function markSelected(host, name) {
  for (const node of host.children) node.classList.toggle("selected", node.dataset.name === name);
}
