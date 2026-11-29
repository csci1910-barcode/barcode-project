// Validation photos to pick from (test and shift-lab are never offered).

import { sampleUrl } from "../api/client.js";
import { el } from "../utils/dom.js";

export function buildGallery(host, countEl, samples, onChoose) {
  countEl.textContent = `(${samples.length})`;
  host.replaceChildren(...samples.map((s) => {
    const title = s.source === "sku110k" ? "Fully stocked shelf (SKU-110K), no gaps" : `${s.gaps} labelled gaps`;
    const btn = el("button", { type: "button", className: "thumb", title, dataset: { name: s.name } },
      el("img", { loading: "lazy", src: sampleUrl(s.name), alt: title }),
      s.source === "sku110k" ? el("span", { className: "badge" }, "full shelf") : null);
    btn.addEventListener("click", () => onChoose({ kind: "sample", name: s.name }));
    return btn;
  }));
}

export function markSelected(host, name) {
  for (const node of host.children) node.classList.toggle("selected", node.dataset.name === name);
}
