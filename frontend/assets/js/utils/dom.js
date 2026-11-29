// DOM helpers. Text always goes in through textContent, never innerHTML: model and file names
// come from the server and from the user's own files.

export const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";

/** el("td", { className: "x", tabIndex: 0, dataset: { a: 1 } }, "text", child) */
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "dataset") Object.assign(node.dataset, v);
    else if (k === "attrs") for (const [a, val] of Object.entries(v)) node.setAttribute(a, val);
    else node[k] = v;
  }
  for (const c of children) if (c !== null && c !== undefined) node.append(c);
  return node;
}

export function svgEl(name, attrs, parent) {
  const node = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  parent?.append(node);
  return node;
}

/** A colour role from the design tokens (light or dark, whichever is active). */
export const cssVar = (name) => getComputedStyle($("root")).getPropertyValue(name).trim();

export function showTip(x, y, title, rows) {
  const tip = $("tip");
  tip.replaceChildren(el("strong", {}, title), ...rows.map((r) => el("div", { className: "row" }, r)));
  tip.hidden = false;
  const { width, height } = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(x + 14, window.innerWidth - width - 8))}px`;
  tip.style.top = `${Math.max(8, Math.min(y + 14, window.innerHeight - height - 8))}px`;
}

export const hideTip = () => { $("tip").hidden = true; };

/** Tooltip on hover and on keyboard focus (same content), for any element. */
export function withTip(node, title, rows) {
  const show = (ev) => {
    if (ev.type === "focus") {
      const r = node.getBoundingClientRect();
      showTip(r.left, r.bottom - 8, title, rows);
    } else showTip(ev.clientX, ev.clientY, title, rows);
  };
  node.addEventListener("pointermove", show);
  node.addEventListener("focus", show);
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("blur", hideTip);
}
