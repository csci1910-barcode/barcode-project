// Calls to barcode/app/server.py. Everything stays on this computer.

async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return res.json();
}

export const getModels = () => getJSON("/api/models");
export const getSamples = () => getJSON("/api/samples");
export const getComparison = () => getJSON("/api/comparison");
export const sampleUrl = (name) => `/samples/${encodeURIComponent(name)}`;

/** Every box at confidence >= 0.05 plus the tile grid at each slider step. */
export async function predict(model, photo, stretch) {
  const body = new FormData();
  body.append("model", model);
  body.append("stretch", stretch);
  if (photo.kind === "sample") body.append("sample", photo.name);
  else body.append("file", photo.file);
  const res = await fetch("/api/predict", { method: "POST", body });
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
  return res.json();
}
