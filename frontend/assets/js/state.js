// The one shared state of the page; components read it, main.js changes it.

export const state = {
  models: [], // /api/models, best on validation first
  device: "",
  comparison: null, // /api/comparison
  model: null, // run name of the model in use
  conf: 0.25,
  photo: null, // { kind: "sample" | "upload", name, file, bitmap }
  result: null, // last /api/predict response for state.model
  shown: [], // boxes drawn on the main canvas, in CSS pixels, for the tooltip
  token: 0, // drops responses that arrive after a newer request
};

export const modelInfo = (name) => state.models.find((m) => m.name === name);
